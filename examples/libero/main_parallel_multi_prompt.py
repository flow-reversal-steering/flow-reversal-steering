import re
import collections
import dataclasses
import logging
import math
import os
import pathlib
import time
import argparse
import sys
import tempfile
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

# Patch before robosuite imports
_original = logging.FileHandler

class PatchedFileHandler(_original):
    def __init__(self, filename, *args, **kwargs):
        if filename == "/tmp/robosuite.log":
            filename = tempfile.mkstemp(prefix="robosuite_", suffix=".log")[1]
            # print(f"Monkey-patched logs to {filename}")
                                                                                                
        super().__init__(filename, *args, **kwargs)

logging.FileHandler = PatchedFileHandler

import imageio
from libero.libero import benchmark
from libero.libero import get_libero_path
import perturb.prepare_libero # Registers custom benchmarks
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import psutil
import tqdm
import tyro
from typing import Optional, List, Dict, Any

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data

@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    task_suite_name: str = "libero_spatial"
    specific_name: Optional[str] = None
    exclude_name: Optional[str] = None
    num_steps_wait: int = 10
    num_trials_per_task: int = 50
    task_id: Optional[int] = None
    num_parallel_envs: int = 20  # New parameter for parallel rollouts

    video_out_path: str = "data/libero/videos"
    dataset_path: Optional[str] = None
    results_path: Optional[str] = None

    seed: int = 7
    num_videos: int = 0  # Number of episodes to record as videos
    
    # New arguments for multi-prompt evaluation
    suffix_lengths: Optional[str] = None


def _quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _get_libero_env(task, resolution, seed):
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, task_description


def run_episode(task_id, episode_idx, initial_state, prompt, max_steps, args: Args):
    """Function to be run in a separate process for a single episode."""
    # Re-apply monkey patch in worker process if needed (though imports happen here)
    logging.FileHandler = PatchedFileHandler
    
    # Initialize LIBERO task suite to get the specific task
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    task = task_suite.get_task(task_id)
    
    env = None
    first_success_step = None
    frames = None
    
    try:
        env, _ = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed + episode_idx)
        
        client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
        
        env.reset()
        action_plan = collections.deque()
        obs = env.set_init_state(initial_state)

        t = 0
        frames = [] if episode_idx < args.num_videos else None
        while t < max_steps + args.num_steps_wait:
            if t < args.num_steps_wait:
                obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                if frames is not None:
                    frames.append(obs["agentview_image"][::-1, ::-1])
                t += 1
                continue

            img_raw = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            if frames is not None:
                frames.append(img_raw)
            wrist_img_raw = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
            
            img = image_tools.convert_to_uint8(
                image_tools.resize_with_pad(img_raw, args.resize_size, args.resize_size)
            )
            wrist_img = image_tools.convert_to_uint8(
                image_tools.resize_with_pad(wrist_img_raw, args.resize_size, args.resize_size)
            )

            import PIL.Image
            img_dsrl = np.array(PIL.Image.fromarray(img_raw).resize((64, 64)))

            if not action_plan:
                element = {
                    "observation/image": img,
                    "observation/wrist_image": wrist_img,
                    "observation/dsrl_image": img_dsrl,
                    "observation/state": np.concatenate(
                        (
                            obs["robot0_eef_pos"],
                            _quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"],
                        )
                    ),
                    "prompt": str(prompt),
                }

                result = client.infer(element)
                action_chunk = result["actions"]
                action_plan.extend(action_chunk[: args.replan_steps])

            action = action_plan.popleft()

            obs, reward, done, info = env.step(action.tolist())
            
            if done:
                first_success_step = t - args.num_steps_wait + 1
                break
            t += 1
            
    except Exception:
        logging.exception("Worker Exception (Task %s, Ep %s)", task_id, episode_idx)
    finally:
        if env is not None:
            env.close()

    if frames is not None and len(frames) > 0:
        video_path = pathlib.Path(args.video_out_path)
        video_path.mkdir(parents=True, exist_ok=True)
        # We don't have the suffix index here, but we can use the prompt string hash or just the prompt itself if safe
        prompt_safe = "".join([c if c.isalnum() else "_" for c in prompt])[-30:]
        video_file = video_path / f"{args.task_suite_name}_task_{task_id}_trial_{episode_idx}_prompt_{prompt_safe}.mp4"
        imageio.mimsave(str(video_file), frames, fps=20)
        logging.info(f"Saved video to {video_file}")

    return {
        "first_success_step": first_success_step,
        "max_steps": max_steps
    }


def eval_libero(args: Args) -> None:
    # Set random seed
    np.random.seed(args.seed)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    
    if args.specific_name is not None:
        task_suite.tasks = [task for task in task_suite.tasks if task.name == args.specific_name]
        task_suite.n_tasks = len(task_suite.tasks)
        num_tasks_in_suite = task_suite.n_tasks

    if args.exclude_name is not None:
        task_suite.tasks = [task for task in task_suite.tasks if task.name != args.exclude_name]
        task_suite.n_tasks = len(task_suite.tasks)
        num_tasks_in_suite = task_suite.n_tasks

    logging.info(f"Task suite: {args.task_suite_name}")
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    if args.task_id is not None:
        task_indices = [args.task_id]
    else:
        task_indices = range(num_tasks_in_suite)

    all_task_results = {}

    for task_id in task_indices:
        task = task_suite.get_task(task_id)
        base_prompt = task.language
        initial_states = task_suite.get_task_init_states(task_id)
        
        if base_prompt.startswith("LEVEL"):
            logging.info(f"Stripping original base prompt {base_prompt} for libero x")
            base_prompt = re.sub(r"^LEVEL\d+\s+T\d+\s*", "", base_prompt)
        
        logging.info(f"Summary: Task: {base_prompt}, id: {task_id}")
        
        prompt_results = {}
        
        if args.suffix_lengths:
            import json
            try:
                # Expecting a JSON dict or a list of pairs
                parsed = json.loads(args.suffix_lengths)
                if isinstance(parsed, dict):
                    suffix_lengths = {int(k): v for k, v in parsed.items()}
                else:
                    suffix_lengths = {int(k): v for k, v in parsed}
            except Exception as e:
                logging.error(f"Failed to parse suffix_lengths JSON: {args.suffix_lengths}. Error: {e}")
                raise
        else:
            # Default behavior if no suffixes provided
            default_max_steps = 400
            if args.task_suite_name == "libero_spatial":
                default_max_steps = 220
            elif args.task_suite_name == "libero_object":
                default_max_steps = 280
            elif args.task_suite_name == "libero_goal":
                default_max_steps = 300
            elif args.task_suite_name == "libero_10":
                default_max_steps = 520
            suffix_lengths = {default_max_steps: ""}

        max_all_steps = int(max(suffix_lengths.keys()))
        
        # Group lengths by unique suffix to avoid redundant runs
        suffix_to_lengths = collections.defaultdict(list)
        for length, suffix in suffix_lengths.items():
            suffix_to_lengths[suffix].append(int(length))

        for suffix, requested_lengths in suffix_to_lengths.items():
            full_prompt = base_prompt + suffix
            logging.info(f"Running prompt: '{full_prompt}' with max steps {max_all_steps} (associated with lengths: {requested_lengths})")
            logging.info(f"Running {args.num_trials_per_task} episodes in parallel (up to {args.num_parallel_envs})")

            success_steps = []
            
            with ProcessPoolExecutor(max_workers=args.num_parallel_envs, mp_context=multiprocessing.get_context('spawn')) as executor:
                futures = {
                    executor.submit(run_episode, task_id, i, initial_states[i], full_prompt, max_all_steps, args): i 
                    for i in range(args.num_trials_per_task)
                }
                
                pbar = tqdm.tqdm(total=args.num_trials_per_task, desc=f"Prompt: {suffix}")
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        res = future.result()
                        success_steps.append(res["first_success_step"])
                    except Exception as e:
                        logging.error(f"Episode {idx} failed with error: {e}")
                        success_steps.append(None)
                    finally:
                        pbar.update(1)
                pbar.close()

            # Calculate success rate at every length
            # Note that we use the maximum of all values in suffix_lengths as the max steps for rollout
            length_success_rates = {}
            # We want success rates at every length specified in suffix_lengths, or just all lengths up to max?
            # User said: "we want to get success rates at every length for every prompt"
            # I will provide success rates from 1 to max_all_steps.
            for length in range(1, max_all_steps + 1):
                success_count = sum(1 for s in success_steps if s is not None and s <= length)
                length_success_rates[length] = success_count / args.num_trials_per_task
            
            prompt_results[suffix] = {
                "length_success_rates": length_success_rates,
                "final_success_rate": length_success_rates[max_all_steps],
                "requested_lengths": requested_lengths
            }
            
            logging.info(f"Prompt '{full_prompt}' complete. Final success rate (at {max_all_steps}): {prompt_results[suffix]['final_success_rate']*100:.1f}%")

        all_task_results[task_id] = {
            "task_name": task.name,
            "base_prompt": base_prompt,
            "results": prompt_results
        }

    # Save results
    if args.results_path:
        import json
        results = {
            "task_suite_name": args.task_suite_name,
            "tasks": all_task_results,
        }
        # Create directory if it doesn't exist
        pathlib.Path(args.results_path).parent.mkdir(parents=True, exist_ok=True)
        with open(args.results_path, "w") as f:
            json.dump(results, f, indent=2)
        logging.info(f"Saved detailed results to {args.results_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    tyro.cli(eval_libero)

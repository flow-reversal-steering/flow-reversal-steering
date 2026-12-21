#!/usr/bin/env python3
"""
Interactive LIBERO harness for VLM steering (human-in-the-loop).

Library entrypoint: call :func:`run` with a Hydra-composed ``DictConfig``. Defaults under
``vlm_steering/conf/`` (group YAMLs for ``script``, ``client``, ``prompt``, ...). Use
``vlm_steering/run.py script=interactive`` for the unified CLI, or run this file directly.

**Gemini:** select ``client=gemini`` and set **either** ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY``
(AI Studio) **or** Vertex (``GOOGLE_CLOUD_PROJECT``, ADC / ``GOOGLE_APPLICATION_CREDENTIALS``;
see ``vlm_client/gemini_http.py``). OpenAI-compatible vLLM remains the default (``client=openai_compatible``).

Legacy copy lives at ``examples/interactive_vlm_steering_libero.py``.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from omegaconf import DictConfig
from openpi_client.websocket_client_policy import WebsocketClientPolicy

_here = pathlib.Path(__file__).resolve()
_DSR_PI0 = _here.parents[3]
_REPO_ROOT = _DSR_PI0.parent
for _p in (_REPO_ROOT, _DSR_PI0):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


from examples.vlm_steering.libero_obs import obs_to_pi_zero_input
from examples.vlm_steering.libero_obs import obs_to_qpos
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from examples.vlm_steering._common import (
    args_from_cfg,
    obs_to_vlm_input,
    print_final_merged_run_config_yaml,
    rgb_after_vlm_jpeg_pipeline,
)
from examples.vlm_steering.vlm_client import (
    libero_steering_parse_base_kwargs,
    make_vlm_response_envelope,
    parse_vlm_steering_envelope,
    response_type_for,
    sample_libero_base_action,
)
from examples.vlm_steering.vlm_client.gemini_direction_query import query_direction_steering_gemini
from examples.vlm_steering.vlm_client.openai_direction_query import query_direction_steering_openai
from examples.vlm_steering.vlm_client.reply_parse import extract_reasoning_and_direction_dict
from examples.vlm_steering.libero_env_wrapper import LiberoEnvWrapper

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]


def _verb_coords_family_prompt(name: str) -> bool:
    return str(name).strip().lower() in frozenset({"verb_coords", "verb_coords_one_stage"})


def _raw_json_verb_is_manipulate(raw: str) -> bool:
    _, d = extract_reasoning_and_direction_dict(raw)
    if not isinstance(d, dict):
        return False
    v = str(d.get("verb", "")).strip().lower()
    return v in ("manipulate", "grasp")


def _unguided_policy_first_action(
    checkpoint_policy: object,
    obs: Any,
    variant: Any,
    action_dim: int,
) -> np.ndarray:
    """First env action from plain Pi0 infer() with no steering noise."""
    actions = _unguided_policy_chunk_prefix(
        checkpoint_policy, obs, variant, action_dim, n_steps=1
    )
    return actions[0]


def _unguided_policy_chunk_prefix(
    checkpoint_policy: object,
    obs: Any,
    variant: Any,
    action_dim: int,
    n_steps: int,
) -> list[np.ndarray]:
    """First ``n_steps`` env actions from plain Pi0 ``infer`` (no steering noise).

    If the policy horizon is shorter than ``n_steps``, the last available row is repeated.
    """
    obs_pi = obs_to_pi_zero_input(obs, variant)
    out = checkpoint_policy.infer(obs_pi)
    executed = np.asarray(out["actions"])
    if executed.ndim == 3:
        executed = executed[0]
    if executed.ndim != 2 or executed.shape[1] < action_dim:
        raise ValueError(f"Unexpected checkpoint action shape: {executed.shape}")
    h = int(executed.shape[0])
    n = max(1, int(n_steps))
    rows: list[np.ndarray] = []
    for i in range(min(n, h)):
        rows.append(np.asarray(executed[i, :action_dim], dtype=np.float32).copy())
    if not rows:
        raise ValueError("Pi0 infer returned zero action rows.")
    while len(rows) < n:
        rows.append(rows[-1].copy())
    return rows


def _prompt_steer_decision() -> str:
    """After a parsed VLM judgement: 'y' | 'n' | 's' | 'q'."""
    while True:
        line = input(
            "Judgement: [y]=accept & run env steps  [n]=re-query VLM (same frame)  "
            "[s]=skip (no step)  [q]=quit: "
        ).strip().lower()
        if line in ("y", "yes"):
            return "y"
        if line in ("n", "no"):
            return "n"
        if line in ("s", "skip"):
            return "s"
        if line in ("q", "quit"):
            return "q"
        print("  Please enter y, n, s, or q.")


def _setup_preview_sink(
    *,
    preview_png_override: pathlib.Path | None,
) -> tuple[object | None, bool, pathlib.Path]:
    """Prefer OpenCV X11 window; fallback to writing PNG frames."""
    default_preview = pathlib.Path(tempfile.gettempdir()) / "openpi_interactive_vlm_preview.png"
    preview_path = preview_png_override if preview_png_override is not None else default_preview
    if preview_png_override is not None:
        return None, False, preview_path

    try:
        import cv2  # type: ignore

        cv2.namedWindow("openpi_vlm_preview", cv2.WINDOW_NORMAL)
        return cv2, True, preview_path
    except Exception:
        return None, False, preview_path


def _reset_episode(env: LiberoEnvWrapper, wait_steps: int) -> Any:
    """Reset env and dummy settle; returns first obs dict."""
    obs = env.reset()
    if isinstance(obs, (tuple, list)):
        obs = obs[0]
    for _ in range(max(0, wait_steps)):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    return obs


def _poll_preview_keys(cv2_mod: Any, *, delay_ms: int = 1) -> str | None:
    """Return ``'quit'``, ``'reset'``, ``'discard'``, or ``None`` from OpenCV preview window."""
    key = int(cv2_mod.waitKey(int(delay_ms))) & 0xFF
    if key == ord("q"):
        return "quit"
    if key == ord("r"):
        return "reset"
    if key == ord("d"):
        return "discard"
    return None


def _autoplay_annotated_preview_hold(
    cv2_mod: Any, vis_bgr: np.ndarray, *, hold_ms: int = 1000
) -> str | None:
    """Keep the steering-annotated frame visible for ``hold_ms`` while polling ``q`` / ``r``."""
    deadline = time.monotonic() + hold_ms / 1000.0
    while time.monotonic() < deadline:
        cv2_mod.imshow("openpi_vlm_preview", vis_bgr)
        k = _poll_preview_keys(cv2_mod, delay_ms=15)
        if k in ("quit", "reset"):
            return k
    return None


def _prompt_retry_quit(what_failed: str) -> str:
    """After VLM HTTP/parse failure: 'r' retry or 'q' quit."""
    while True:
        line = input(f"{what_failed}  [r]=retry  [q]=quit: ").strip().lower()
        if line in ("r", "retry", ""):
            return "r"
        if line in ("q", "quit"):
            return "q"
        print("  Please enter r or q.")


def run(cfg: DictConfig) -> None:
    """Run the interactive VLM-steering harness from a Hydra-composed ``DictConfig``.

    Configuration groups consumed (defaults under ``vlm_steering/conf/``):
      * ``environment/``   — benchmark + task id + env action dim
      * ``script/interactive`` — camera resolution, wait steps, steps_per_accept, preview path,
        ``manipulate_chunk_length`` (verb/coords: consecutive manipulate chunks before re-query; default 1)
      * ``client/``        — VLM HTTP backend (openai_compatible / gemini)
      * ``prompt/``        — ``planar``, ``two_axis``, ``verb_coords_one_stage``, legacy ``verb_coords``, etc.
    """
    args = args_from_cfg(cfg)
    print_final_merged_run_config_yaml(args, program="interactive_steering_libero")
    no_steer_mode = str(getattr(args, "no_steer_action_mode", "hold")).strip().lower()
    if no_steer_mode not in {"hold", "base_policy"}:
        raise ValueError(
            f"Unsupported no_steer_action_mode={no_steer_mode!r}; expected 'hold' or 'base_policy'"
        )
    checkpoint_policy = None
    if no_steer_mode == "base_policy":
        if not str(getattr(args, "checkpoint_dir", "")).strip():
            raise ValueError(
                "no_steer_action_mode=base_policy requires script.checkpoint_dir to be set."
            )
        phost = str(getattr(args, "policy_host", "localhost"))
        pport = int(getattr(args, "policy_port", 8000))
        checkpoint_policy = WebsocketClientPolicy(phost, pport)
        print(
            f"Connected Pi0 base policy client to ws://{phost}:{pport} for no-steer fallback."
        )

    benchmark_dict = benchmark.get_benchmark_dict()
    if args.benchmark not in benchmark_dict:
        raise SystemExit(f"Unknown benchmark {args.benchmark!r}. Available: {list(benchmark_dict.keys())}")
    task_suite = benchmark_dict[args.benchmark]()
    task = task_suite.get_task(args.task_id)
    task_language = getattr(task, "language", "") or ""

    task_bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    raw_env = OffScreenRenderEnv(
        bddl_file_name=task_bddl,
        camera_heights=args.camera_resolution,
        camera_widths=args.camera_resolution,
    )
    raw_env.seed(args.seed)
    env = LiberoEnvWrapper(raw_env)

    variant = SimpleNamespace(env="libero", task_description=task_language)

    png_override = pathlib.Path(args.preview_png) if str(args.preview_png).strip() else None
    cv2_mod, use_gui_window, preview_path = _setup_preview_sink(preview_png_override=png_override)
    autoplay = bool(getattr(args, "autoplay", False))
    if autoplay and not use_gui_window:
        raise SystemExit(
            "script.autoplay=true needs an OpenCV window (focus it; q=quit, r=reset). "
            "Clear script.preview_png or fix DISPLAY / cv2 HighGUI."
        )
    if not use_gui_window:
        print(
            f"No interactive OpenCV display; writing VLM preview each frame to:\n  {preview_path.resolve()}\n"
            "If X11 is available, install/use cv2 HighGUI deps and rerun."
        )

    print(f"Task: {task.name}\nLanguage: {task_language!r}\n")
    if autoplay:
        print(
            "Autoplay: actions apply without stdin; each steering overlay stays ~1s before env steps. "
            "OpenCV `openpi_vlm_preview`: q=quit, r=reset episode.\n"
        )
    obs = env.reset()
    if isinstance(obs, (tuple, list)):
        obs = obs[0]

    for _ in range(max(0, args.wait_steps)):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

    global_step = 0
    last_executed_action = None
    manipulate_chunks_remaining = 0
    try:
        while True:
            if autoplay and use_gui_window and cv2_mod is not None:
                k0 = _poll_preview_keys(cv2_mod, delay_ms=15)
                if k0 == "quit":
                    print("Quit (q).")
                    break
                if k0 == "reset":
                    print("Reset episode (r).")
                    obs = _reset_episode(env, int(args.wait_steps))
                    global_step = 0
                    last_executed_action = None
                    manipulate_chunks_remaining = 0
                    continue

            # Shared VLM image pipeline (``vlm_steering/_common/image_pipeline.py``) — identical to
            # DSRL training and the displayed harness. The display is the VLM input after the
            # client-side JPEG roundtrip; both see the same upright pixels.
            vlm_input = obs_to_vlm_input(obs, variant)
            vlm_display = rgb_after_vlm_jpeg_pipeline(vlm_input)

            if use_gui_window and cv2_mod is not None:
                cv2_mod.imshow("openpi_vlm_preview", vlm_display[:, :, ::-1])
                if autoplay:
                    k1 = _poll_preview_keys(cv2_mod, delay_ms=15)
                    if k1 == "quit":
                        print("Quit (q).")
                        break
                    if k1 == "reset":
                        print("Reset episode (r).")
                        obs = _reset_episode(env, int(args.wait_steps))
                        global_step = 0
                        last_executed_action = None
                        manipulate_chunks_remaining = 0
                        continue
                else:
                    cv2_mod.waitKey(1)
            else:
                from PIL import Image

                Image.fromarray(vlm_display).save(preview_path)

            vc_fm = _verb_coords_family_prompt(str(args.steering_prompt))
            skip_vlm_chunk = bool(vc_fm and manipulate_chunks_remaining > 0)

            print(f"\n--- Step {global_step} ---")
            if skip_vlm_chunk:
                print(
                    "Skipping VLM query (manipulate_chunk_length continuation); "
                    'using synthetic {"verb": "manipulate"}.'
                )
                raw = '{"verb": "manipulate"}'
                vis = vlm_input
                reasoning = ""
            else:
                backend = str(args.vlm_backend or "openai").lower()
                print(f"Querying VLM ({backend})...")
                try:
                    if backend == "gemini":
                        _plumb = len(getattr(args, "depth_plumb_layers", []) or []) > 0
                        _eef3 = (
                            np.asarray(obs_to_qpos(obs, variant), dtype=np.float32).reshape(-1)[:3]
                            if _plumb
                            else None
                        )
                        sp = str(args.steering_prompt).lower()
                        raw, vis = query_direction_steering_gemini(
                            vlm_input,
                            model=args.gemini_model,
                            timeout=args.gemini_timeout,
                            task_description=task_language,
                            thinking_budget=args.gemini_thinking_budget,
                            max_output_tokens=args.gemini_max_output_tokens,
                            temperature=args.gemini_temperature,
                            top_p=args.gemini_top_p,
                            top_k=args.gemini_top_k,
                            prompt_name=sp,
                            eef_pos_world=_eef3 if _plumb else None,
                            depth_plumb_sim=raw_env.sim if _plumb else None,
                            depth_plumb_obs=obs if _plumb else None,
                            depth_plumb_layers=(
                                getattr(args, "depth_plumb_layers", None) if _plumb else None
                            ),
                            return_vis=True,
                        )
                        reasoning, _ = extract_reasoning_and_direction_dict(raw)
                    else:
                        _plumb = len(getattr(args, "depth_plumb_layers", []) or []) > 0
                        _eef3 = (
                            np.asarray(obs_to_qpos(obs, variant), dtype=np.float32).reshape(-1)[:3]
                            if _plumb
                            else None
                        )
                        raw, vis, reasoning = query_direction_steering_openai(
                            vlm_input,
                            host=args.vlm_host,
                            port=args.vlm_port,
                            model=args.vlm_model,
                            timeout=args.vlm_timeout,
                            task_description=task_language,
                            previous_action=last_executed_action,
                            max_tokens=args.vlm_max_tokens,
                            temperature=args.vlm_temperature,
                            top_p=args.vlm_top_p,
                            top_k=args.vlm_top_k,
                            min_p=args.vlm_min_p,
                            return_vis=True,
                            return_reasoning=True,
                            prompt_name=str(args.steering_prompt),
                            eef_pos_world=_eef3,
                            depth_plumb_sim=raw_env.sim if _plumb else None,
                            depth_plumb_obs=obs if _plumb else None,
                            depth_plumb_layers=(
                                getattr(args, "depth_plumb_layers", None) if _plumb else None
                            ),
                        )
                except Exception as e:
                    manipulate_chunks_remaining = 0
                    print(f"VLM request failed: {e}")
                    if autoplay:
                        print("Autoplay: skipping this frame after VLM error.")
                        global_step += 1
                        continue
                    if _prompt_retry_quit("Request failed.") == "q":
                        break
                    continue

            if use_gui_window and cv2_mod is not None:
                vis_bgr = vis[:, :, ::-1]
                cv2_mod.imshow("openpi_vlm_preview", vis_bgr)
                if autoplay:
                    k2 = _autoplay_annotated_preview_hold(cv2_mod, vis_bgr, hold_ms=1000)
                    if k2 == "quit":
                        print("Quit (q).")
                        break
                    if k2 == "reset":
                        print("Reset episode (r).")
                        obs = _reset_episode(env, int(args.wait_steps))
                        global_step = 0
                        last_executed_action = None
                        manipulate_chunks_remaining = 0
                        continue
                else:
                    cv2_mod.waitKey(1)
            else:
                from PIL import Image

                Image.fromarray(vis).save(preview_path)
                if autoplay:
                    time.sleep(1.0)

            if (reasoning or "").strip():
                print(f"Reasoning:\n{reasoning.strip()}\n")
            print(f"Raw reply:\n{raw}\n")
            envelope = make_vlm_response_envelope(response_type_for(str(args.steering_prompt)), raw)
            _parse_kw = libero_steering_parse_base_kwargs(
                steering_prompt_name=str(args.steering_prompt),
                vlm_eef_state_base=bool(getattr(args, "vlm_eef_state_base", False)),
                qpos_vec=np.asarray(obs_to_qpos(obs, variant), dtype=np.float32),
                action_dim=int(args.action_dim),
            )
            parsed = parse_vlm_steering_envelope(
                envelope,
                action_dim=args.action_dim,
                steer_scale=float(args.steer_scale),
                invert_steering=bool(args.invert_vlm_steering),
                **_parse_kw,
            )
            print(
                "Parsed masked action (-1 = ignore dim): "
                f"{np.array2string(parsed.masked_action, precision=4, separator=', ')}"
            )
            print(
                "Merged final action: "
                f"{np.array2string(parsed.final_action, precision=4, separator=', ')}"
            )
            direction = parsed.unit_direction
            if parsed.use_base_only:
                if no_steer_mode == "base_policy":
                    if checkpoint_policy is None:
                        raise RuntimeError("checkpoint policy not initialized for base_policy mode")
                    action = _unguided_policy_first_action(
                        checkpoint_policy, obs, variant, int(args.action_dim)
                    )
                    print(
                        "Parsed steering: all-ignore (invalid or no direction) → using base_policy action; "
                        f"first3={np.array2string(action[:3], precision=4)}"
                    )
                else:
                    # No Pi0 in this script: default to static open-grip hold.
                    action = sample_libero_base_action(
                        args.action_dim, None, position_scale=0.0
                    )
                    print(
                        "Parsed steering: all-ignore (invalid or no direction) → zero-delta / open-grip base; "
                        f"first3={np.array2string(action[:3], precision=4)}"
                    )
            else:
                action = parsed.final_action
                print(
                    f"Parsed unit direction (EE frame): {np.array2string(direction, precision=4) if direction is not None else 'None'}\n"
                    f"Merged env action first3={np.array2string(action[:3], precision=4)}"
                )

            if autoplay:
                print("Autoplay: applying action without stdin prompt.")
            else:
                choice = _prompt_steer_decision()
                if choice == "q":
                    break
                if choice == "s":
                    print("Skipped env steps.")
                    manipulate_chunks_remaining = 0
                    global_step += 1
                    continue
                if choice == "n":
                    print("Re-querying (same observation)...")
                    manipulate_chunks_remaining = 0
                    continue

            act_list = action.tolist()
            print(f"Executing action (x{args.steps_per_accept}): first3={action[:3]}, ...")
            autoplay_quit_after_steps = False
            autoplay_reset_after_steps = False
            for _ in range(args.steps_per_accept):
                obs, reward, done, _ = env.step(act_list)
                last_executed_action = np.asarray(act_list, dtype=np.float32)
                global_step += 1
                step_vlm_input = obs_to_vlm_input(obs, variant)
                step_vlm_display = rgb_after_vlm_jpeg_pipeline(step_vlm_input)
                if use_gui_window and cv2_mod is not None:
                    cv2_mod.imshow("openpi_vlm_preview", step_vlm_display[:, :, ::-1])
                    if autoplay:
                        k3 = _poll_preview_keys(cv2_mod, delay_ms=15)
                        if k3 == "quit":
                            print("Quit (q).")
                            autoplay_quit_after_steps = True
                            break
                        if k3 == "reset":
                            print("Reset episode (r).")
                            obs = _reset_episode(env, int(args.wait_steps))
                            global_step = 0
                            last_executed_action = None
                            manipulate_chunks_remaining = 0
                            autoplay_reset_after_steps = True
                            break
                    else:
                        cv2_mod.waitKey(1)
                else:
                    from PIL import Image

                    Image.fromarray(step_vlm_display).save(preview_path)
                if done:
                    print(f"Episode done (reward={reward}). Resetting.")
                    manipulate_chunks_remaining = 0
                    obs = env.reset()
                    if isinstance(obs, (tuple, list)):
                        obs = obs[0]
                    for _ in range(max(0, args.wait_steps)):
                        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
                    break
            if not autoplay_quit_after_steps and not autoplay_reset_after_steps:
                if vc_fm:
                    if skip_vlm_chunk:
                        manipulate_chunks_remaining -= 1
                    elif _raw_json_verb_is_manipulate(raw):
                        mcl = max(1, int(getattr(args, "manipulate_chunk_length", 1)))
                        manipulate_chunks_remaining = mcl - 1
                    else:
                        manipulate_chunks_remaining = 0
            if autoplay_quit_after_steps:
                break
            if autoplay_reset_after_steps:
                continue
    finally:
        if use_gui_window and cv2_mod is not None:
            try:
                cv2_mod.destroyAllWindows()
            except Exception:
                pass
        env.close()


def main() -> None:
    """Stand-alone entrypoint — composes ``conf/`` (OmegaConf, no Hydra runtime) and calls run().

    Prefer ``python -m examples.vlm_steering.run script=interactive ...`` for the unified CLI.
    """
    from examples.vlm_steering._common import compose_vlm_steering_cfg

    overrides = ["script=interactive"] + [a for a in sys.argv[1:] if a.strip()]
    run(compose_vlm_steering_cfg(overrides))


if __name__ == "__main__":
    main()

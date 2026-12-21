#!/usr/bin/env python3
"""
LIBERO harness: **manual** steering text (stdin) parsed exactly like the VLM path.

Uses ``make_vlm_response_envelope(response_type_for(prompt), raw_text)`` and
``parse_vlm_steering_envelope`` — the same pipeline as ``interactive_steering_libero`` after the
model returns ``raw``. For ``verb_coords*`` prompts, paste the same JSON (optionally with leading
prose lines); see ``vlm_client/prompts/PROMPTS.txt``. If ``script.checkpoint_dir`` is set, parses
that yield **all-ignore** (no steering) and **skip** judgements step the environment with the first
``steps_per_accept`` actions from a plain Pi0 chunk instead of holding still.

Non-``direct`` **noise** modes (same as displayed / ``conf/noise/*.yaml``), e.g. ``noise=noise_inversion``,
shape each accept window with Pi0 via ``displayed_steering_libero._vlm_action_chunk_for_noise_mode``
(uses ``steps_per_accept`` as the chunk length). Requires ``checkpoint_dir`` and the usual noise knobs.

Run: ``python -m examples.vlm_steering.run script=manual ...`` (see ``shell/run_manual_task58.sh``).
Optional session logging: ``script.record_manual_steering=true`` and ``script.manual_steering_log_dir=/path``
writes ``run_meta.json``, ``steering_events.jsonl``, and ``images/*.png`` after each successful parse
and judgement (y/n/s/q); see ``shell/run_manual_task58_annotation_loop.sh``. With
``script.manual_include_wrist_camera=true``, each judgement writes two files,
``..._third.png`` and ``..._wrist.png`` (preview remains a single stacked view).

When the environment reports episode ``done``, the harness uses a fresh random ``env.reset()``.
Session length is controlled by ``script.max_episodes`` (default **1**, ``0`` = unlimited). Optional
``script.max_steps`` (``> 0``) caps total ``env.step`` calls (default **400** in ``conf/script/manual.yaml``;
``0`` = unlimited), including mid-chunk so accepts do not overshoot. With a live OpenCV window, **r** / **d**
are also read there (focus ``openpi_vlm_preview``). **Without** OpenCV, or at the judgement prompt, type
**r** or **d** at the terminal (same effect: **r** resets episode / step counter; **d** also resets episode tally
and re-seeds noise RNG). **r** / **d** at judgement do not write a log line.

**Display:** set ``script.manual_display_settings`` to a list of ``depth_plumb_layers`` presets.
If there is **more than one**, the live window (when OpenCV works) still shows the **first** preset; each
preview frame also writes multiple PNGs (``<preview_stem>_s0.png``, ``_s1.png``, …). If OpenCV is
unavailable (common with some EGL/headless setups), only those PNGs are written.

Set ``script.manual_include_wrist_camera=true`` to stack the LIBERO wrist (eye-in-hand) image
under the third-person view in the **live/file preview only** (224×224 each, same preprocessing as
Pi0 training; plumb overlays apply only to the third-person panel). Recorded session images are
**not** stacked: logging writes ``..._third.png`` and ``..._wrist.png`` per judgement (third uses the
first ``manual_display_settings`` preset when multiple are configured).
"""
from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime, timezone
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


from examples.vlm_steering.libero_obs import obs_to_qpos
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from examples.vlm_steering._common import (
    args_from_cfg,
    obs_to_vlm_input,
    obs_to_vlm_wrist_input,
    print_final_merged_run_config_yaml,
    rgb_after_vlm_jpeg_pipeline,
)
from examples.vlm_steering.core import coerce_depth_plumb_layers, overlay_gripper_depth_plumb_line
from examples.vlm_steering.libero_env_wrapper import LiberoEnvWrapper
from examples.vlm_steering.scripts import interactive_steering_libero as _interactive
from examples.vlm_steering.scripts.displayed_steering_libero import _vlm_action_chunk_for_noise_mode
from examples.vlm_steering.vlm_client import (
    ParsedSteeringAction,
    libero_steering_parse_base_kwargs,
    make_vlm_response_envelope,
    parse_vlm_steering_envelope,
    response_type_for,
    sample_libero_base_action,
)
from examples.vlm_steering.vlm_client.prompts import build_prompt
from examples.vlm_steering.vlm_client.reply_parse import extract_reasoning_and_direction_dict


def _prompt_steer_decision_manual() -> str:
    """After a parsed steering judgement: ``y``/``n``/``s``/``q``, or ``r``/``d`` (same as OpenCV keys)."""
    while True:
        line = input(
            "Judgement: [y]=accept & run env steps  [n]=re-enter steering (same frame)  "
            "[s]=skip (no step)  [q]=quit  [r]=reset episode (step 0)  [d]=discard run (fresh): "
        ).strip().lower()
        if line in ("y", "yes"):
            return "y"
        if line in ("n", "no"):
            return "n"
        if line in ("s", "skip"):
            return "s"
        if line in ("q", "quit"):
            return "q"
        if line in ("r", "reset"):
            return "r"
        if line in ("d", "discard"):
            return "d"
        print("  Please enter y, n, s, q, r, or d.")


def _prompt_human_steering_raw() -> str | None:
    """Read free-form steering text until an empty line; same string shape as a VLM reply."""
    print(
        "\nType or paste steering text (same format as the VLM for the selected prompt).\n"
        "End with an empty line (press Enter twice after your last line).  [Ctrl+D] / EOF also ends.\n"
        "Example last line: {\"verb\": \"move\", \"coords\": [-1, 0]}"
    )
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line == "":
            break
        lines.append(line)
    text = "\n".join(lines).strip()
    return text if text else None


def _parsed_steering_to_jsonable(parsed: ParsedSteeringAction) -> dict[str, Any]:
    ud = parsed.unit_direction
    return {
        "masked_action": np.asarray(parsed.masked_action, dtype=np.float64).reshape(-1).tolist(),
        "final_action": np.asarray(parsed.final_action, dtype=np.float64).reshape(-1).tolist(),
        "use_base_only": bool(parsed.use_base_only),
        "unit_direction": (
            None if ud is None else np.asarray(ud, dtype=np.float64).reshape(-1).tolist()
        ),
    }


class _ManualSteeringSessionRecorder:
    """Write ``images/*.png`` and append ``steering_events.jsonl``.

    Without wrist camera: one PNG per ``manual_display_settings`` variant (filename includes the label).
    With ``manual_include_wrist_camera``: two PNGs per judgement, ``*_third.png`` and ``*_wrist.png``.
    """

    def __init__(
        self,
        log_dir: pathlib.Path,
        *,
        benchmark: str,
        task_id: int,
        steering_prompt: str,
        depth_plumb_layers: list[str],
        manual_preview_settings: list[list[str]],
        seed: int,
        action_dim: int,
        steps_per_accept: int,
        task_language: str | None = None,
        manual_include_wrist_camera: bool = False,
    ) -> None:
        self._log_dir = pathlib.Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._images = self._log_dir / "images"
        self._images.mkdir(parents=True, exist_ok=True)
        self._jsonl = self._log_dir / "steering_events.jsonl"
        self._seq = 0
        meta = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "benchmark": benchmark,
            "task_id": task_id,
            "steering_prompt": steering_prompt,
            "depth_plumb_layers": list(depth_plumb_layers),
            "manual_preview_settings": [list(x) for x in manual_preview_settings],
            "manual_include_wrist_camera": bool(manual_include_wrist_camera),
            "seed": seed,
            "action_dim": action_dim,
            "steps_per_accept": steps_per_accept,
        }
        tl = (task_language or "").strip()
        if tl:
            meta["task_language"] = tl
        (self._log_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self._manual_include_wrist_camera = bool(manual_include_wrist_camera)

    def log_judgement(
        self,
        *,
        global_step: int,
        vis_bundles: list[tuple[str, np.ndarray]],
        raw_steering: str,
        reasoning: str,
        envelope: dict[str, Any],
        parsed: ParsedSteeringAction,
        judgement: str,
        record_split_third_wrist: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self._seq += 1
        stem = f"{self._seq:05d}_step{global_step:04d}_{judgement}"
        from PIL import Image

        relpaths: list[str] = []
        if self._manual_include_wrist_camera:
            if record_split_third_wrist is None:
                raise ValueError(
                    "log_judgement with manual_include_wrist_camera requires "
                    "record_split_third_wrist=(third_rgb_u8, wrist_rgb_u8)"
                )
            for tag, vis_rgb in (
                ("third", record_split_third_wrist[0]),
                ("wrist", record_split_third_wrist[1]),
            ):
                img = np.asarray(vis_rgb, dtype=np.uint8)
                if img.ndim != 3 or img.shape[2] != 3:
                    raise ValueError(
                        f"record_manual_steering expects HxWx3 RGB uint8 for {tag}, got {img.shape}"
                    )
                fn = f"{stem}_{tag}.png"
                Image.fromarray(img).save(self._images / fn)
                relpaths.append(f"images/{fn}")
        else:
            if not vis_bundles:
                raise ValueError("log_judgement requires at least one (label, rgb) bundle")
            for label, vis_rgb in vis_bundles:
                img = np.asarray(vis_rgb, dtype=np.uint8)
                if img.ndim != 3 or img.shape[2] != 3:
                    raise ValueError(
                        f"record_manual_steering expects HxWx3 RGB uint8, got {img.shape}"
                    )
                safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:80]
                fn = f"{stem}_{safe}.png"
                Image.fromarray(img).save(self._images / fn)
                relpaths.append(f"images/{fn}")
        row: dict[str, Any] = {
            "seq": self._seq,
            "global_step": int(global_step),
            "judgement": judgement,
            "image_relpath": relpaths[0],
            "image_relpaths": relpaths,
            "raw_steering": raw_steering,
            "reasoning_prefix": reasoning,
            "envelope": envelope,
            "parsed": _parsed_steering_to_jsonable(parsed),
        }
        with self._jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _normalized_manual_display_settings(args: Any) -> tuple[list[list[str]], list[str]]:
    """Layer presets for previews; falls back to ``args.depth_plumb_layers`` as a single preset."""
    raw = getattr(args, "manual_display_settings", None)
    if raw is not None:
        try:
            outer = list(raw)
        except TypeError:
            outer = []
        if len(outer) > 0:
            layer_lists: list[list[str]] = []
            labels: list[str] = []
            for i, item in enumerate(outer):
                layer_lists.append(coerce_depth_plumb_layers(item))
                labels.append(f"s{i}")
            return layer_lists, labels
    layers = list(getattr(args, "depth_plumb_layers", []) or [])
    return [layers], ["s0"]


def _manual_vis_bundles(
    *,
    obs: Any,
    variant: Any,
    raw_env: OffScreenRenderEnv,
    vlm_display_u8: np.ndarray,
    display_layer_lists: list[list[str]],
    display_labels: list[str],
    wrist_display_u8: np.ndarray | None = None,
) -> list[tuple[str, np.ndarray]]:
    base = np.asarray(vlm_display_u8, dtype=np.uint8)
    eef3 = np.asarray(obs_to_qpos(obs, variant), dtype=np.float32).reshape(-1)[:3]
    bundles: list[tuple[str, np.ndarray]] = []
    for layers, lab in zip(display_layer_lists, display_labels):
        if layers:
            vis = overlay_gripper_depth_plumb_line(
                base.copy(),
                eef3,
                depth_plumb_sim=raw_env.sim,
                depth_plumb_obs=obs,
                depth_plumb_layers=layers,
            )
        else:
            vis = np.asarray(base, dtype=np.uint8)
        vis = np.asarray(vis, dtype=np.uint8)
        if wrist_display_u8 is not None:
            w = np.asarray(wrist_display_u8, dtype=np.uint8)
            if w.shape[2] != 3 or vis.shape[2] != 3 or w.shape[1] != vis.shape[1]:
                raise ValueError(
                    f"wrist/third shape mismatch for stacking: wrist {w.shape} vs third-person {vis.shape}"
                )
            vis = np.vstack([vis, w])
        bundles.append((lab, vis))
    return bundles


def _manual_third_and_wrist_jpeg_displays(
    obs: Any, variant: Any, *, include_wrist: bool
) -> tuple[np.ndarray, np.ndarray | None]:
    """Third-person preview (and optional wrist) after the same JPEG round-trip as the live preview."""
    third = rgb_after_vlm_jpeg_pipeline(obs_to_vlm_input(obs, variant))
    if not include_wrist:
        return third, None
    wrist = rgb_after_vlm_jpeg_pipeline(obs_to_vlm_wrist_input(obs, variant))
    return third, wrist


def _emit_manual_previews(
    *,
    use_gui_window_eff: bool,
    cv2_mod: Any,
    preview_path: pathlib.Path,
    bundles: list[tuple[str, np.ndarray]],
) -> None:
    if use_gui_window_eff and cv2_mod is not None:
        cv2_mod.imshow("openpi_vlm_preview", bundles[0][1][:, :, ::-1])
        cv2_mod.waitKey(1)
        return
    from PIL import Image

    if len(bundles) == 1:
        Image.fromarray(bundles[0][1]).save(preview_path)
        return
    stem = preview_path.stem
    suf = preview_path.suffix or ".png"
    parent = preview_path.parent
    for label, vis in bundles:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:120]
        Image.fromarray(vis).save(parent / f"{stem}_{safe}{suf}")


def _manual_discard_restart_session(
    env: LiberoEnvWrapper, wait_steps: int, *, seed: int
) -> tuple[Any, np.random.Generator]:
    """Random init, warmup dummy steps, fresh step counter / episode budget / noise RNG (see OpenCV **d**)."""
    obs = _interactive._reset_episode(env, wait_steps)
    return obs, np.random.default_rng(int(seed))


def run(cfg: DictConfig) -> None:
    """Run manual stdin steering with the same parse/merge path as ``interactive_steering_libero``."""
    args = args_from_cfg(cfg)
    print_final_merged_run_config_yaml(args, program="manual_steering_libero")

    if bool(getattr(args, "autoplay", False)):
        raise SystemExit("script.autoplay is not used for script=manual (always type steering at stdin).")

    no_steer_mode = str(getattr(args, "no_steer_action_mode", "hold")).strip().lower()
    if no_steer_mode not in {"hold", "base_policy"}:
        raise ValueError(
            f"Unsupported no_steer_action_mode={no_steer_mode!r}; expected 'hold' or 'base_policy'"
        )
    ckpt_dir_raw = str(getattr(args, "checkpoint_dir", "")).strip()
    if no_steer_mode == "base_policy" and not ckpt_dir_raw:
        raise ValueError("no_steer_action_mode=base_policy requires script.checkpoint_dir to be set.")
    checkpoint_policy = None
    if ckpt_dir_raw:
        phost = str(getattr(args, "policy_host", "localhost"))
        pport = int(getattr(args, "policy_port", 8000))
        checkpoint_policy = WebsocketClientPolicy(phost, pport)
        print(
            f"Connected Pi0 base policy client to ws://{phost}:{pport} "
            f"(no-steer / skip chunks use the first {int(args.steps_per_accept)} rows of infer()).\n"
        )

    noise_mode = str(getattr(args, "vlm_noise_steering", "direct")).lower()
    if noise_mode != "direct" and checkpoint_policy is None:
        raise SystemExit(
            f"Manual steering with noise={noise_mode!r} requires script.checkpoint_dir (Pi0 policy)."
        )
    if noise_mode != "direct":
        print(
            f"Manual Pi0 noise shaping: vlm_noise_steering={noise_mode!r} "
            f"(chunk_len=steps_per_accept={int(args.steps_per_accept)}).\n"
        )

    include_wrist = bool(getattr(args, "manual_include_wrist_camera", False))
    if include_wrist:
        print(
            "Wrist camera: enabled — preview/record stack eye-in-hand under third-person "
            "(224×224 each; same preprocessing as Pi0).\n"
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

    display_layer_lists, display_labels = _normalized_manual_display_settings(args)
    use_multi_preview = len(display_layer_lists) > 1
    _plumb_prompt = any(len(s) > 0 for s in display_layer_lists)

    png_override = pathlib.Path(args.preview_png) if str(args.preview_png).strip() else None
    cv2_mod, use_gui_window, preview_path = _interactive._setup_preview_sink(preview_png_override=png_override)
    # Always show the first preview bundle when a GUI window is available.
    use_gui_window_eff = bool(use_gui_window)
    if use_multi_preview and use_gui_window_eff:
        print(
            f"manual_display_settings: {len(display_layer_lists)} variants; "
            f"display uses first setting ({display_labels[0]}), others are for saved previews.\n"
            "OpenCV keys (focus `openpi_vlm_preview`): q=quit, r=reset episode, "
            "d=discard run from step 0.\n"
        )
    elif use_multi_preview:
        print(
            f"manual_display_settings: {len(display_layer_lists)} variants; "
            f"writing multiple PNGs per frame beside:\n  {preview_path.resolve()}\n"
        )
    elif not use_gui_window:
        print(
            f"No interactive OpenCV display; writing preview frames to:\n  {preview_path.resolve()}\n"
            "Install OpenCV HighGUI + DISPLAY for a live window "
            "(q=quit, r=reset episode, d=discard run & restart from step 0)."
        )
    elif use_gui_window_eff:
        print(
            "OpenCV `openpi_vlm_preview`: q=quit, r=reset episode, "
            "d=discard run (step 0, episodes_completed reset, RNG re-seeded).\n"
        )

    print(f"Task: {task.name}\nLanguage: {task_language!r}\n")

    recorder: _ManualSteeringSessionRecorder | None = None
    if bool(getattr(args, "record_manual_steering", False)):
        log_dir_raw = str(getattr(args, "manual_steering_log_dir", "")).strip()
        if not log_dir_raw:
            raise SystemExit(
                "script.record_manual_steering=true requires script.manual_steering_log_dir "
                "(directory for images/ and steering_events.jsonl)."
            )
        recorder = _ManualSteeringSessionRecorder(
            pathlib.Path(log_dir_raw),
            benchmark=str(args.benchmark),
            task_id=int(args.task_id),
            steering_prompt=str(args.steering_prompt),
            depth_plumb_layers=list(getattr(args, "depth_plumb_layers", []) or []),
            manual_preview_settings=list(display_layer_lists),
            seed=int(args.seed),
            action_dim=int(args.action_dim),
            steps_per_accept=int(args.steps_per_accept),
            task_language=task_language or None,
            manual_include_wrist_camera=include_wrist,
        )
        print(
            f"Recording manual steering to {pathlib.Path(log_dir_raw).resolve()}\n"
            "  (each y/n/s/q after a successful parse → PNG(s) + one JSONL line)\n"
        )
    try:
        hint = build_prompt(
            str(args.steering_prompt).lower(),
            task_language or None,
            overlay_depth_plumb=_plumb_prompt,
        )
        print("--- Reference prompt (what the VLM would see) ---\n")
        print(hint)
        print("\n--- End reference ---\n")
    except Exception as e:
        print(f"(Could not print reference prompt for this selection: {e})\n")

    obs = env.reset()
    if isinstance(obs, (tuple, list)):
        obs = obs[0]
    for _ in range(max(0, args.wait_steps)):
        obs, _, _, _ = env.step(_interactive.LIBERO_DUMMY_ACTION)

    if include_wrist and "robot0_eye_in_hand_image" not in obs:
        raise SystemExit(
            "script.manual_include_wrist_camera=true but observation has no "
            "'robot0_eye_in_hand_image'; use a LIBERO env that exposes the wrist camera."
        )

    max_steps_cap = int(getattr(args, "max_steps", 0) or 0)
    if max_steps_cap > 0:
        print(f"Stopping after {max_steps_cap} total env steps.\n")
    max_episodes_raw = int(getattr(args, "max_episodes", 1) or 0)
    unlimited_episodes = max_episodes_raw <= 0
    if unlimited_episodes:
        print("Episode cap: unlimited (script.max_episodes <= 0).\n")
    else:
        print(f"Stopping after {max_episodes_raw} completed episode(s) (env done).\n")

    print("--- Task instruction (LIBERO language goal) ---")
    print((task_language.strip() if task_language else "(none)"))
    print("--- End task instruction ---\n")

    global_step = 0
    episodes_completed = 0
    last_executed_action = None
    rng = np.random.default_rng(int(args.seed))
    try:
        while True:
            if max_steps_cap > 0 and global_step >= max_steps_cap:
                print(f"Reached script.max_steps={max_steps_cap}; exiting.")
                break
            if use_gui_window_eff and cv2_mod is not None:
                k0 = _interactive._poll_preview_keys(cv2_mod, delay_ms=15)
                if k0 == "quit":
                    print("Quit (q).")
                    break
                if k0 == "reset":
                    print("Reset episode (r).")
                    obs = _interactive._reset_episode(env, int(args.wait_steps))
                    global_step = 0
                    last_executed_action = None
                    continue
                if k0 == "discard":
                    print(
                        "Discard (d): new random init, global_step=0, episodes_completed reset, RNG re-seeded.\n"
                    )
                    obs, rng = _manual_discard_restart_session(
                        env, int(args.wait_steps), seed=int(args.seed)
                    )
                    global_step = 0
                    last_executed_action = None
                    episodes_completed = 0
                    continue

            third_disp, wrist_disp = _manual_third_and_wrist_jpeg_displays(
                obs, variant, include_wrist=include_wrist
            )
            preview_bundles = _manual_vis_bundles(
                obs=obs,
                variant=variant,
                raw_env=raw_env,
                vlm_display_u8=np.asarray(third_disp, dtype=np.uint8),
                display_layer_lists=display_layer_lists,
                display_labels=display_labels,
                wrist_display_u8=wrist_disp,
            )
            _emit_manual_previews(
                use_gui_window_eff=use_gui_window_eff,
                cv2_mod=cv2_mod,
                preview_path=preview_path,
                bundles=preview_bundles,
            )

            print(f"\n--- Step {global_step} (manual steering) ---")
            raw = _prompt_human_steering_raw()
            if raw is None:
                print("Empty input; try again.")
                continue

            reasoning, _d0 = extract_reasoning_and_direction_dict(raw)
            if (reasoning or "").strip():
                print(f"Non-JSON prefix:\n{reasoning.strip()}\n")
            print(f"Raw steering text:\n{raw}\n")

            try:
                envelope = make_vlm_response_envelope(
                    response_type_for(str(args.steering_prompt)), raw
                )
            except Exception as e:
                print(f"Envelope build failed: {e}")
                if _interactive._prompt_retry_quit("Fix text and retry?") == "q":
                    break
                continue

            _parse_kw = libero_steering_parse_base_kwargs(
                steering_prompt_name=str(args.steering_prompt),
                vlm_eef_state_base=bool(getattr(args, "vlm_eef_state_base", False)),
                qpos_vec=np.asarray(obs_to_qpos(obs, variant), dtype=np.float32),
                action_dim=int(args.action_dim),
            )
            try:
                parsed = parse_vlm_steering_envelope(
                    envelope,
                    action_dim=args.action_dim,
                    steer_scale=float(args.steer_scale),
                    invert_steering=bool(args.invert_vlm_steering),
                    **_parse_kw,
                )
            except Exception as e:
                print(f"Parse failed: {e}")
                if _interactive._prompt_retry_quit("Fix text and retry?") == "q":
                    break
                continue

            print(
                "Parsed masked action (-1 = ignore dim): "
                f"{np.array2string(parsed.masked_action, precision=4, separator=', ')}"
            )
            print(
                "Merged final action: "
                f"{np.array2string(parsed.final_action, precision=4, separator=', ')}"
            )
            direction = parsed.unit_direction
            n_chunk = max(1, int(args.steps_per_accept))
            if parsed.use_base_only:
                if checkpoint_policy is not None:
                    step_actions = _interactive._unguided_policy_chunk_prefix(
                        checkpoint_policy, obs, variant, int(args.action_dim), n_chunk
                    )
                    a0 = step_actions[0]
                    print(
                        "Parsed steering: all-ignore → Pi0 chunk (one env row per step in this window); "
                        f"first row first3={np.array2string(a0[:3], precision=4)}"
                    )
                else:
                    hold = sample_libero_base_action(args.action_dim, None, position_scale=0.0)
                    step_actions = [hold.copy() for _ in range(n_chunk)]
                    print(
                        "Parsed steering: all-ignore → zero-delta / open-grip (no checkpoint_dir); "
                        f"first3={np.array2string(hold[:3], precision=4)}"
                    )
            elif noise_mode != "direct":
                steer = np.asarray(parsed.final_action, dtype=np.float32)
                if checkpoint_policy is None:
                    step_actions = [steer.copy() for _ in range(n_chunk)]
                    print(
                        f"noise={noise_mode!r} needs Pi0; using direct merged action first3="
                        f"{np.array2string(steer[:3], precision=4)}"
                    )
                else:
                    try:
                        step_actions = _vlm_action_chunk_for_noise_mode(
                            args=args,
                            parsed=parsed,
                            direction=direction,
                            checkpoint_policy=checkpoint_policy,
                            obs=obs,
                            variant=variant,
                            rng=rng,
                            run_idx=int(episodes_completed),
                            global_step=int(global_step),
                            chunk_len=n_chunk,
                        )
                        a0 = step_actions[0]
                        print(
                            f"Pi0 noise shaping ({noise_mode}): len={len(step_actions)} "
                            f"first row first3={np.array2string(a0[:3], precision=4)}"
                        )
                    except Exception as e:
                        step_actions = [steer.copy() for _ in range(n_chunk)]
                        print(
                            f"Pi0 noise shaping ({noise_mode}) failed ({e!r}); "
                            f"fallback direct merged first3={np.array2string(steer[:3], precision=4)}"
                        )
            else:
                steer = np.asarray(parsed.final_action, dtype=np.float32)
                step_actions = [steer.copy() for _ in range(n_chunk)]
                print(
                    f"Parsed unit direction (EE frame): "
                    f"{np.array2string(direction, precision=4) if direction is not None else 'None'}\n"
                    f"Merged env action first3={np.array2string(steer[:3], precision=4)}"
                )

            choice = _prompt_steer_decision_manual()
            if choice not in ("r", "d") and recorder is not None:
                record_split: tuple[np.ndarray, np.ndarray] | None = None
                if include_wrist:
                    assert wrist_disp is not None
                    rec_third_only = _manual_vis_bundles(
                        obs=obs,
                        variant=variant,
                        raw_env=raw_env,
                        vlm_display_u8=np.asarray(third_disp, dtype=np.uint8),
                        display_layer_lists=display_layer_lists,
                        display_labels=display_labels,
                        wrist_display_u8=None,
                    )
                    record_split = (
                        np.asarray(rec_third_only[0][1], dtype=np.uint8),
                        np.asarray(wrist_disp, dtype=np.uint8),
                    )
                recorder.log_judgement(
                    global_step=global_step,
                    vis_bundles=preview_bundles,
                    raw_steering=raw,
                    reasoning=reasoning or "",
                    envelope=envelope,
                    parsed=parsed,
                    judgement=choice,
                    record_split_third_wrist=record_split,
                )
            if choice == "q":
                break
            if choice == "r":
                print("Reset episode (r, terminal).")
                obs = _interactive._reset_episode(env, int(args.wait_steps))
                global_step = 0
                last_executed_action = None
                continue
            if choice == "d":
                print(
                    "Discard (d, terminal): new random init, global_step=0, "
                    "episodes_completed reset, RNG re-seeded.\n"
                )
                obs, rng = _manual_discard_restart_session(
                    env, int(args.wait_steps), seed=int(args.seed)
                )
                global_step = 0
                last_executed_action = None
                episodes_completed = 0
                continue
            if choice == "s":
                if checkpoint_policy is not None:
                    print(
                        f"Skip: advancing env with Pi0 chunk (x{n_chunk}), ignoring parsed steering for this window."
                    )
                    step_actions = _interactive._unguided_policy_chunk_prefix(
                        checkpoint_policy, obs, variant, int(args.action_dim), n_chunk
                    )
                else:
                    print("Skipped env steps (no checkpoint_dir — no env advance).")
                    global_step += 1
                    continue
            elif choice == "n":
                print("Re-enter steering for the same observation...")
                continue

            print(f"Executing env steps (x{len(step_actions)}): first row first3={step_actions[0][:3]}, ...")
            session_done = False
            step_cap_hit = False
            step_hard_discard = False
            for act in step_actions:
                if max_steps_cap > 0 and global_step >= max_steps_cap:
                    print(
                        f"Reached script.max_steps={max_steps_cap}; stopping before further env steps in this chunk."
                    )
                    step_cap_hit = True
                    break
                act_list = np.asarray(act, dtype=np.float32).tolist()
                obs, reward, done, _ = env.step(act_list)
                last_executed_action = np.asarray(act_list, dtype=np.float32)
                global_step += 1
                step_third, step_wrist = _manual_third_and_wrist_jpeg_displays(
                    obs, variant, include_wrist=include_wrist
                )
                step_bundles = _manual_vis_bundles(
                    obs=obs,
                    variant=variant,
                    raw_env=raw_env,
                    vlm_display_u8=np.asarray(step_third, dtype=np.uint8),
                    display_layer_lists=display_layer_lists,
                    display_labels=display_labels,
                    wrist_display_u8=step_wrist,
                )
                _emit_manual_previews(
                    use_gui_window_eff=use_gui_window_eff,
                    cv2_mod=cv2_mod,
                    preview_path=preview_path,
                    bundles=step_bundles,
                )
                if use_gui_window_eff and cv2_mod is not None:
                    k_step = _interactive._poll_preview_keys(cv2_mod, delay_ms=15)
                    if k_step == "discard":
                        print(
                            "\nDiscard (d): aborting chunk; new random init, global_step=0, "
                            "episodes_completed reset, RNG re-seeded.\n"
                        )
                        obs, rng = _manual_discard_restart_session(
                            env, int(args.wait_steps), seed=int(args.seed)
                        )
                        global_step = 0
                        last_executed_action = None
                        episodes_completed = 0
                        step_hard_discard = True
                        break
                if done:
                    print(f"Episode done (reward={reward}).")
                    last_executed_action = None
                    episodes_completed += 1
                    if not unlimited_episodes and episodes_completed >= max_episodes_raw:
                        print(f"Reached script.max_episodes={max_episodes_raw}; exiting.")
                        session_done = True
                        break
                    print("Resetting to a new random init state.")
                    obs = env.reset()
                    if isinstance(obs, (tuple, list)):
                        obs = obs[0]
                    for _ in range(max(0, args.wait_steps)):
                        obs, _, _, _ = env.step(_interactive.LIBERO_DUMMY_ACTION)
                    break
            if step_hard_discard:
                continue
            if session_done:
                break
            if step_cap_hit:
                break
    finally:
        if use_gui_window_eff and cv2_mod is not None:
            try:
                cv2_mod.destroyAllWindows()
            except Exception:
                pass
        env.close()


def main() -> None:
    from examples.vlm_steering._common import compose_vlm_steering_cfg

    overrides = ["script=manual"] + [a for a in sys.argv[1:] if a.strip()]
    run(compose_vlm_steering_cfg(overrides))


if __name__ == "__main__":
    main()

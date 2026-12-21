"""Compose the modular ``conf/`` YAML tree into the flat ``SimpleNamespace`` shape consumed by the
scripts (``scripts/*_steering_libero.py``), and provide ``compose_vlm_steering_cfg`` which builds
the ``DictConfig`` from that tree without requiring Hydra.

We replicate the small subset of Hydra compose behaviour we need:
  1. Read ``conf/config.yaml``; collect its ``defaults`` list (``group: value`` pairs).
  2. For each group, load ``conf/<group>/<value>.yaml`` and merge it under the ``<group>`` key.
  3. Apply CLI overrides (``group=value`` group selections, and ``group.field=value`` field
     overrides) via ``OmegaConf``.
  4. Resolve OmegaConf interpolations (e.g. ``${environment.libero_env_action_dim}``).

This avoids depending on a working Hydra installation while keeping an identical ``conf/`` layout;
switching back to Hydra is a one-function change in ``compose_vlm_steering_cfg``.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict

from omegaconf import DictConfig, OmegaConf

from examples.vlm_steering.core import coerce_depth_plumb_layers

__all__ = ["args_from_cfg", "compose_vlm_steering_cfg"]


# Hydra ``client.backend`` value -> legacy ``args.vlm_backend`` value used by the scripts.
_BACKEND_MAP = {
    "openai_compatible": "openai",
    "openai": "openai",
    "gemini": "gemini",
}


def _g(d: Dict[str, Any], key: str, default: Any) -> Any:
    """Dict-get with default that tolerates ``None`` entries (treated as missing)."""
    val = d.get(key, default)
    return default if val is None else val


def args_from_cfg(cfg: DictConfig) -> SimpleNamespace:
    """Flatten composed config into a SimpleNamespace whose attributes match legacy script usage."""
    raw: Dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]

    env = raw.get("environment") or {}
    sc = raw.get("script") or {}
    pol = raw.get("policy") or {}
    pr = raw.get("prompt") or {}
    cl = raw.get("client") or {}
    ns = raw.get("noise") or {}

    backend_raw = str(_g(cl, "backend", "openai_compatible")).lower()
    backend = _BACKEND_MAP.get(backend_raw, backend_raw)

    is_openai = backend == "openai"
    is_gemini = backend == "gemini"

    # Request controls (timeout / max_tokens / sampling). ``client/*.yaml`` is the canonical home;
    # ``script.vlm_timeout`` / ``script.vlm_max_tokens`` remain as back-compat fallbacks because they
    # predate the ``client/`` group. The OpenAI sampler knobs (``temperature`` / ``top_p`` / ``top_k`` /
    # ``min_p``) are ONLY in client/* — previously they were silently ignored at the call site, so
    # editing ``client/openai_compatible.yaml`` had no effect.
    if is_openai:
        vlm_timeout = float(_g(cl, "timeout_s", _g(sc, "vlm_timeout", 60.0)))
        vlm_max_tokens = int(_g(cl, "max_tokens", _g(sc, "vlm_max_tokens", 2048)))
        vlm_temperature = float(_g(cl, "temperature", 0.6))
        vlm_top_p = float(_g(cl, "top_p", 0.95))
        vlm_top_k = int(_g(cl, "top_k", 40))
        vlm_min_p = float(_g(cl, "min_p", 0.0))
    else:
        vlm_timeout = float(_g(sc, "vlm_timeout", 60.0))
        vlm_max_tokens = int(_g(sc, "vlm_max_tokens", 2048))
        vlm_temperature = 0.6
        vlm_top_p = 0.95
        vlm_top_k = 40
        vlm_min_p = 0.0

    return SimpleNamespace(
        # ---- Globals ----
        config="",
        seed=int(_g(raw, "seed", 0)),
        action_dim=int(_g(raw, "action_dim", _g(env, "libero_env_action_dim", 7))),
        # ---- Environment ----
        benchmark=str(_g(env, "benchmark_name", "libero_spatial")),
        task_id=int(_g(env, "task_id", 0)),
        # ---- Prompt ----
        steering_prompt=str(_g(pr, "name", "planar")).lower(),
        steer_scale=float(_g(pr, "steer_scale", 0.5)),
        invert_vlm_steering=bool(_g(pr, "invert_vlm_steering", False)),
        # ---- VLM client (legacy script uses ``vlm_*`` for openai, ``gemini_*`` for gemini) ----
        vlm_backend=backend,
        vlm_host=str(_g(cl, "host", "localhost")) if is_openai else "localhost",
        vlm_port=int(_g(cl, "port", 8000)) if is_openai else 8000,
        vlm_model=str(_g(cl, "model", "")) if is_openai else "",
        # OpenAI sampler knobs from ``client/openai_compatible.yaml`` (now actually plumbed).
        vlm_temperature=vlm_temperature,
        vlm_top_p=vlm_top_p,
        vlm_top_k=vlm_top_k,
        vlm_min_p=vlm_min_p,
        gemini_model=str(_g(cl, "model", "gemini-2.5-flash")) if is_gemini else "gemini-2.5-flash",
        gemini_timeout=float(_g(cl, "timeout_s", 120.0)) if is_gemini else 120.0,
        # Gemini ``max_output_tokens`` lives in ``client/gemini.yaml``; falls back to script.vlm_max_tokens
        # for back-compat (previously the script-level value always won).
        gemini_max_output_tokens=int(_g(cl, "max_output_tokens", _g(sc, "vlm_max_tokens", 2048))) if is_gemini else 2048,
        gemini_thinking_budget=int(_g(cl, "thinking_budget", 1024)),
        gemini_temperature=float(_g(cl, "temperature", 0.6)),
        gemini_top_p=float(_g(cl, "top_p", 0.95)),
        gemini_top_k=int(_g(cl, "top_k", 40)),
        # Policy action semantics for steering that scores Pi0 chunks vs VLM direction (coord_opt / best_of_n).
        # Per-noise YAML may set ``action_representation`` to override the global default.
        action_representation=str(
            _g(ns, "action_representation", _g(raw, "action_representation", "delta"))
        ).lower(),
        # ---- Noise steering (mode-specific fields default to legacy values when absent) ----
        vlm_noise_steering=str(_g(ns, "mode", "direct")).lower(),
        vlm_noise_direction_scale=float(_g(ns, "direction_scale", 0.05)),
        vlm_coord_opt_k=float(
            _g(ns, "pre_final_noise_std", _g(ns, "k", 0.1))
        ),
        # coord_opt-only knobs: surfaced so changes in ``conf/noise/coord_opt.yaml`` actually take
        # effect (previously hardcoded at the call site / never read).
        vlm_coord_opt_fd_delta=float(_g(ns, "fd_delta", 0.05)),
        vlm_coord_opt_max_iters=int(_g(ns, "max_iters", 2)),
        vlm_coord_opt_score_num_steps=int(_g(ns, "score_num_steps", 5)),
        vlm_inversion_num_steps=int(_g(ns, "num_steps", 10)),
        # 1.0 matches ``conf/noise/noise_inversion.yaml`` and the training pipeline
        # default in ``launch_train_with_vlm_steering.py``. Keeping these in sync is
        # essential -- a smaller scale here silently shrinks the synthetic delta chunk
        # (``chunk[:, :3] = unit_dir * scale`` in ``_synthetic_steering_chunk``), so the
        # inverted noise carries a much weaker steering signal.
        vlm_inversion_action_scale=float(_g(ns, "action_scale", 1.0)),
        # Pi0 noise tensor width. ``noise_dim`` lives in ``conf/noise/{noise_direct,noise_inversion,
        # best_of_n}.yaml`` (32 in all of them today); previously hardcoded at every call site.
        # ``horizon`` is intentionally NOT threaded — it is policy-dependent (10 for pi05, 50 for pi0)
        # and computed via ``_pi0_action_horizon(checkpoint_config)``.
        noise_dim=int(_g(ns, "noise_dim", 32)),
        # ---- Script (harness) ----
        camera_resolution=int(_g(sc, "camera_resolution", 256)),
        wait_steps=int(_g(sc, "wait_steps", 20)),
        vlm_timeout=vlm_timeout,
        vlm_max_tokens=vlm_max_tokens,
        display_backend=str(_g(sc, "backend", "render")).lower(),
        preview_png=str(_g(sc, "preview_png", "")),
        # Displayed (and optional interactive) script fields
        vlm_steps=int(_g(sc, "vlm_steps", 0)),
        max_steps=int(_g(sc, "max_steps", 0)),
        # Displayed: rollout cap = ``num_runs`` if set, else ``max_episodes``, else 10. Manual uses
        # ``max_episodes`` for per-session completed-episode cap (small); displayed.yaml uses large max_episodes.
        num_runs=int(_g(sc, "num_runs", _g(sc, "max_episodes", 10))),
        min_episodes=int(_g(sc, "min_episodes", 1)),
        vlm_only=bool(_g(sc, "vlm_only", False)),
        checkpoint_query_freq=int(_g(sc, "checkpoint_query_freq", 5)),
        regularize=int(_g(sc, "regularize", -1)),
        post_policy_steps_per_infer=int(_g(sc, "post_policy_steps_per_infer", 5)),
        post_policy=str(_g(sc, "post_policy", "checkpoint")),
        random_scale=float(_g(sc, "random_scale", 0.05)),
        fixed_action_csv=str(_g(sc, "fixed_action_csv", "")),
        checkpoint_config=str(_g(sc, "checkpoint_config", _g(pol, "openpi_config", "pi0_libero_90"))),
        checkpoint_dir=str(_g(sc, "checkpoint_dir", "")),
        eef_plot_out=str(_g(sc, "eef_plot_out", "")),
        eef_plot_arrow_scale=float(_g(sc, "eef_plot_arrow_scale", 0.025)),
        results_dir=str(_g(sc, "results_dir", ".")),
        results_json=str(_g(sc, "results_json", "")),
        no_results_json=bool(_g(sc, "no_results_json", False)),
        # Interactive-only
        steps_per_accept=int(_g(sc, "steps_per_accept", 5)),
        manipulate_chunk_length=max(1, int(_g(sc, "manipulate_chunk_length", 1))),
        no_steer_action_mode=str(_g(sc, "no_steer_action_mode", "hold")).lower(),
        autoplay=bool(_g(sc, "autoplay", False)),
        # Depth plumb on VLM image: non-empty ``depth_plumb_layers`` only (see ``core.coerce_depth_plumb_layers``).
        depth_plumb_layers=coerce_depth_plumb_layers(_g(sc, "depth_plumb_layers", None)),
        vlm_eef_state_base=bool(_g(sc, "vlm_eef_state_base", False)),
        # Manual steering session log (``scripts/manual_steering_libero``): PNG per judgement + JSONL events.
        record_manual_steering=bool(_g(sc, "record_manual_steering", False)),
        manual_steering_log_dir=str(_g(sc, "manual_steering_log_dir", "")),
        # Manual-only: episode cap (``<= 0`` = unlimited). Completed = env reported ``done`` after a step.
        max_episodes=int(_g(sc, "max_episodes", 1)),
        # Manual-only: list of ``depth_plumb_layers`` presets; replaces ``depth_plumb_layers`` for previews
        # when set. If len > 1, only the first preset is shown in the live OpenCV window (when available);
        # other presets are still written as extra PNGs. See ``manual_steering_libero``.
        manual_display_settings=_g(sc, "manual_display_settings", None),
        # Manual-only: stack LIBERO wrist (eye-in-hand) under the third-person preview and include in recorded PNGs.
        manual_include_wrist_camera=bool(_g(sc, "manual_include_wrist_camera", False)),
    )


def compose_vlm_steering_cfg(overrides: list[str] | None = None) -> DictConfig:
    """Load and compose ``vlm_steering/conf/`` using OmegaConf only (no Hydra runtime needed).

    Override syntax (identical to Hydra CLI):
      - ``group=value``       — swap which YAML is loaded for that group
                                e.g. ``script=interactive``, ``client=gemini``, ``noise=coord_opt``
      - ``group.field=value`` — override a leaf value inside an already-loaded group
                                e.g. ``environment.task_id=14``, ``script.num_runs=5``
      - root fields like ``action_representation=absolute`` (no dot, but also not a known group)
        are applied as root-level overrides.
    """
    import pathlib

    conf_dir = pathlib.Path(__file__).resolve().parent.parent / "conf"

    # --- parse CLI overrides ---------------------------------------------------
    ov_list: list[str] = list(overrides or [])

    # Collect known group names from the defaults list of config.yaml so we can
    # distinguish "group=value" (group selection) from "root_field=value".
    root_yaml = OmegaConf.load(conf_dir / "config.yaml")
    defaults_raw = OmegaConf.to_container(root_yaml, resolve=False).get("defaults", [])  # type: ignore[union-attr]
    known_groups: set[str] = set()
    default_selections: dict[str, str] = {}
    for item in defaults_raw:
        if isinstance(item, dict):
            for grp, val in item.items():
                known_groups.add(grp)
                default_selections[grp] = str(val)

    # Split CLI overrides into group selections vs field/root overrides.
    group_selections: dict[str, str] = {}
    field_overrides: list[str] = []
    for ov in ov_list:
        if "=" not in ov:
            raise ValueError(f"Invalid override (no '='): {ov!r}")
        key, val = ov.split("=", 1)
        if "." not in key and key in known_groups:
            group_selections[key] = val
        else:
            field_overrides.append(ov)

    # --- compose ---------------------------------------------------------------
    # Start from root config scalar fields (seed, action_representation, …).
    root_scalars = {
        k: v
        for k, v in OmegaConf.to_container(root_yaml, resolve=False).items()  # type: ignore[union-attr]
        if k != "defaults"
    }
    composed: DictConfig = OmegaConf.create(root_scalars)  # type: ignore[assignment]

    # Load each group YAML (using CLI selection or default).
    for grp, default_val in default_selections.items():
        selected = group_selections.get(grp, default_val)
        yaml_path = conf_dir / grp / f"{selected}.yaml"
        if not yaml_path.is_file():
            raise FileNotFoundError(
                f"Config not found for group={grp!r} value={selected!r}: {yaml_path}"
            )
        group_cfg = OmegaConf.load(yaml_path)
        composed = OmegaConf.merge(composed, OmegaConf.create({grp: group_cfg}))  # type: ignore[assignment]

    # Apply field overrides (group.field=val or root_field=val).
    if field_overrides:
        override_cfg = OmegaConf.from_dotlist(field_overrides)
        composed = OmegaConf.merge(composed, override_cfg)  # type: ignore[assignment]

    # Resolve interpolations (${environment.libero_env_action_dim}, etc.).
    OmegaConf.resolve(composed)
    return composed

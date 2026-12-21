# `_common` — shared utilities for the `vlm_steering` package

This module hosts the small bits that don't belong to any one subfolder: the VLM-facing image pipeline (shared with DSRL training), the run-config printer, and the Hydra `compose` → flat-namespace bridge.

## Modules

| File | Role |
|------|------|
| `image_pipeline.py` | `obs_to_vlm_input` + `rgb_after_vlm_jpeg_pipeline`. **Single** implementation of VLM-facing RGB, shared with `examples.train_utils_sim_variable.obs_to_vlm_rgb`. |
| `run_config_dump.py` | `print_final_merged_run_config_yaml(args, program=…)` — emits a YAML dump of the resolved run config to stdout at the start of each script. |
| `cfg_resolver.py` | `compose_vlm_steering_cfg(overrides)` (lazy Hydra import) and `args_from_cfg(cfg)` (DictConfig → `SimpleNamespace` consumed by the legacy script bodies). |

## Image pipeline

| Symbol | Role |
|--------|------|
| `obs_to_vlm_input(obs, variant)` | `uint8` HWC RGB: LIBERO = agentview, flip + `resize_with_pad(224,224)`; ALOHA cube = `pixels["top"]` same size. **Not** the SAC 64×64 image. |
| `rgb_after_vlm_jpeg_pipeline(rgb, jpeg_quality=…)` | Encode/decode through JPEG so preview matches what OpenAI / Gemini receive on the wire. |
| `VLM_JPEG_QUALITY` | Default JPEG `quality` (see constants table). |

```
env obs  →  obs_to_vlm_input  →  (optional) client base64 pipeline  →  VLM
                    ↓
         rgb_after_vlm_jpeg_pipeline  →  on-disk preview / overlay
```

Training calls `obs_to_vlm_input` (or the delegating `obs_to_vlm_rgb`) for the same tensor the VLM would get **before** wire compression; the harness additionally runs `rgb_after_vlm_jpeg_pipeline` for **display** parity only.

## Hydra cfg resolver (`cfg_resolver.py`)

The scripts under `scripts/` keep their original `args.<name>` style by reading a flat `SimpleNamespace`. `args_from_cfg` is the **only** place that knows how the modular YAML groups (`environment/`, `script/`, `client/`, `prompt/`, `noise/`, …) map to those legacy attribute names. Two notable mappings:

| Hydra group/value          | Legacy `args.*`            | Notes |
|----------------------------|----------------------------|-------|
| `client.backend=openai_compatible` | `vlm_backend=openai`        | renamed for clarity in YAML; legacy scripts still see `"openai"` / `"gemini"` |
| `client.{timeout_s,max_tokens,temperature,top_p,top_k,min_p}` (openai) | `vlm_{timeout,max_tokens,temperature,top_p,top_k,min_p}` | All six plumbed to `query_*_steering_openai`; `script.vlm_timeout` / `script.vlm_max_tokens` remain back-compat fallbacks for the first two |
| `client.max_output_tokens` (gemini) | `gemini_max_output_tokens` | falls back to `script.vlm_max_tokens` |
| `prompt.name`              | `steering_prompt`          | drives parser branch (`planar` vs `two_axis`); `prompt.response_type` is documentation only — script picks via `_packaged_response_type_for_steering_prompt` |
| `noise.mode`               | `vlm_noise_steering`       | `direct \| noise_direct \| coord_opt \| noise_inversion` |
| `noise.noise_dim`          | `noise_dim`                | Pi0 noise tensor width; `noise.horizon` is intentionally NOT threaded (computed from policy via `_pi0_action_horizon`) |
| `noise.{fd_delta,max_iters,score_num_steps}` (coord_opt) | `vlm_coord_opt_{fd_delta,max_iters,score_num_steps}` | passed to `infer_pi0_coordinate_optimize_noise` |
| `script.checkpoint_dir`    | `checkpoint_dir`           | absent for `client=*` only runs |

**Informational-only YAML keys (not consumed at runtime):** `environment.env`, `prompt.response_type`, `image.{vlm_rgb_size,resize_image}`, `runtime_env.*`, `noise/best_of_n.yaml` (whole file — not wired into displayed/interactive harnesses), and `noise.horizon` in `noise_direct.yaml` / `noise_inversion.yaml` / `best_of_n.yaml`.

`compose_vlm_steering_cfg` lazy-imports Hydra to keep `_common` consumers (e.g. older DSRL code paths) free of a hard Hydra requirement at import time.

## Constants (fixed in code; change rarely)

| Constant | Value | Change when |
|----------|-------|-------------|
| `VLM_JPEG_QUALITY` | `85` | Matching a different client quality breaks preview–server parity; keep aligned with vLLM/Gemini client settings. |
| VLM square size in `obs_to_vlm_input` | `224` | Pi0 + DSRL training contract; do not change without retraining. |

## Changeable (YAML)

| Key | Where | Effect |
|-----|-------|--------|
| `image.vlm_rgb_size` | `conf/image/default.yaml` | Documented target size; code currently uses 224 in `image_pipeline` — keep in sync. |
| `image.resize_image` | `conf/image/default.yaml` | DSRL / SAC encoder (e.g. 64); **separate** from VLM 224. |

**Minimal surface:** treat **224** and **VLM_JPEG_QUALITY** as fixed; vary benchmark / task in `conf/environment/`, not these.

## Branches / fallbacks

- **Env branch:** `variant.env == "libero"` vs `"aloha_cube"`; unknown env → `NotImplementedError`.
- **No network fallback here** — failures are upstream in the harness.

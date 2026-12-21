# `vlm_client` — VLM HTTP backends, prompts, typed responses

## Purpose

- Build **text + image** requests to a **OpenAI-compatible** server (vLLM, Qwen, etc.) or **Gemini** (Vertex / Generative Language API).
- Label model output with a **type envelope** (`{type, response: {raw}}`) so **parsing does not depend on the model to echo a schema name** — the caller sets `type` to match the prompt family.

## Shared utilities (within this folder)

| Module | Role |
|--------|------|
| `client.py` | `query_steering_raw_text` / `VLMSteeringClient` — one entrypoint, branches on `endpoint` + `steering_prompt`. |
| `openai_direction_query.py` | JPEG base64, OpenAI client, `query_*_steering_openai` per prompt style. |
| `gemini_direction_query.py` | Same for Gemini HTTP. |
| `gemini_http.py` | Low-level JSON POST, Vertex token, etc. |
| `prompts/` | One module per prompt + a registry. See `prompts/SPEC.md`. |
| `reply_parse.py` | Extract JSON / dict-like blobs from free-form model text. |
| `typed_response.py` | Envelope types, `parse_vlm_steering_envelope` → `masked_action`, `final_action`, `use_base_only`. |

## Code paths (query → parse)

1. **Endpoint:** `gemini` vs `openai_compatible` (see `client.EndpointName`).
2. **Steering prompt:** `planar` → direction JSON/text path; `two_axis` → `ax1`/`ax2` path. Selection comes from `conf/prompt/<name>.yaml` (`prompt.name`).
3. **Parse:** `typ in {planar_packaged, planar_core}` → planar mask; `typ == two_axis_packaged` → two-axis mask; else → all-ignore (`use_base_only`).

## Response type constants (fixed; used by callers)

| Constant | String value | Parser |
|----------|--------------|--------|
| `VLM_RESPONSE_TYPE_PLANAR_DIRECTION_PACKAGED` | `planar_direction_packaged` | Planar |
| `VLM_RESPONSE_TYPE_PLANAR_DIRECTION_CORE` | `planar_direction_core` | Planar |
| `VLM_RESPONSE_TYPE_TWO_AXIS_PACKAGED` | `two_axis_packaged` | Two-axis |

The same strings are emitted by each `prompts/<name>.RESPONSE_TYPE` and listed in the per-prompt YAML (`conf/prompt/<name>.yaml: response_type:`).

## Enumerated API types (fixed set)

| Type | Values |
|------|--------|
| `EndpointName` | `gemini`, `openai_compatible` |
| `SteeringPromptName` | `planar`, `two_axis` |

## Hyperparameters — **YAML-first**

**Prefer** the modular Hydra config under `conf/client/<name>.yaml` and `conf/prompt/<name>.yaml` over Python defaults / new CLI flags. The Python query functions still accept kwargs for direct use; the harness scripts feed them from the resolved config.

| Parameter family | Typical default | Configure in |
|------------------|-----------------|--------------|
| OpenAI base URL | `http://{host}:{port}/v1` | `client/openai_compatible.yaml: host, port` |
| Timeout / tokens / temperature / top_p / top_k | see `client/*.yaml` | `conf/client/*.yaml` |
| Gemini model id | `gemini-2.5-flash` | `client/gemini.yaml: model` |
| Planar / two-axis steer scale | `0.5` | `conf/prompt/<name>.yaml: steer_scale` |
| Invert steering sign | `false` | `conf/prompt/<name>.yaml: invert_vlm_steering` |

**Minimal changeable set at the client boundary:** `client=<name>`, `prompt=<name>`, and the dotted overrides on those groups (e.g. `client.port=8001`, `prompt.steer_scale=0.3`).

## Branches & fallbacks

- **Invalid / missing direction text:** masked action all `-1` → `use_base_only=True` → harness uses **unguided Pi0** (if loaded) or zero hold (see `scripts/SPEC.md`).
- **JSON parse failure:** same as all-ignore for steering dims; gripper / unused dims may still follow `merge_masked_steering_with_base` rules.
- **Gemini without API key (non-Vertex):** `RuntimeError` with message pointing to `GEMINI_API_KEY` / `GOOGLE_API_KEY` or Vertex ADC.

`sample_libero_base_action` (zeros + open grip) is a **synthetic** merge base for parsing only when no policy is used; it is not the same as a Pi0 `infer` action.

## Legacy

Some DSRL code may call `examples.vlm_steering_core.query_vlm_direction` (older prompt). New Libero code should use this package + `typed_response` for consistent envelopes.

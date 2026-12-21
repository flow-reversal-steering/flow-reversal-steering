# `vlm_client/prompts` — prompt builders + registry

One module per **prompt type**, plus a small registry. Callers (the OpenAI / Gemini query modules and harness scripts) resolve a prompt by **name** rather than by direct import, so adding a new prompt is "drop a file + add to registry + add a `conf/prompt/<name>.yaml`".

## Layout

| File | Role |
|------|------|
| `__init__.py` | Registry (`PROMPT_REGISTRY: Dict[str, PromptSpec]`), `build_prompt(name, …)`, `response_type_for(name)`, `VERB_COORDS_STYLE_PROMPTS` (empty: verb/coords no longer forces depth-plumb), plus back-compat aliases. |
| `planar.py` | Planar direction (left/right/closer/farther booleans). `RESPONSE_TYPE = "planar_direction_packaged"`. |
| `two_axis.py` | Two-axis (`ax1` ∈ {left, right, none}, `ax2` ∈ {closer, farther, none}). `RESPONSE_TYPE = "two_axis_packaged"`. |
| `verb_coords.py` | Verb + coords (``manipulate`` / ``move``); registry keys ``verb_coords_one_stage`` and legacy ``verb_coords``. |

## Prompt module contract

Each `prompts/<name>.py` module **must** expose:

| Symbol | Type | Semantics |
|--------|------|-----------|
| `RESPONSE_TYPE` | `str` | Envelope `type` string the parser uses to pick the masking branch (must match a constant in `..typed_response`). |
| `build_prompt(task_description: str | None, **kwargs) -> str` | callable | Returns the full instruction text (no images). Extra kwargs are prompt-specific (e.g. `previous_action_json` for `planar`). |

Register the new module in `__init__.py` (`PROMPT_REGISTRY["<name>"] = PromptSpec(...)`) and add a sibling `conf/prompt/<name>.yaml` with at least `name`, `response_type`, `steer_scale`, and `invert_vlm_steering`. The harness then accepts `prompt=<name>` automatically.

## Why a registry?

- **No `if/elif` ladders** in the query and harness modules.
- **Stable string keys** (`"planar"`, `"two_axis"`) match `conf/prompt/<name>.yaml` filenames and the `prompt.name` value, keeping CLI/YAML/code in lockstep.
- **Back-compat:** legacy callers that imported `build_direction_steering_prompt` / `build_two_axis_steering_prompt` keep working via aliases in `__init__.py`.

## Cross-references

- Parser side: `vlm_client/typed_response.py` (`parse_vlm_steering_envelope` branches on the same `RESPONSE_TYPE` strings).
- Config side: `conf/prompt/<name>.yaml` (one YAML per prompt; `vlm_steering/SPEC.md` has the full layout).

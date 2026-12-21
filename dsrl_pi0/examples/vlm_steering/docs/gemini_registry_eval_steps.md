# Running Gemini eval on a benchmark registry (web UI)

This guide is for the **Gemini steering eval** HTTP UI (`scripts/gemini_eval_http_ui.py`), using a **benchmark registry YAML** (see `manual_eval_registry.py` and `conf/benchmark_registry/*.yaml`).

---

## 1. Prerequisites

### Environment

- **Python path:** Run from `dsrl_pi0` with `openpi` (repo root) and `dsrl_pi0` on `PYTHONPATH`, same as other `examples.vlm_steering` scripts. Typical pattern:

  ```bash
  cd /path/to/openpi/dsrl_pi0
  export OPENPI_ROOT=/path/to/openpi   # repo root, unless you use absolute paths everywhere
  python examples/vlm_steering/scripts/gemini_eval_http_ui.py
  ```

  On Windows (PowerShell), set `$env:OPENPI_ROOT` instead of `export`.

- **Gemini auth (pick one):**
  - **Google AI Studio:** set `GEMINI_API_KEY` or `GOOGLE_API_KEY`.
  - **Vertex:** follow `vlm_client/gemini_http.py` (project + ADC, optional `GEMINI_USE_VERTEX`).

The UI polls `/status`; if Gemini is not configured, registry eval will fail with a clear error.

### Registry file

Your YAML should define:

- `version` (optional; often `1`)
- `root` — base directory for **relative** session paths (resolved as `OPENPI_ROOT / root` when `root` is relative; if `root` is absolute, it is used as-is)
- `benchmarks` — list of `{ id, label, sessions }`

Each **session** is either:

- a string path (all images under `images/` that the eval considers), or
- a mapping `{ path: <relpath>, include_images: [basename, ...] }` for a subset (as written by `benchmark_registry_editor_http.py`).

Every session directory must contain at least `images/` and `steering_events.jsonl` (and normally `run_meta.json` for task metadata).

---

## 2. Start the server

Default URL: **http://127.0.0.1:7861**

Optional flags:

```bash
python examples/vlm_steering/scripts/gemini_eval_http_ui.py --host 127.0.0.1 --port 7861
```

Open that URL in a browser.

---

## 3. Display settings (registry vs single-session)

**Registry eval (Step 2)** — By default, **Infer display indices from registry sessions** is on: the server walks every resolved session path from the selected benchmarks, scans `images/` for filenames containing `_s0`, `_s1`, …, and evaluates the **union** of those indices (filtered by each session’s `include_images` when present; sessions with an empty `include_images` list are skipped for this inference). You do **not** need to set **Session dir** or click **Load display settings** for registry runs unless you turn inference off.

**Override:** Uncheck **Infer display indices from registry sessions**, then use **Session dir** → **Load display settings** and tick the `s*` boxes you want. That same selection applies to **all** registry sessions in the run.

**Single-session eval** — Still uses **Session dir** + **Load display settings** (or whatever that card requires).

---

## 4. Prompt and model options

- **Prompt:** Paste the full steering prompt (same rules as the Qwen UI). Placeholders like `{layer|text}` depend on `manual_preview_settings` per session; see the in-page hint. Include `__TASK__` anywhere in the template to substitute the per-session LIBERO language goal (from `run_meta.json` / benchmark + `task_id`), same wording as `verb_coords.build_prompt` (`The task is: "…"` or unspecified).

- **Subset (optional):** Comma-separated substrings; only image **filenames** containing at least one token are evaluated (in addition to display-setting and registry `include_images` filters).

- **verb_mode:** If checked, match is on the JSON `verb` field only.

- **Model / timeout / tokens / temperature / top_p / top_k:** Same as single-session eval; applied to every image in the registry run.

---

## 5. Registry section (steps 1–2 in the UI)

### Step 1 — Load benchmarks

1. In **Registry YAML**, enter the path to your file:
   - Relative to `OPENPI_ROOT` (e.g. `dsrl_pi0/examples/vlm_steering/conf/benchmark_registry/my.yaml`), or  
   - An absolute path.

2. Click **1) Load benchmarks**.

3. A checkbox list appears: `label (id) — ok sessions X/Y`. Uncheck benchmarks you do **not** want in this run.

“ok” means the UI could resolve the path and see `images/` + `steering_events.jsonl`. If `Y` is wrong, fix `root` or session paths in the YAML and reload.

### Step 2 — Run registry eval

1. Ensure display behavior matches what you want: default **infer** from registry sessions, or uncheck it and use **Section 3** session controls. Set **Section 4** (prompt, etc.).

2. Click **2) Run registry eval**.

This calls Gemini for each selected image row across all sessions in the selected benchmarks (respecting `include_images` when present). It can take a long time and many API calls.

---

## 6. What you get back

On success:

- **Summary line** at the top (`#sum`): high-level counts per benchmark/session; when inference is on, it includes which display indices were used.
- **(3) Match rate by task / by benchmark** in the aggregate block (`#reg-aggregate`).
- **(4) Mismatches by task** with benchmark labels (`#reg-mismatches`).
- **Per-row table** (`#results`): thumbnails, match / no match, full prompt, ground truth vs predicted, raw model reply — with `benchmark_id` in the caption.

If the response contains `error`, read the message (missing paths, no Gemini auth, empty `benchmark_ids`, no display indices inferred or selected, etc.).

---

## 7. Quick checklist

| Step | Action |
|------|--------|
| 1 | `OPENPI_ROOT` + Gemini credentials set |
| 2 | Start `gemini_eval_http_ui.py`, open browser |
| 3 | (Registry) Leave **Infer display…** checked, or uncheck and set **Session dir** → **Load display settings** → ≥ one `s*` |
| 4 | Fill **Prompt**, optional subset / verb_mode / model knobs |
| 5 | **Registry YAML** path → **1) Load benchmarks** → adjust benchmark checkboxes |
| 6 | **2) Run registry eval** |

---

## 8. Troubleshooting

| Symptom | Things to check |
|--------|------------------|
| `Registry file not found` | Path relative to `OPENPI_ROOT` vs absolute; working directory is not used for resolution — `OPENPI_ROOT` is. |
| `No sessions for the selected benchmark ids` | Session paths under `root`; typos; folders missing `images/` or `steering_events.jsonl`. |
| `Gemini not configured` | API key or Vertex setup. |
| `Select at least one display setting` | With inference off: load display settings and tick at least one checkbox. With inference on: ensure sessions have `images/` with `_sN` in names or `manual_preview_settings` in `run_meta.json`. |
| Task shows as unspecified in prompt | `run_meta.json` should include task text (`task_language`, `instruction`, etc.) or resolvable `benchmark` + `task_id` (LIBERO benchmarks must be loadable — see `session_context.py`). |
| Wrong task ids / display matrix | Session’s `run_meta.json` should match how you logged (multi-view `s0`/`s1`/…). |
| Fewer images than expected | Registry `include_images`; filename subset; display-setting filter. |

For registry layout and helpers, see `manual_eval_registry.py`. For building registries with image checkboxes, see `scripts/benchmark_registry_editor_http.py`.

#!/usr/bin/env python3
"""LLM-as-optimizer loop: refine a VLM steering prompt using session images + JSONL ground truth.

Uses the same OpenAI-compatible endpoint (e.g. vLLM + Qwen3-VL-8B) for:
- per-image eval (vision + current prompt), and
- text-only meta-prompts that propose an improved instruction.

Failure buckets use a structural error signature so the *same kind* of mistake is grouped;
each bucket sends **one representative example** and **count** to the optimizer model.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
from collections import defaultdict
from typing import Any, Optional

import numpy as np
from PIL import Image

from examples.vlm_steering.scripts import qwen_eval_http_ui as eval_ui
from examples.vlm_steering.vlm_client.prompts import build_prompt
from examples.vlm_steering.vlm_client.reply_parse import extract_reasoning_and_direction_dict


def _norm(x: Any) -> Any:
    return eval_ui._norm(x)


def _error_kind(g: Any | None, pred: Any | None) -> str:
    """Stable key for grouping failures of the same kind."""
    if g is None:
        return "no_ground_truth"
    if pred is None:
        return "predicted_json_missing_or_unparseable"
    ng = _norm(g)
    np = _norm(pred)
    if ng == np:
        return "_match"
    if not isinstance(ng, dict) or not isinstance(np, dict):
        return "non_object_json_shape_mismatch"
    keys_g = set(ng)
    keys_p = set(np)
    only_g = sorted(keys_g - keys_p)
    only_p = sorted(keys_p - keys_g)
    common = sorted(keys_g & keys_p)
    parts: list[str] = []
    if only_g:
        parts.append("missing_in_pred:" + ",".join(only_g))
    if only_p:
        parts.append("extra_in_pred:" + ",".join(only_p))
    for k in common:
        if ng[k] != np[k]:
            parts.append(f"wrong_value:{k}")
    return "|".join(parts) if parts else "dict_equal_after_norm_unexpected"


def _truncate(s: str, n: int) -> str:
    s = s.strip()
    if len(s) <= n:
        return s
    return s[: n - 3] + "..."


def _collect_display_indices(img_dir: pathlib.Path) -> list[int]:
    found: set[int] = set()
    for x in img_dir.iterdir():
        if not x.is_file() or x.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            continue
        if "_s" in x.stem:
            try:
                found.add(int(x.stem.rsplit("_s", 1)[1]))
            except ValueError:
                found.add(0)
        else:
            found.add(0)
    return sorted(found)


def _run_eval(
    *,
    session_dir: str,
    prompt_text: str,
    selected_indices: list[int],
    host: str,
    port: int,
    model: str,
    timeout: float,
    max_tokens: int,
    temperature: float,
    top_p: float,
    max_samples: int,
) -> tuple[int, int, int, list[dict[str, Any]]]:
    root, img_dir, js = eval_ui._session(session_dir)
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Missing images dir: {img_dir}")
    if not js.exists():
        raise FileNotFoundError(f"Missing steering_events.jsonl: {js}")
    gt_map = eval_ui._gt(js)
    files = sorted(
        [x for x in img_dir.iterdir() if x.is_file() and x.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}]
    )
    rows: list[dict[str, Any]] = []
    n = ok = 0
    for fp in files:
        sidx = 0
        if "_s" in fp.stem:
            try:
                sidx = int(fp.stem.rsplit("_s", 1)[1])
            except ValueError:
                sidx = 0
        if sidx not in selected_indices:
            continue
        if max_samples > 0 and n >= max_samples:
            break
        n += 1
        img = np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8)
        raw = eval_ui._query(img, prompt_text, host, port, model, timeout, max_tokens, temperature, top_p)
        _r, pred = extract_reasoning_and_direction_dict(raw)
        g = gt_map.get(fp.name)
        matched = g is not None and _norm(g) == _norm(pred)
        if matched:
            ok += 1
        rows.append(
            {
                "image": fp.name,
                "display_setting": f"s{sidx}",
                "match": matched,
                "ground_truth_json": json.dumps(g, ensure_ascii=False, sort_keys=True) if g is not None else "",
                "predicted_json": json.dumps(pred, ensure_ascii=False, sort_keys=True) if pred is not None else "",
                "raw_reply": raw,
            }
        )
    mism = n - ok
    return n, ok, mism, rows


def _group_failure_buckets(rows: list[dict[str, Any]], *, raw_trunc: int) -> dict[str, dict[str, Any]]:
    buckets: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r.get("match"):
            continue
        gt_s = (r.get("ground_truth_json") or "").strip()
        g = json.loads(gt_s) if gt_s else None
        pred_s = (r.get("predicted_json") or "").strip()
        pred = json.loads(pred_s) if pred_s else None
        kind = _error_kind(g, pred)
        if kind not in buckets:
            buckets[kind] = {
                "count": 0,
                "example": {
                    "image": r["image"],
                    "ground_truth_json": gt_s or "(none)",
                    "predicted_json": pred_s or "(none)",
                    "raw_reply_truncated": _truncate(str(r.get("raw_reply", "")), raw_trunc),
                },
            }
        buckets[kind]["count"] += 1
    return buckets


def _query_text(
    prompt: str,
    *,
    host: str,
    port: int,
    model: str,
    timeout: float,
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    from openai import OpenAI

    c = OpenAI(api_key="EMPTY", base_url=f"http://{host}:{int(port)}/v1")
    r = c.chat.completions.create(
        model=(model or "").strip() or "Qwen/Qwen3-VL-8B-Instruct",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=int(max_tokens),
        temperature=float(temperature),
        top_p=float(top_p),
        timeout=float(timeout),
    )
    return (r.choices[0].message.content or "").strip()


def _extract_revised_prompt(optimizer_reply: str) -> Optional[str]:
    text = optimizer_reply.strip()
    m = re.search(r"```(?:prompt)?\s*\n([\s\S]*?)\n```", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*\n([\s\S]*?)\n```", text)
    if m2:
        return m2.group(1).strip()
    return None


def _build_meta_prompt(
    *,
    current_prompt: str,
    n: int,
    ok: int,
    mism: int,
    buckets: dict[str, dict[str, Any]],
) -> str:
    lines = [
        "You are improving instructions for a vision-language model (Qwen-VL) used for robot steering.",
        "The model sees a camera image plus your instruction text and must end its reply with a single JSON object",
        "giving steering / direction parameters (same schema as in the current instruction).",
        "",
        "CURRENT INSTRUCTION (full text, verbatim):",
        "-----",
        current_prompt,
        "-----",
        "",
        f"EVALUATION ON A LABELED FOLDER: {n} images with ground-truth JSON from human steering logs.",
        f"- Correct: {ok}",
        f"- Incorrect: {mism}",
        "",
        "Below, each block is ONE TYPE of error. For each type we give the NUMBER of times it occurred",
        "and ONE representative example (image filename, ground truth JSON, model-predicted JSON, truncated raw reply).",
        "Use this to revise the instruction so these failure modes become less likely.",
        "",
    ]
    for kind in sorted(buckets.keys(), key=lambda k: -buckets[k]["count"]):
        b = buckets[kind]
        ex = b["example"]
        lines.append(f"### Error type: `{kind}`")
        lines.append(f"- **count**: {b['count']}")
        lines.append(f"- **example image**: `{ex['image']}`")
        lines.append(f"- **ground_truth_json**: {ex['ground_truth_json']}")
        lines.append(f"- **predicted_json**: {ex['predicted_json']}")
        lines.append(f"- **raw_reply (truncated)**: {ex['raw_reply_truncated']}")
        lines.append("")
    lines.extend(
        [
            "Respond with ONLY the full REVISED instruction text, wrapped in a markdown fence labeled `prompt`, e.g.:",
            "```prompt",
            "... your improved instruction ...",
            "```",
            "Do not add commentary outside the fence.",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session-dir", type=str, required=True)
    p.add_argument("--host", type=str, default="localhost")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-VL-8B-Instruct",
        help="Same model for eval (vision) and optimizer (text-only) by default.",
    )
    p.add_argument("--max-iters", type=int, default=5)
    p.add_argument("--eval-timeout", type=float, default=120.0)
    p.add_argument("--eval-max-tokens", type=int, default=1024)
    p.add_argument("--eval-temperature", type=float, default=0.0)
    p.add_argument("--eval-top-p", type=float, default=0.95)
    p.add_argument("--optimizer-timeout", type=float, default=120.0)
    p.add_argument("--optimizer-max-tokens", type=int, default=4096)
    p.add_argument("--optimizer-temperature", type=float, default=0.3)
    p.add_argument("--optimizer-top-p", type=float, default=0.95)
    p.add_argument("--raw-trunc", type=int, default=900, help="Max chars of raw model reply per bucket example.")
    p.add_argument("--max-samples", type=int, default=0, help="Cap evaluated images (0 = all).")
    p.add_argument(
        "--selected-display-indices",
        type=str,
        default="",
        help="Comma-separated s-indices (e.g. 0,1,2). Empty = all indices present under images/.",
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--initial-prompt-file", type=pathlib.Path, help="Path to UTF-8 file with full prompt text.")
    g.add_argument("--prompt-name", type=str, help="Registry name, e.g. planar (uses --task-description).")
    p.add_argument("--task-description", type=str, default="", help="Optional; passed to build_prompt when using --prompt-name.")
    p.add_argument("--output-dir", type=pathlib.Path, default=None, help="Write iteration JSON + final prompt here.")
    args = p.parse_args()

    if args.prompt_name:
        prompt_text = build_prompt(args.prompt_name, args.task_description or None)
    else:
        prompt_text = args.initial_prompt_file.read_text(encoding="utf-8")

    _, img_dir, _ = eval_ui._session(args.session_dir)
    if args.selected_display_indices.strip():
        selected = [int(x.strip()) for x in args.selected_display_indices.split(",") if x.strip()]
    else:
        selected = _collect_display_indices(img_dir)
    if not selected:
        selected = [0]

    if not eval_ui._ping(args.host, args.port):
        raise SystemExit(f"Model not reachable at {args.host}:{args.port}")

    out_dir = args.output_dir
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    current = prompt_text
    for it in range(args.max_iters):
        t0 = time.time()
        n, ok, mism, rows = _run_eval(
            session_dir=args.session_dir,
            prompt_text=current,
            selected_indices=selected,
            host=args.host,
            port=args.port,
            model=args.model,
            timeout=args.eval_timeout,
            max_tokens=args.eval_max_tokens,
            temperature=args.eval_temperature,
            top_p=args.eval_top_p,
            max_samples=args.max_samples,
        )
        dt = time.time() - t0
        print(f"[iter {it}] evaluated={n} correct={ok} mismatches={mism} ({dt:.1f}s)")

        if mism == 0:
            print("No mismatches; stopping.")
            if out_dir is not None:
                (out_dir / "final_prompt.txt").write_text(current, encoding="utf-8")
                (out_dir / "last_iter.json").write_text(
                    json.dumps({"iter": it, "n": n, "ok": ok, "mism": mism, "early_stop": "all_match"}, indent=2),
                    encoding="utf-8",
                )
            return

        buckets = _group_failure_buckets(rows, raw_trunc=args.raw_trunc)
        optimizable = {k: v for k, v in buckets.items() if k != "no_ground_truth"}
        no_gt = buckets.get("no_ground_truth", {}).get("count", 0)
        if no_gt:
            print(f"  (skipped {no_gt} failures with no ground-truth JSON for bucket examples sent to optimizer)")

        if not optimizable:
            print("Only no_ground_truth failures; cannot optimize. Stopping.")
            if out_dir is not None:
                (out_dir / "final_prompt.txt").write_text(current, encoding="utf-8")
            return

        meta = _build_meta_prompt(current_prompt=current, n=n, ok=ok, mism=mism, buckets=optimizable)
        opt_reply = _query_text(
            meta,
            host=args.host,
            port=args.port,
            model=args.model,
            timeout=args.optimizer_timeout,
            max_tokens=args.optimizer_max_tokens,
            temperature=args.optimizer_temperature,
            top_p=args.optimizer_top_p,
        )
        nxt = _extract_revised_prompt(opt_reply)
        if not nxt:
            print("Optimizer did not return a ```prompt fenced block; keeping previous prompt.")
            print("--- optimizer raw (truncated) ---")
            print(_truncate(opt_reply, 2000))
            nxt = current

        record = {
            "iter": it,
            "n": n,
            "ok": ok,
            "mism": mism,
            "buckets": {k: {"count": v["count"], "example": v["example"]} for k, v in optimizable.items()},
            "optimizer_reply_truncated": _truncate(opt_reply, 4000),
            "prompt_before": current,
            "prompt_after": nxt,
        }
        if out_dir is not None:
            (out_dir / f"iter_{it:02d}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            (out_dir / f"prompt_iter_{it:02d}.txt").write_text(nxt, encoding="utf-8")

        current = nxt

    if out_dir is not None:
        (out_dir / "final_prompt.txt").write_text(current, encoding="utf-8")
    print("Done. Final prompt length:", len(current))


if __name__ == "__main__":
    main()

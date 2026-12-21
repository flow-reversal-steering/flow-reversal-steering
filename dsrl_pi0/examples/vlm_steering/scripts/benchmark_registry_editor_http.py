#!/usr/bin/env python3
"""Web UI to build benchmark-registry YAML from manual steering logs.

Flow: paste a top-level directory that contains session folders (each with ``images/`` +
``steering_events.jsonl``), scan to list every **image ↔ parsed steering** pair (same mapping as
eval ``_gt``), check the pairs you want, enter a registry YAML path and benchmark id, then
**Add benchmark** (rejects duplicate ids). Existing benchmarks in the file are left unchanged.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import pathlib
import sys
from urllib.parse import parse_qs, unquote, urlparse
from collections import defaultdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

_here = pathlib.Path(__file__).resolve()
_DSR_PI0 = _here.parents[3]
_REPO_ROOT = _DSR_PI0.parent
for _p in (_REPO_ROOT, _DSR_PI0):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from examples.vlm_steering import manual_eval_registry as mer  # noqa: E402
from examples.vlm_steering.scripts import qwen_eval_http_ui as qe  # noqa: E402


def _is_session_dir(p: pathlib.Path) -> bool:
    return (p / "images").is_dir() and (p / "steering_events.jsonl").is_file()


def _resolve_openpi_root(s: str | None) -> pathlib.Path:
    return pathlib.Path(
        (s or os.environ.get("OPENPI_ROOT") or ".").strip() or "."
    ).expanduser().resolve()


def _resolve_registry_file(openpi_root: pathlib.Path, reg_s: str) -> pathlib.Path:
    p = pathlib.Path(reg_s.strip()).expanduser()
    if not p.is_absolute():
        p = (openpi_root / p).resolve()
    else:
        p = p.resolve()
    return p


def _send(h: BaseHTTPRequestHandler, d: dict[str, Any], status: int = 200) -> None:
    raw = json.dumps(d, ensure_ascii=False).encode("utf-8")
    h.send_response(status)
    h.send_header("Content-Type", "application/json; charset=utf-8")
    h.send_header("Content-Length", str(len(raw)))
    h.end_headers()
    h.wfile.write(raw)


def _body(h: BaseHTTPRequestHandler) -> dict[str, Any]:
    n = int(h.headers.get("Content-Length", "0"))
    if n <= 0:
        return {}
    try:
        return json.loads(h.rfile.read(n).decode("utf-8"))
    except Exception:
        return {}


def _task_id_from_session(sess: pathlib.Path) -> int | None:
    meta = sess / "run_meta.json"
    if not meta.is_file():
        return None
    try:
        m = json.loads(meta.read_text(encoding="utf-8"))
        v = m.get("task_id")
        return int(v) if v is not None else None
    except Exception:
        return None


def _action_preview(obj: Any, max_len: int = 160) -> str:
    try:
        s = json.dumps(obj, ensure_ascii=False, sort_keys=True)
    except Exception:
        s = str(obj)
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def iter_session_dirs_under(top: pathlib.Path, *, max_sessions: int = 5000) -> list[pathlib.Path]:
    top = top.resolve()
    if not top.is_dir():
        return []
    if _is_session_dir(top):
        return [top]
    found: set[pathlib.Path] = set()
    for p in top.rglob("*"):
        if len(found) >= max_sessions:
            break
        try:
            if not p.is_dir():
                continue
        except OSError:
            continue
        if _is_session_dir(p):
            found.add(p.resolve())
    return sorted(found, key=lambda x: str(x).lower())


def _api_scan_image_pairs(data: dict[str, Any]) -> dict[str, Any]:
    openpi_root = _resolve_openpi_root(str(data.get("openpi_root") or ""))
    raw = str(data.get("top_session_dir") or "").strip()
    if not raw:
        return {"error": "top_session_dir required"}
    top = pathlib.Path(raw.replace("\\", "/")).expanduser()
    if not top.is_absolute():
        top = (openpi_root / top).resolve()
    else:
        top = top.resolve()
    if not top.is_dir():
        return {"error": f"not a directory: {top}"}
    reg_root_s = str(top)
    sessions_out: list[dict[str, Any]] = []
    for sess in iter_session_dirs_under(top):
        rel = mer._relpath_under(top, sess)
        gt = qe._gt(sess / "steering_events.jsonl")
        pairs = [
            {"image": img_name, "action_preview": _action_preview(gt[img_name])}
            for img_name in sorted(gt.keys(), key=lambda x: x.lower())
        ]
        sessions_out.append(
            {
                "session_relpath": rel,
                "session_abs": str(sess),
                "task_id": _task_id_from_session(sess),
                "pairs": pairs,
            }
        )
    n_pairs = sum(len(s["pairs"]) for s in sessions_out)
    return {
        "registry_root": reg_root_s,
        "n_sessions": len(sessions_out),
        "n_pairs": n_pairs,
        "sessions": sessions_out,
    }


def _api_add_benchmark(data: dict[str, Any]) -> dict[str, Any]:
    openpi_root = _resolve_openpi_root(str(data.get("openpi_root") or ""))
    yaml_path = str(data.get("registry_yaml_path") or "").strip()
    if not yaml_path:
        return {"error": "registry_yaml_path required"}
    root_field = str(data.get("root") or "").strip()
    if not root_field:
        return {"error": "root required (paste from scan: registry root for session paths)"}
    bid = str(data.get("benchmark_id") or "").strip()
    if not bid:
        return {"error": "benchmark_id required"}
    label = str(data.get("benchmark_label") or bid).strip()
    raw_sel = data.get("selection")
    if not isinstance(raw_sel, list) or not raw_sel:
        return {"error": "selection required (list of {session_relpath, image})"}

    rp = _resolve_registry_file(openpi_root, yaml_path)
    if rp.is_file():
        try:
            reg = mer.load_registry(rp)
        except Exception as e:
            return {"error": f"cannot load registry: {e!s}"}
    else:
        reg = {"version": 1, "root": root_field, "benchmarks": []}

    benches = [b for b in list(reg.get("benchmarks") or []) if isinstance(b, dict)]
    if any(str(b.get("id", "")).strip() == bid for b in benches):
        return {"error": f"a benchmark with id {bid!r} already exists in this YAML", "duplicate_id": True}

    reg_root_new = mer.registry_root_dir({"root": root_field, "benchmarks": []}, openpi_root=openpi_root)
    if benches:
        reg_root_existing = mer.registry_root_dir(reg, openpi_root=openpi_root)
        if reg_root_existing.resolve() != reg_root_new.resolve():
            return {
                "error": (
                    "This YAML already defines benchmarks under a different `root` than your scan. "
                    f"File resolves to {reg_root_existing}; your scan uses {reg_root_new}. "
                    "Use the same log tree (or a new YAML path)."
                )
            }

    by_sess: dict[str, set[str]] = defaultdict(set)
    for item in raw_sel:
        if not isinstance(item, dict):
            continue
        sr = str(item.get("session_relpath") or "").strip()
        im = str(item.get("image") or "").strip()
        if sr and im:
            by_sess[sr].add(im)

    reg_root = mer.registry_root_dir({"root": root_field, "benchmarks": []}, openpi_root=openpi_root)
    reg_res = reg_root.resolve()
    sessions_yaml: list[str | dict[str, Any]] = []
    for session_rel, img_set in sorted(by_sess.items(), key=lambda kv: kv[0].lower()):
        sp = pathlib.Path(session_rel.replace("\\", "/"))
        sess = sp.resolve() if sp.is_absolute() else (reg_res / sp).resolve()
        try:
            sess.relative_to(reg_res)
        except ValueError:
            return {"error": f"path outside registry root: {session_rel!r}"}
        if not _is_session_dir(sess):
            return {"error": f"not a valid session directory: {sess}"}
        all_b = frozenset(mer.list_session_image_basenames(sess))
        sel_set = img_set & set(all_b)
        if not sel_set:
            continue
        sessions_yaml.append(
            mer.session_entry_to_yaml(
                registry_root=reg_root,
                session_dir=sess,
                include_images=sel_set,
                all_basenames=all_b,
            )
        )
    if not sessions_yaml:
        return {"error": "no valid image selections (check session paths and image names)"}

    new_b: dict[str, Any] = {"id": bid, "label": label, "sessions": sessions_yaml}
    was_empty = len(benches) == 0
    benches.append(new_b)
    reg["benchmarks"] = benches
    if was_empty:
        reg["root"] = root_field
    reg.setdefault("version", 1)
    mer.save_registry(rp, reg)
    return {"ok": True, "resolved_registry_path": str(rp), "n_sessions_written": len(sessions_yaml)}


INDEX = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Benchmark registry builder</title>
<style>
:root { --bg:#0f1419; --panel:#1a2332; --border:#2d3a4d; --text:#e6edf3; --muted:#8b9cb3; --accent:#58a6ff; --danger:#f85149; }
* { box-sizing: border-box; }
body { margin:0; font-family: ui-sans-serif, system-ui, sans-serif; background: var(--bg); color: var(--text); font-size: 14px; }
.top { padding: 14px 16px; border-bottom: 1px solid var(--border); }
.row { display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-end; margin-bottom: 10px; }
label.lbl { display: flex; flex-direction: column; gap: 4px; font-size: 11px; color: var(--muted); flex: 1; min-width: 200px; }
input[type="text"] { background: var(--bg); border: 1px solid var(--border); color: var(--text); padding: 8px 10px; border-radius: 6px; width: 100%; font-size: 13px; }
button { background: var(--panel); border: 1px solid var(--border); color: var(--text); padding: 8px 14px; border-radius: 6px; cursor: pointer; font-size: 13px; }
button.primary { background: #238636; border-color: #3fb950; }
button:disabled { opacity: 0.45; cursor: not-allowed; }
#msg { font-size: 13px; margin-top: 8px; color: var(--muted); }
#msg.err { color: var(--danger); }
.hint { font-size: 12px; color: var(--muted); line-height: 1.5; margin: 0 0 10px; max-width: 900px; }
.pairs-wrap { padding: 12px 16px 40px; max-height: calc(100vh - 320px); overflow: auto; }
.group { margin-bottom: 18px; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
.group-h { background: var(--panel); padding: 8px 12px; font-size: 12px; font-family: ui-monospace, monospace; word-break: break-all; }
.group-h span { color: var(--muted); margin-left: 8px; }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th, td { border-top: 1px solid var(--border); padding: 6px 10px; text-align: left; vertical-align: top; }
th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; }
td.cb { width: 36px; }
td.thumb { width: 200px; padding: 8px !important; }
td.thumb img { display: block; max-height: 140px; max-width: 180px; width: auto; height: auto; object-fit: contain; border-radius: 6px; border: 1px solid var(--border); background: #0a0e14; }
td.img { font-family: ui-monospace, monospace; white-space: nowrap; max-width: 220px; overflow: hidden; text-overflow: ellipsis; }
td.act { font-family: ui-monospace, monospace; color: #b0c4de; word-break: break-word; }
.addbar { position: sticky; bottom: 0; left: 0; right: 0; padding: 12px 16px; background: #151b24; border-top: 1px solid var(--border); display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-end; }
.addbar label.lbl { min-width: 140px; flex: 0 1 200px; }
</style>
</head>
<body>
<div class="top">
  <p class="hint"><strong>1–3.</strong> Set OPENPI root if paths are relative. Paste the folder that contains your runs (either the session folder itself or a tree of task/session dirs). <strong>List pairs</strong> loads every image that has a parsed steering target in <code>steering_events.jsonl</code> (same as eval). <strong>4–6.</strong> Enter the registry YAML <em>file</em> path to create/update, tick pairs, then set benchmark id and <strong>Add benchmark</strong> (fails if that id already exists).</p>
  <div class="row">
    <label class="lbl">OPENPI_ROOT (optional if you use absolute paths)
      <input type="text" id="openpiRoot" placeholder="e.g. C:\path\to\openpi"/>
    </label>
    <label class="lbl" style="flex:2;min-width:280px">Top-level session directory
      <input type="text" id="topDir" placeholder="Absolute or relative to OPENPI_ROOT — contains session dirs with images/ + steering_events.jsonl"/>
    </label>
    <button type="button" class="primary" id="btnScan">List pairs</button>
  </div>
  <div class="row">
    <label class="lbl" style="flex:2">Registry YAML file path
      <input type="text" id="yamlPath" placeholder="e.g. dsrl_pi0/examples/vlm_steering/conf/benchmark_registry/my.yaml"/>
    </label>
    <label class="lbl">YAML root (filled by scan; session paths are relative to this)
      <input type="text" id="yamlRoot" placeholder="Run scan first"/>
    </label>
    <button type="button" id="btnAll">Select all pairs</button>
    <button type="button" id="btnNone">Clear selection</button>
  </div>
  <p id="scanMeta" style="font-size:12px;color:var(--muted);margin:0"></p>
  <div id="msg"></div>
</div>
<div class="pairs-wrap" id="pairsMount"></div>
<div class="addbar">
  <label class="lbl">Benchmark id
    <input type="text" id="benchId" placeholder="unique id, e.g. manual_task58_subset"/>
  </label>
  <label class="lbl">Label (optional)
    <input type="text" id="benchLabel" placeholder="defaults to id"/>
  </label>
  <button type="button" class="primary" id="btnAdd">Add benchmark</button>
</div>
<script>
const $ = (id) => document.getElementById(id);
const msg = (t, err) => { const el = $("msg"); el.textContent = t || ""; el.className = err ? "err" : ""; };

let openpiRoot = "";
let scan = { registry_root: "", sessions: [] };
const selected = new Set();

function pairKey(sr, img) { return sr + "\t" + img; }

async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return r.json();
}

function escapeHtml(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

function renderPairs() {
  const mount = $("pairsMount");
  mount.innerHTML = "";
  if (!scan.sessions.length) {
    mount.innerHTML = "<p style=\"color:var(--muted)\">No data yet. Paste a directory and click <strong>List pairs</strong>.</p>";
    return;
  }
  scan.sessions.forEach((sess) => {
    const g = document.createElement("div");
    g.className = "group";
    const tid = sess.task_id != null ? "task_id=" + sess.task_id : "task_id=?";
    g.innerHTML = "<div class=\"group-h\">" + escapeHtml(sess.session_relpath) + " <span>(" + tid + ") · " + sess.pairs.length + " pair(s)</span></div>";
    const tbl = document.createElement("table");
    const thead = document.createElement("thead");
    thead.innerHTML = "<tr><th class=\"cb\"></th><th>Preview</th><th>File</th><th>Parsed steering (eval target)</th></tr>";
    tbl.appendChild(thead);
    const tb = document.createElement("tbody");
    const imgUrl = (absDir, fn) => "/api/session_image?session_dir=" + encodeURIComponent(absDir) + "&file=" + encodeURIComponent(fn);
    sess.pairs.forEach((p) => {
      const k = pairKey(sess.session_relpath, p.image);
      const tr = document.createElement("tr");
      const td0 = document.createElement("td"); td0.className = "cb";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = selected.has(k);
      cb.dataset.sr = sess.session_relpath;
      cb.dataset.img = p.image;
      cb.onchange = () => { if (cb.checked) selected.add(k); else selected.delete(k); };
      td0.appendChild(cb);
      const tdThumb = document.createElement("td"); tdThumb.className = "thumb";
      const im = document.createElement("img");
      im.src = imgUrl(sess.session_abs, p.image);
      im.alt = p.image;
      im.loading = "lazy";
      im.title = p.image;
      im.onerror = () => { im.replaceWith(Object.assign(document.createElement("span"), { textContent: "(load error)", style: "color:var(--muted);font-size:11px;" })); };
      tdThumb.appendChild(im);
      const td1 = document.createElement("td"); td1.className = "img"; td1.textContent = p.image;
      const td2 = document.createElement("td"); td2.className = "act"; td2.textContent = p.action_preview;
      tr.appendChild(td0); tr.appendChild(tdThumb); tr.appendChild(td1); tr.appendChild(td2);
      tb.appendChild(tr);
    });
    tbl.appendChild(tb);
    g.appendChild(tbl);
    mount.appendChild(g);
  });
}

function allPairKeys() {
  const keys = [];
  scan.sessions.forEach((sess) => {
    sess.pairs.forEach((p) => keys.push(pairKey(sess.session_relpath, p.image)));
  });
  return keys;
}

$("btnAll").onclick = () => {
  allPairKeys().forEach((k) => selected.add(k));
  renderPairs();
};
$("btnNone").onclick = () => {
  selected.clear();
  renderPairs();
};

$("btnScan").onclick = async () => {
  openpiRoot = $("openpiRoot").value.trim();
  msg("Scanning…");
  const out = await post("/api/scan_pairs", { openpi_root: openpiRoot, top_session_dir: $("topDir").value.trim() });
  if (out.error) { msg(out.error, true); return; }
  scan = { registry_root: out.registry_root || "", sessions: out.sessions || [] };
  $("yamlRoot").value = scan.registry_root;
  $("scanMeta").textContent = (out.n_sessions || 0) + " session(s), " + (out.n_pairs || 0) + " image–action pair(s). YAML `root` set to the directory you pasted.";
  selected.clear();
  msg("");
  renderPairs();
};

$("btnAdd").onclick = async () => {
  if (!selected.size) { msg("Select at least one pair.", true); return; }
  const yaml = $("yamlPath").value.trim();
  const root = $("yamlRoot").value.trim();
  const bid = $("benchId").value.trim();
  if (!yaml) { msg("Enter registry YAML file path.", true); return; }
  if (!root) { msg("Enter YAML root (use value from scan).", true); return; }
  if (!bid) { msg("Enter benchmark id.", true); return; }
  const selection = [];
  selected.forEach((k) => {
    const i = k.indexOf("\t");
    if (i > 0) selection.push({ session_relpath: k.slice(0, i), image: k.slice(i + 1) });
  });
  openpiRoot = $("openpiRoot").value.trim();
  msg("Saving…");
  const out = await post("/api/add_benchmark", {
    openpi_root: openpiRoot,
    registry_yaml_path: yaml,
    root,
    benchmark_id: bid,
    benchmark_label: $("benchLabel").value.trim() || bid,
    selection,
  });
  if (out.error) {
    msg(out.duplicate_id ? out.error + " Use a different benchmark id." : out.error, true);
    return;
  }
  msg("Added benchmark " + JSON.stringify(bid) + " → " + (out.resolved_registry_path || yaml) + " (" + (out.n_sessions_written || 0) + " session block(s)).");
};

renderPairs();
</script>
</body>
</html>
"""


class H(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            raw = INDEX.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        parsed = urlparse(self.path)
        if parsed.path == "/api/session_image":
            q = parse_qs(parsed.query)
            session_dir = unquote((q.get("session_dir") or [""])[0])
            file = unquote((q.get("file") or [""])[0])
            path = qe._safe_session_image(session_dir, file)
            if path is None:
                self.send_response(HTTPStatus.NOT_FOUND)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"not found")
                return
            data = path.read_bytes()
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_response(HTTPStatus.NOT_FOUND)
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        b = _body(self)
        try:
            if self.path == "/api/scan_pairs":
                o = _api_scan_image_pairs(b)
                st = 400 if o.get("error") else 200
                _send(self, o, status=st)
                return
            if self.path == "/api/add_benchmark":
                o = _api_add_benchmark(b)
                if o.get("duplicate_id"):
                    _send(self, o, status=409)
                else:
                    st = 400 if o.get("error") else 200
                    _send(self, o, status=st)
                return
            _send(self, {"error": "not found"}, status=404)
        except Exception as e:
            _send(self, {"error": str(e)}, status=500)

    def log_message(self, fmt: str, *args: object) -> None:
        return


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7862)
    ap.add_argument(
        "--openpi-root",
        default="",
        help="Default OPENPI_ROOT for the UI (still editable in the page).",
    )
    args = ap.parse_args()
    if args.openpi_root:
        os.environ["OPENPI_ROOT"] = str(pathlib.Path(args.openpi_root).expanduser().resolve())
    s = ThreadingHTTPServer((args.host, args.port), H)
    print(f"Benchmark registry editor: http://{args.host}:{args.port}")
    s.serve_forever()


if __name__ == "__main__":
    main()

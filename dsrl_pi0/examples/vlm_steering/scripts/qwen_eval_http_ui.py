#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import pathlib
import re
from collections import defaultdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from examples.vlm_steering.vlm_client.prompts import verb_coords as vc
from examples.vlm_steering.vlm_client.prompts.session_context import task_description_from_session_dir
from examples.vlm_steering.vlm_client.reply_parse import extract_reasoning_and_direction_dict

HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Qwen Eval</title>
<style>
  :root { color-scheme: light dark; --bg: #f6f7f9; --fg: #1a1d26; --bd: #c8cdd8; --muted: #5c6370; --ok: #0d7a3e; --bad: #b00020; --card: #fff; }
  @media (prefers-color-scheme: dark) {
    :root { --bg: #12141a; --fg: #e8eaef; --bd: #3a3f4d; --muted: #9aa3b2; --ok: #3dd68c; --bad: #ff8a80; --card: #1c1f28; }
  }
  * { box-sizing: border-box; }
  body { font-family: system-ui, Segoe UI, Roboto, Helvetica, Arial, sans-serif; margin: 0; padding: 1.25rem 1.5rem 2rem; background: var(--bg); color: var(--fg); line-height: 1.45; max-width: 120rem; }
  h1 { font-size: 1.35rem; font-weight: 650; margin: 0 0 1rem; letter-spacing: -0.02em; }
  .card { background: var(--card); border: 1px solid var(--bd); border-radius: 10px; padding: 1rem 1.1rem; margin-bottom: 1rem; box-shadow: 0 1px 2px rgba(0,0,0,.04); }
  label { font-size: .9rem; color: var(--muted); }
  input[type=text], input[type=number], textarea { font: inherit; padding: .35rem .5rem; border: 1px solid var(--bd); border-radius: 6px; background: var(--card); color: var(--fg); width: 100%; max-width: 100%; }
  textarea { min-height: 9rem; resize: vertical; }
  .row { display: flex; flex-wrap: wrap; gap: .5rem .75rem; align-items: center; margin: .35rem 0; }
  .row.tight input { width: auto; max-width: 8rem; }
  button { font: inherit; padding: .45rem .85rem; border-radius: 8px; border: 1px solid var(--bd); background: var(--card); color: var(--fg); cursor: pointer; }
  button:hover:not(:disabled) { filter: brightness(0.97); }
  button:disabled { opacity: .55; cursor: not-allowed; }
  .eval-actions { display: inline-flex; align-items: center; gap: .65rem; flex-wrap: wrap; }
  .eval-loading { display: inline-flex; align-items: center; gap: .45rem; font-size: .9rem; color: var(--muted); }
  .eval-loading[hidden] { display: none !important; }
  .spinner { width: 1.15rem; height: 1.15rem; border: 2px solid var(--bd); border-top-color: var(--fg); border-radius: 50%; animation: spin .65s linear infinite; flex-shrink: 0; }
  @keyframes spin { to { transform: rotate(360deg); } }
  #settings label { display: inline-flex; align-items: center; gap: .35rem; margin-right: .75rem; margin-bottom: .25rem; }
  #st { font-size: .95rem; font-weight: 600; }
  #st.ok { color: var(--ok); }
  #st.down { color: var(--bad); }
  #tick { font-size: .85rem; color: var(--muted); margin-left: .5rem; }
  #sum { margin: .75rem 0; padding: .65rem .75rem; background: var(--card); border: 1px dashed var(--bd); border-radius: 8px; white-space: pre-wrap; word-break: break-word; }
  table { width: 100%; border-collapse: collapse; font-size: .88rem; background: var(--card); border: 1px solid var(--bd); border-radius: 8px; overflow: hidden; }
  th, td { border-bottom: 1px solid var(--bd); padding: .5rem .6rem; vertical-align: top; text-align: left; }
  th { background: rgba(0,0,0,.04); font-weight: 600; }
  @media (prefers-color-scheme: dark) { th { background: rgba(255,255,255,.06); } }
  tbody tr:nth-child(even):not(.match-ok):not(.match-no):not(.match-na) { background: rgba(0,0,0,.02); }
  @media (prefers-color-scheme: dark) { tbody tr:nth-child(even):not(.match-ok):not(.match-no):not(.match-na) { background: rgba(255,255,255,.03); } }
  tbody tr.match-ok { background: rgba(13, 122, 62, 0.14) !important; }
  tbody tr.match-ok td { border-color: rgba(13, 122, 62, 0.35); }
  @media (prefers-color-scheme: dark) {
    tbody tr.match-ok { background: rgba(61, 214, 140, 0.12) !important; }
    tbody tr.match-ok td { border-color: rgba(61, 214, 140, 0.28); }
  }
  tbody tr.match-no { background: rgba(176, 0, 32, 0.05) !important; }
  tbody tr.match-no td { border-color: var(--bd); }
  @media (prefers-color-scheme: dark) {
    tbody tr.match-no { background: rgba(255, 138, 128, 0.07) !important; }
  }
  tbody tr.match-na { background: rgba(0, 0, 0, 0.04) !important; }
  @media (prefers-color-scheme: dark) { tbody tr.match-na { background: rgba(255, 255, 255, 0.05) !important; } }
  td pre { margin: 0; white-space: pre-wrap; word-break: break-word; max-width: 28rem; max-height: 14rem; overflow: auto; font-size: .82rem; }
  td pre.prompt-full { max-width: 22rem; max-height: 12rem; font-size: .78rem; }
  .group-section { margin: 1.25rem 0 2rem; padding: 0 0 1rem; border-bottom: 2px solid var(--bd); }
  .group-section:last-child { border-bottom: none; }
  .group-head { font-size: 1.05rem; font-weight: 650; margin: 0 0 .5rem; }
  .group-stats { font-size: .9rem; color: var(--muted); margin-bottom: .65rem; }
  #results { margin-top: .5rem; }
  .thumb-cell { width: 200px; }
  img.thumb { display: block; width: 100%; max-width: 220px; height: auto; border-radius: 6px; border: 1px solid var(--bd); background: rgba(0,0,0,.06); }
  .fname { font-size: .75rem; color: var(--muted); margin-top: .35rem; word-break: break-all; }
  .hint { font-size: .82rem; color: var(--muted); margin: .35rem 0 0; max-width: 52rem; line-height: 1.35; }
</style></head><body>
<h1>Qwen steering eval</h1>
<div class="card">
  <div class="row"><label for="session">Session dir</label></div>
  <input id="session" type="text" value="manual58_logs/multi_view_session"/>
  <div class="row"><button type="button" onclick="loadS()">Load display settings</button></div>
  <div id="settings"></div>
  <div class="row"><label for="filename-subset">Subset (optional)</label></div>
  <input id="filename-subset" type="text" placeholder="step0012, step0045"/>
  <p class="hint">Comma-separated substrings: if set, only images whose <strong>filename</strong> contains at least one token are run (e.g. <code>step0012</code> matches <code>00042_step0012_accept_....png</code>).</p>
</div>
<div class="card">
  <div class="row"><label for="prompt">Prompt</label></div>
  <textarea id="prompt" spellcheck="false"></textarea>
  <p class="hint">Optional placeholders anywhere in the prompt: <code>{plumb line|…text if that layer is on…}</code> — pipe separates layer name (matches <code>manual_preview_settings</code> for this image's <strong>s#</strong>, case-insensitive) from the inserted text; if the layer is off for that view, the whole <code>{…}</code> is removed. Use <code>|</code> only as the separator (no <code>}</code> inside the text). <code>__TASK__</code> is replaced per session with the LIBERO task line from <code>run_meta.json</code> / benchmark lookup (see <code>verb_coords</code>).</p>
</div>
<div class="card">
  <div class="row"><span id="st" class="down">qwen …</span><span id="tick"></span></div>
  <div class="row tight">
    <label>host <input id="host" type="text" value="localhost"/></label>
    <label>port <input id="port" type="number" value="8000"/></label>
    <label>model <input id="model" type="text" value="Qwen/Qwen3-VL-8B-Instruct" style="max-width:22rem"/></label>
  </div>
  <div class="row tight">
    <label>timeout <input id="timeout" type="number" value="30"/></label>
    <label>max_tokens <input id="max" type="number" value="1024"/></label>
    <label>temp <input id="temp" type="number" step="0.1" value="0.0"/></label>
    <label>top_p <input id="top" type="number" step="0.05" value="0.95"/></label>
  </div>
  <div class="row eval-actions">
    <button type="button" id="btn-run" onclick="run()">Run eval</button>
    <span id="eval-loading" class="eval-loading" hidden aria-live="polite"><span class="spinner" aria-hidden="true"></span><span>Running eval…</span></span>
  </div>
  <div class="row"><label><input type="checkbox" id="verb-mode"/> <strong>verb_mode</strong> — count a match when only the JSON <code>verb</code> matches ground truth (ignore coords / other keys). Rows without a <code>verb</code> in GT or prediction count as non-matches.</label></div>
</div>
<pre id="sum"></pre>
<div id="results"></div>
<script>
async function j(url,m='GET',b=null){
  const r=await fetch(url,{method:m,headers:{'Content-Type':'application/json'},body:b?JSON.stringify(b):null});
  return await r.json();
}
function sels(){return Array.from(document.querySelectorAll("input[name='s']:checked")).map(x=>x.value);}
function sessionQ(){return encodeURIComponent(document.getElementById('session').value);}
function thumbSrc(fn){
  return '/image?session_dir='+sessionQ()+'&file='+encodeURIComponent(fn)+'&_='+Date.now();
}
function refreshThumbs(){
  document.querySelectorAll('img.thumb').forEach(img=>{
    const fn=img.dataset.file;
    if(fn) img.src=thumbSrc(fn);
  });
}
async function loadS(){
  const o=await j('/display_settings','POST',{session_dir:document.getElementById('session').value});
  const d=document.getElementById('settings');
  d.innerHTML='';
  (o.labels||[]).forEach((x,i)=>{
    const wrap=document.createElement('div');
    const lab=document.createElement('label');
    const cb=document.createElement('input');
    cb.type='checkbox'; cb.name='s'; cb.value=String(x);
    if(i===0) cb.checked=true;
    lab.appendChild(cb);
    lab.appendChild(document.createTextNode(' '+String(x)));
    wrap.appendChild(lab);
    d.appendChild(wrap);
  });
}
let evalBusy=false;
async function run(){
  if(evalBusy) return;
  const btn=document.getElementById('btn-run');
  const ld=document.getElementById('eval-loading');
  evalBusy=true;
  btn.disabled=true;
  btn.setAttribute('aria-busy','true');
  ld.hidden=false;
  try{
    const o=await j('/run_eval','POST',{
      session_dir:document.getElementById('session').value,
      prompt_text:document.getElementById('prompt').value,
      selected_display_settings:sels(),
      host:document.getElementById('host').value,
      port:parseInt(document.getElementById('port').value,10),
      model:document.getElementById('model').value,
      timeout:parseFloat(document.getElementById('timeout').value),
      max_tokens:parseInt(document.getElementById('max').value,10),
      temperature:parseFloat(document.getElementById('temp').value),
      top_p:parseFloat(document.getElementById('top').value),
      verb_mode:document.getElementById('verb-mode').checked,
      filename_subset:document.getElementById('filename-subset').value
    });
    const err=o&&o.error;
    document.getElementById('sum').textContent=err?('Error: '+String(err)):(o.summary||'');
    const host=document.getElementById('results');
    host.innerHTML='';
    if(err) return;
    function rowTr(r){
      const tr=document.createElement('tr');
      const hasGt=!!(r.ground_truth_json&&String(r.ground_truth_json).trim());
      tr.className=r.match===true?'match-ok':(hasGt?'match-no':'match-na');
      const img=document.createElement('img');
      img.className='thumb';
      img.alt=r.image||'';
      img.dataset.file=r.image||'';
      img.src=thumbSrc(r.image||'');
      const td0=document.createElement('td');
      td0.className='thumb-cell';
      td0.appendChild(img);
      const cap=document.createElement('div');
      cap.className='fname';
      cap.textContent=r.image||'';
      td0.appendChild(cap);
      tr.appendChild(td0);
      const tdM=document.createElement('td');
      tdM.textContent=r.match===true?'yes':(hasGt?'no':'no GT');
      tdM.style.fontWeight='600';
      tdM.style.color=r.match===true?'var(--ok)':(hasGt?'var(--bad)':'var(--muted)');
      tr.appendChild(tdM);
      const tdP=document.createElement('td');
      const preP=document.createElement('pre');
      preP.className='prompt-full';
      preP.textContent=r.full_prompt_sent||'';
      tdP.appendChild(preP);
      tr.appendChild(tdP);
      ['ground_truth_json','predicted_json','raw_reply'].forEach(k=>{
        const td=document.createElement('td');
        const pre=document.createElement('pre');
        pre.textContent=r[k]??'';
        td.appendChild(pre);
        tr.appendChild(td);
      });
      return tr;
    }
    let groups=o.groups;
    if(!groups||!groups.length){
      const rs=o.rows||[];
      const m=rs.filter(x=>x.match===true).length;
      const pct=rs.length?((100*m/rs.length).toFixed(1)):'0.0';
      groups=[{label:'Results',display_setting:'',n:rs.length,matches:m,match_pct:parseFloat(pct),rows:rs}];
    }
    groups.forEach(g=>{
      const pct=g.n?((100*g.matches/g.n).toFixed(1)):'0.0';
      const sec=document.createElement('section');
      sec.className='group-section';
      const h=document.createElement('h2');
      h.className='group-head';
      h.textContent=g.label||g.display_setting||'Results';
      sec.appendChild(h);
      const st=document.createElement('div');
      st.className='group-stats';
      st.textContent='Match rate: '+g.matches+' / '+g.n+' ('+pct+'%)';
      sec.appendChild(st);
      const tbl=document.createElement('table');
      tbl.innerHTML='<thead><tr><th>Image</th><th>Match</th><th>Full prompt</th><th>Ground truth</th><th>Predicted</th><th>Raw reply</th></tr></thead>';
      const tb=document.createElement('tbody');
      (g.rows||[]).forEach(r=>tb.appendChild(rowTr(r)));
      tbl.appendChild(tb);
      sec.appendChild(tbl);
      host.appendChild(sec);
    });
  }catch(e){
    document.getElementById('sum').textContent='Request failed: '+(e&&e.message?e.message:String(e));
    document.getElementById('results').innerHTML='';
  }finally{
    evalBusy=false;
    btn.disabled=false;
    btn.removeAttribute('aria-busy');
    ld.hidden=true;
  }
}
async function poll(){
  const host=document.getElementById('host').value;
  const port=parseInt(document.getElementById('port').value,10);
  try{
    const o=await j('/status?host='+encodeURIComponent(host)+'&port='+encodeURIComponent(String(port)));
    const el=document.getElementById('st');
    if(o.qwen_up){ el.textContent='Qwen reachable'; el.className='ok'; }
    else { el.textContent='Qwen down (start via shell launcher)'; el.className='down'; }
  }catch(e){
    const el=document.getElementById('st');
    el.textContent='Status check failed';
    el.className='down';
  }
  document.getElementById('tick').textContent='updated '+new Date().toLocaleTimeString();
  refreshThumbs();
}
setInterval(poll,1000);
poll();
</script></body></html>"""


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


def _session(session_dir: str) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    root = pathlib.Path(session_dir).expanduser().resolve()
    return root, root / "images", root / "steering_events.jsonl"


def _disp_labels(session_dir: str) -> list[str]:
    root, _, _ = _session(session_dir)
    meta = root / "run_meta.json"
    if meta.exists():
        try:
            m = json.loads(meta.read_text(encoding="utf-8"))
            raw = m.get("manual_preview_settings", [[]])
            if isinstance(raw, list):
                return [f"s{i}: {x}" for i, x in enumerate(raw)]
        except Exception:
            pass
    return ["s0: []"]


def _parse_s(label: str) -> int:
    t = label.split(":", 1)[0].strip().lower()
    return int(t[1:]) if t.startswith("s") else 0


def parse_filename_subset(raw: Any) -> list[str]:
    """Comma-separated substrings; empty means no filter (evaluate all matching display settings)."""
    if raw is None:
        return []
    s = str(raw).strip()
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def _norm_layer_token(name: str) -> str:
    s = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s


def _manual_preview_settings_matrix(root: pathlib.Path) -> list[list[str]]:
    meta = root / "run_meta.json"
    if not meta.exists():
        return [[]]
    try:
        m = json.loads(meta.read_text(encoding="utf-8"))
        raw = m.get("manual_preview_settings", [[]])
        if not isinstance(raw, list):
            return [[]]
        out: list[list[str]] = []
        for item in raw:
            if isinstance(item, list):
                out.append([str(x) for x in item])
            else:
                out.append([])
        return out if out else [[]]
    except Exception:
        return [[]]


def _layers_for_sidx(settings: list[list[str]], sidx: int) -> set[str]:
    if sidx < 0 or sidx >= len(settings):
        return set()
    return {_norm_layer_token(x) for x in settings[sidx]}


# ``{layer name|text if layer is enabled for this s# view}`` — layer must not contain ``|`` or ``}``.
_VIEW_PIPE_PLACEHOLDER = re.compile(r"\{([^{}|]+)\|([^}]*)\}")


def _expand_view_prompt_placeholders(template: str, enabled_layers: set[str]) -> str:
    def repl(m: re.Match[str]) -> str:
        layer = _norm_layer_token(m.group(1).strip())
        body = m.group(2) or ""
        return body if layer in enabled_layers else ""

    return _VIEW_PIPE_PLACEHOLDER.sub(repl, template)


def _label_for_setting(labels: list[str], sidx: int) -> str:
    for lab in labels:
        if _parse_s(lab) == sidx:
            return lab
    return f"s{sidx}"


def _build_groups(rows: list[dict[str, Any]], session_dir: str) -> list[dict[str, Any]]:
    labels = _disp_labels(session_dir)
    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_ds[str(r.get("display_setting", "s0"))].append(r)

    def _sort_key(ds: str) -> int:
        if ds.startswith("s") and ds[1:].isdigit():
            return int(ds[1:])
        return 10_000

    out: list[dict[str, Any]] = []
    for ds in sorted(by_ds.keys(), key=_sort_key):
        rs = by_ds[ds]
        sidx = int(ds[1:]) if ds.startswith("s") and ds[1:].isdigit() else 0
        n = len(rs)
        matches = sum(1 for x in rs if x.get("match") is True)
        pct = round(100.0 * matches / n, 1) if n else 0.0
        out.append(
            {
                "display_setting": ds,
                "label": _label_for_setting(labels, sidx),
                "n": n,
                "matches": matches,
                "match_pct": pct,
                "rows": rs,
            }
        )
    return out


def _gt(jsonl: pathlib.Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not jsonl.exists():
        return out
    for ln in jsonl.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(ln)
        except Exception:
            continue
        _r, gd = extract_reasoning_and_direction_dict(str(row.get("raw_steering", "")))
        if gd is None:
            continue
        for rp in row.get("image_relpaths", []) if isinstance(row.get("image_relpaths"), list) else []:
            out[pathlib.Path(str(rp)).name] = gd
        rp0 = row.get("image_relpath")
        if rp0:
            out[pathlib.Path(str(rp0)).name] = gd
    return out


def _safe_session_image(session_dir: str, filename: str) -> pathlib.Path | None:
    """Resolve ``images/<basename>`` under the session root; reject traversal."""
    try:
        _, img_dir, _ = _session(session_dir)
    except Exception:
        return None
    if not img_dir.is_dir():
        return None
    base = img_dir.resolve()
    name = pathlib.Path(str(filename)).name
    cand = (base / name).resolve()
    if not cand.is_file():
        return None
    try:
        cand.relative_to(base)
    except ValueError:
        return None
    return cand


def _ping(host: str, port: int) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(f"http://{host}:{int(port)}/v1/models", timeout=2.0):  # noqa: S310
            return True
    except Exception:
        return False


def _query(img: np.ndarray, prompt: str, host: str, port: int, model: str, timeout: float, max_tokens: int, temperature: float, top_p: float) -> str:
    from openai import OpenAI

    buf = io.BytesIO()
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    c = OpenAI(api_key="EMPTY", base_url=f"http://{host}:{int(port)}/v1")
    r = c.chat.completions.create(
        model=(model or "").strip() or "Qwen/Qwen3-VL-8B-Instruct",
        messages=[{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}],
        max_tokens=int(max_tokens),
        temperature=float(temperature),
        top_p=float(top_p),
        timeout=float(timeout),
    )
    return (r.choices[0].message.content or "").strip()


def _norm(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _norm(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, list):
        return [_norm(v) for v in x]
    return x


def _normalized_verb(d: Any) -> str | None:
    if not isinstance(d, dict) or "verb" not in d:
        return None
    v = d.get("verb")
    if v is None:
        return None
    s = str(v).strip().lower()
    return s if s else None


def _direction_match(g: Any, pred: Any, *, verb_mode: bool) -> bool:
    if g is None or pred is None:
        return False
    if not isinstance(g, dict) or not isinstance(pred, dict):
        return False
    if verb_mode:
        gv = _normalized_verb(g)
        pv = _normalized_verb(pred)
        if gv is None or pv is None:
            return False
        return gv == pv
    return _norm(g) == _norm(pred)


def _run(p: dict[str, Any]) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    root, img_dir, js = _session(str(p.get("session_dir", "")))
    if not img_dir.is_dir():
        return f"Missing images dir: {img_dir}", [], []
    if not js.exists():
        return f"Missing steering_events.jsonl: {js}", [], []
    prompt_raw = str(p.get("prompt_text", "")).strip()
    if not prompt_raw:
        return "Prompt required.", [], []
    sel = [_parse_s(s) for s in list(p.get("selected_display_settings", []) or [])]
    if not sel:
        return "Select at least one setting.", [], []
    host = str(p.get("host", "localhost"))
    port = int(p.get("port", 8000))
    if not _ping(host, port):
        return f"Qwen not reachable at {host}:{port}", [], []
    model = str(p.get("model", "Qwen/Qwen3-VL-8B-Instruct"))
    timeout = float(p.get("timeout", 30.0))
    max_tokens = int(p.get("max_tokens", 1024))
    temperature = float(p.get("temperature", 0.0))
    top_p = float(p.get("top_p", 0.95))
    verb_mode = bool(p.get("verb_mode", False))
    subset_needles = parse_filename_subset(p.get("filename_subset"))
    gt = _gt(js)
    preview_matrix = _manual_preview_settings_matrix(root)
    task_desc = task_description_from_session_dir(root)
    rows: list[dict[str, Any]] = []
    n = ok = 0
    for fp in sorted([x for x in img_dir.iterdir() if x.is_file() and x.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}]):
        sidx = 0
        if "_s" in fp.stem:
            try:
                sidx = int(fp.stem.rsplit("_s", 1)[1])
            except Exception:
                sidx = 0
        if sidx not in sel:
            continue
        if subset_needles and not any(tok in fp.name for tok in subset_needles):
            continue
        n += 1
        enabled = _layers_for_sidx(preview_matrix, sidx)
        prompt_with_task = vc.expand_task_placeholder(prompt_raw, task_desc)
        full_prompt = _expand_view_prompt_placeholders(prompt_with_task, enabled)
        img = np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8)
        raw = _query(img, full_prompt, host, port, model, timeout, max_tokens, temperature, top_p)
        _r, pred = extract_reasoning_and_direction_dict(raw)
        g = gt.get(fp.name)
        matched = _direction_match(g, pred, verb_mode=verb_mode)
        if matched:
            ok += 1
        rows.append(
            {
                "image": fp.name,
                "display_setting": f"s{sidx}",
                "match": matched,
                "full_prompt_sent": full_prompt,
                "ground_truth_json": json.dumps(g, ensure_ascii=False, sort_keys=True) if g is not None else "",
                "predicted_json": json.dumps(pred, ensure_ascii=False, sort_keys=True) if pred is not None else "",
                "raw_reply": raw,
            }
        )
    mism = n - ok
    groups = _build_groups(rows, str(p.get("session_dir", "")))
    vm = "verb field only" if verb_mode else "full JSON"
    sub_note = f" | subset={len(subset_needles)} tokens" if subset_needles else ""
    parts = [f"Session {root} | Match mode: {vm}{sub_note} | Evaluated {n} | Matches {ok} | Mismatches {mism}"]
    for g in groups:
        parts.append(f"{g['label']}: {g['matches']}/{g['n']} ({g['match_pct']}%)")
    return " | ".join(parts), rows, groups


class H(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/":
            raw = HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        parsed = urlparse(self.path)
        if parsed.path == "/status":
            q = parse_qs(parsed.query)
            host = (q.get("host") or ["localhost"])[0].strip() or "localhost"
            try:
                port = int((q.get("port") or ["8000"])[0])
            except ValueError:
                port = 8000
            up = _ping(host, port)
            if not up and host in {"localhost", "127.0.0.1"}:
                up = _ping("127.0.0.1" if host == "localhost" else "localhost", port)
            _send(self, {"qwen_up": up})
            return
        if parsed.path == "/image":
            q = parse_qs(parsed.query)
            session_dir = (q.get("session_dir") or [""])[0]
            file = (q.get("file") or [""])[0]
            path = _safe_session_image(session_dir, file)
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
        _send(self, {"error": "not found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        b = _body(self)
        try:
            if self.path == "/display_settings":
                _send(self, {"labels": _disp_labels(str(b.get("session_dir", "")))})
                return
            if self.path == "/run_eval":
                s, rows, groups = _run(b)
                _send(self, {"summary": s, "rows": rows, "groups": groups})
                return
            _send(self, {"error": "not found"}, status=404)
        except Exception as e:
            _send(self, {"error": str(e)}, status=500)

    def log_message(self, fmt: str, *args: object) -> None:
        return


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    s = ThreadingHTTPServer((a.host, a.port), H)
    print(f"UI: http://{a.host}:{a.port}")
    s.serve_forever()


if __name__ == "__main__":
    main()


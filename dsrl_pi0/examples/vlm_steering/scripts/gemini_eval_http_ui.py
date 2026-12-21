#!/usr/bin/env python3
"""HTTP prompt-tester UI for Gemini (AI Studio ``GEMINI_API_KEY`` or Vertex), mirroring ``qwen_eval_http_ui``.

Session layout matches manual steering logs: ``images/`` + ``steering_events.jsonl`` + ``run_meta.json``.

**Registry multi-benchmark:** YAML registries (see ``examples/vlm_steering/manual_eval_registry.py`` and
``conf/benchmark_registry/*.yaml``) list named benchmarks and session paths. The UI loads benchmarks,
runs Gemini eval across selected sessions, and reports exact and verb-only match rates by task /
by benchmark / by display plus mismatches (exact) grouped by task with benchmark labels.

**Concurrency:** Within each session, Gemini HTTP calls run in parallel up to ``max_parallel`` (UI field
``parallel``, or env ``GEMINI_EVAL_MAX_PARALLEL``; default 8, max 64). Registry eval still walks
sessions sequentially; only images *within* a session are parallelized.

**Retries:** After the parallel batch, rows with retryable errors (429, 5xx overload, timeouts, etc.)
are re-run **sequentially** for up to ``retry_rounds`` passes (UI ``retry rounds``, env
``GEMINI_EVAL_RETRY_ROUNDS``; default 3, 0 = off). Sleep between sequential retries: env
``GEMINI_EVAL_RETRY_SLEEP_S`` (default 0.35s), optional JSON ``retry_sleep_s``.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import time
import mimetypes
import os
import pathlib
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from examples.vlm_steering import manual_eval_registry as mer
from examples.vlm_steering.scripts import qwen_eval_http_ui as qe
from examples.vlm_steering.vlm_client.gemini_http import (
    build_gemini_generate_content_body,
    extract_text_from_generate_content_payload,
    post_json,
    use_vertex,
    _vertex_access_token_and_project,
    _vertex_location,
)
from examples.vlm_steering.vlm_client.prompts import verb_coords as vc
from examples.vlm_steering.vlm_client.prompts.session_context import task_description_from_session_dir
from examples.vlm_steering.vlm_client.reply_parse import extract_reasoning_and_direction_dict

_GEMINI_EVAL_PARALLEL_CAP = 64
_GEMINI_EVAL_RETRY_ROUNDS_CAP = 25


def _max_parallel_requests(payload: dict[str, Any] | None) -> int:
    """Concurrency for Gemini HTTP calls per session (1 = sequential)."""
    env_raw = (os.environ.get("GEMINI_EVAL_MAX_PARALLEL") or "").strip()
    default = 8
    if env_raw.isdigit():
        default = int(env_raw)
    if not payload:
        return max(1, min(_GEMINI_EVAL_PARALLEL_CAP, default))
    raw = payload.get("max_parallel", payload.get("max_parallel_requests"))
    if raw is None or raw == "":
        n = default
    else:
        try:
            n = int(raw)
        except (TypeError, ValueError):
            n = default
    return max(1, min(_GEMINI_EVAL_PARALLEL_CAP, n))


def _retry_rounds_config(payload: dict[str, Any] | None) -> tuple[int, float]:
    """Max sequential retry passes after the parallel batch (0 = off), and sleep between retries."""
    env_r = (os.environ.get("GEMINI_EVAL_RETRY_ROUNDS") or "").strip()
    default_r = 3
    if env_r.isdigit():
        default_r = int(env_r)
    env_s = (os.environ.get("GEMINI_EVAL_RETRY_SLEEP_S") or "").strip()
    default_s = 0.35
    try:
        if env_s:
            default_s = float(env_s)
    except ValueError:
        pass
    if not payload:
        r = default_r
        s = default_s
    else:
        raw_r = payload.get("retry_rounds", payload.get("gemini_retry_rounds"))
        if raw_r is None or raw_r == "":
            r = default_r
        else:
            try:
                r = int(raw_r)
            except (TypeError, ValueError):
                r = default_r
        raw_s = payload.get("retry_sleep_s")
        if raw_s is None or raw_s == "":
            s = default_s
        else:
            try:
                s = float(raw_s)
            except (TypeError, ValueError):
                s = default_s
    r = max(0, min(_GEMINI_EVAL_RETRY_ROUNDS_CAP, r))
    s = max(0.0, min(120.0, float(s)))
    return r, s


def _retryable_gemini_row_error(raw_reply: str) -> bool:
    """True if a failed eval row likely benefits from retry (rate limits, transient HTTP, timeouts)."""
    if not isinstance(raw_reply, str) or not raw_reply.startswith("<error:"):
        return False
    t = raw_reply
    if (
        "Gemini HTTP 400:" in t
        or "Gemini HTTP 401:" in t
        or "Gemini HTTP 403:" in t
        or "Gemini HTTP 404:" in t
    ):
        return False
    if "Gemini HTTP 429:" in t:
        return True
    if (
        "Gemini HTTP 502:" in t
        or "Gemini HTTP 503:" in t
        or "Gemini HTTP 504:" in t
        or "Gemini HTTP 500:" in t
    ):
        return True
    if "RESOURCE_EXHAUSTED" in t.upper():
        return True
    low = t.lower()
    if "timeout" in low or "timed out" in low:
        return True
    if (
        "connection reset" in low
        or "econnreset" in low
        or "broken pipe" in low
        or "remote end closed" in low
        or "temporarily unavailable" in low
        or "errno 11" in low
    ):
        return True
    return False


def _gemini_configured() -> bool:
    if use_vertex():
        try:
            _vertex_access_token_and_project()
            return True
        except Exception:
            return False
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def _query_gemini(
    img: np.ndarray,
    prompt: str,
    *,
    model: str,
    timeout: float,
    max_output_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    thinking_budget: int,
) -> str:
    arr = np.clip(np.asarray(img, dtype=np.uint8), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    model_name = (model or "").strip() or "gemini-2.5-flash"
    vx = use_vertex()
    body = build_gemini_generate_content_body(
        prompt,
        b64,
        thinking_budget=int(thinking_budget),
        max_output_tokens=int(max_output_tokens),
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k),
        vertex=vx,
    )

    if vx:
        token, project = _vertex_access_token_and_project()
        location = _vertex_location()
        m_enc = urllib.parse.quote(model_name, safe="")
        url = (
            f"https://{location}-aiplatform.googleapis.com/v1/projects/{project}"
            f"/locations/{location}/publishers/google/models/{m_enc}:generateContent"
        )
        payload = post_json(
            url,
            body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
            timeout=float(timeout),
        )
        return extract_text_from_generate_content_payload(payload)

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set GEMINI_API_KEY or GOOGLE_API_KEY (AI Studio), or use Vertex with "
            "GOOGLE_CLOUD_PROJECT + ADC / GEMINI_USE_VERTEX=1."
        )

    m_enc = urllib.parse.quote(model_name, safe="")
    k_enc = urllib.parse.quote(api_key, safe="")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{m_enc}:generateContent?key={k_enc}"
    payload = post_json(
        url,
        body,
        headers={"Content-Type": "application/json"},
        timeout=float(timeout),
    )
    return extract_text_from_generate_content_payload(payload)


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Gemini Eval</title>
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
<h1>Gemini steering eval</h1>
<p class="hint">Auth: set <code>GEMINI_API_KEY</code> (or <code>GOOGLE_API_KEY</code>) for Google AI Studio, or use Vertex with project + ADC (see <code>vlm_client/gemini_http.py</code>). Set <code>OPENPI_ROOT</code> for registry path resolution.</p>
<div class="card">
  <h2 style="margin:0 0 .5rem;font-size:1.1rem">1–4 · Registry multi-benchmark</h2>
  <p class="hint">YAML lists benchmarks → session dirs. <strong>1)</strong> Load and tick benchmarks (all checked sessions are evaluated). <strong>2)</strong> Run registry eval — display indices <code>s0, s1, …</code> are taken from those sessions by default (see checkbox below). <strong>3–4)</strong> aggregates and mismatches follow.</p>
  <div class="row"><label><input type="checkbox" id="reg-infer-display" checked/> Infer <code>s#</code> from all registry session images (recommended; ignores Session dir checkboxes)</label></div>
  <div class="row"><label for="registry-path">Registry YAML</label></div>
  <input id="registry-path" type="text" value="dsrl_pi0/examples/vlm_steering/conf/benchmark_registry/default.example.yaml"/>
  <div class="row"><button type="button" onclick="loadRegistryBenchmarks()">1) Load benchmarks</button></div>
  <div id="registry-bench-list" class="hint" style="margin-top:.5rem"></div>
  <div class="row" style="margin-top:.75rem"><button type="button" id="btn-reg-run" onclick="runRegistryEval()">2) Run registry eval</button>
    <span id="reg-eval-loading" class="eval-loading" hidden aria-live="polite"><span class="spinner" aria-hidden="true"></span><span>Running registry eval…</span></span>
  </div>
  <pre id="reg-aggregate" style="margin-top:.75rem;display:none"></pre>
  <div id="reg-mismatches" style="margin-top:.75rem"></div>
</div>
<div class="card">
  <h2 style="margin:0 0 .5rem;font-size:1.05rem">Single-session eval · display settings</h2>
  <div class="row"><label for="session">Session dir</label></div>
  <input id="session" type="text" value="manual58_logs/multi_view_session"/>
  <div class="row"><button type="button" onclick="loadS()">Load display settings</button></div>
  <div id="settings"></div>
  <p class="hint">Used for <strong>Run eval</strong> (single session). Registry eval infers <code>s#</code> from all benchmark sessions when &quot;Infer s#&quot; is checked above.</p>
  <div class="row"><label for="filename-subset">Subset (optional)</label></div>
  <input id="filename-subset" type="text" placeholder="step0012, step0045"/>
  <p class="hint">Comma-separated substrings; if set, only images whose filename contains at least one token are evaluated.</p>
</div>
<div class="card">
  <div class="row"><label for="prompt">Prompt</label></div>
  <textarea id="prompt" spellcheck="false"></textarea>
  <p class="hint">Same <code>{layer|text}</code> placeholders as the Qwen UI (matched to <code>manual_preview_settings</code> per image <code>s#</code>). Use <code>__TASK__</code> in the template to insert the session task line (LIBERO language goal from <code>run_meta.json</code> <code>task_language</code> / <code>task_description</code>, or resolved from <code>benchmark</code> + <code>task_id</code>) — same as <code>verb_coords.build_prompt</code>.</p>
</div>
<div class="card">
  <div class="row"><span id="st" class="down">gemini …</span><span id="tick"></span></div>
  <div class="row tight">
    <label>model <input id="model" type="text" value="gemini-2.5-flash" style="max-width:22rem"/></label>
    <label>timeout_s <input id="timeout" type="number" value="120"/></label>
  </div>
  <div class="row tight">
    <label>max_output_tokens <input id="max-out" type="number" value="2048"/></label>
    <label>thinking_budget <input id="think" type="number" value="1024" title="0 = omit thinking block (older models)"/></label>
    <label>temp <input id="temp" type="number" step="0.1" value="0.6"/></label>
    <label>top_p <input id="top" type="number" step="0.05" value="0.95"/></label>
    <label>top_k <input id="topk" type="number" value="40"/></label>
  </div>
  <div class="row tight">
    <label>parallel <input id="max-parallel" type="number" value="8" min="1" max="64" title="Concurrent Gemini HTTP requests per session (images)"/></label>
    <label>retry rounds <input id="retry-rounds" type="number" value="3" min="0" max="25" title="After parallel batch, sequential passes for 429/transient failures (0 = off)"/></label>
  </div>
  <div class="row eval-actions">
    <button type="button" id="btn-run" onclick="run()">Run eval</button>
    <span id="eval-loading" class="eval-loading" hidden aria-live="polite"><span class="spinner" aria-hidden="true"></span><span>Running eval…</span></span>
  </div>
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
function thumbSrc(fn, sessionDir){
  const sd = sessionDir || document.getElementById('session').value;
  return '/image?session_dir='+encodeURIComponent(sd)+'&file='+encodeURIComponent(fn)+'&_='+Date.now();
}
function refreshThumbs(){
  document.querySelectorAll('img.thumb').forEach(img=>{
    const fn=img.dataset.file;
    const sd=img.dataset.session || '';
    if(fn) img.src=thumbSrc(fn, sd);
  });
}
function intInputClamped(elId,min,max,fallback){
  const v=parseInt(document.getElementById(elId).value,10);
  if(!Number.isFinite(v)) return fallback;
  return Math.max(min,Math.min(max,v));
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
async function loadRegistryBenchmarks(){
  const path=document.getElementById('registry-path').value.trim();
  const host=document.getElementById('registry-bench-list');
  host.innerHTML='';
  try{
    const o=await j('/registry_benchmarks','POST',{registry_path:path});
    if(o.error){ host.textContent='Error: '+String(o.error); return; }
    (o.benchmarks||[]).forEach(b=>{
      const w=document.createElement('div');
      const lab=document.createElement('label');
      const cb=document.createElement('input');
      cb.type='checkbox'; cb.name='reg-b'; cb.value=String(b.id);
      cb.checked=true;
      lab.appendChild(cb);
      const nOk=(b.sessions||[]).filter(s=>s.ok).length;
      const nTot=(b.sessions||[]).length;
      lab.appendChild(document.createTextNode(' '+String(b.label)+' ('+String(b.id)+') — ok sessions '+nOk+'/'+nTot));
      w.appendChild(lab);
      host.appendChild(w);
    });
    if(!(o.benchmarks||[]).length) host.textContent='No benchmarks in registry.';
  }catch(e){
    host.textContent='Request failed: '+(e&&e.message?e.message:String(e));
  }
}
function regBenchIds(){return Array.from(document.querySelectorAll("input[name='reg-b']:checked")).map(x=>String(x.value));}
function regSortDisplayKeys(keys){
  return keys.slice().sort((a,b)=>{
    const ma=String(a).match(/^s(\d+)$/); const mb=String(b).match(/^s(\d+)$/);
    if(ma&&mb) return parseInt(ma[1],10)-parseInt(mb[1],10);
    if(ma) return -1;
    if(mb) return 1;
    return String(a).localeCompare(String(b));
  });
}
function regPushRateBlock(lines, block, sectionTitle){
  if(!block) return;
  lines.push('=== '+sectionTitle+': by display (s#) ===');
  const dkeys=regSortDisplayKeys(Object.keys(block.by_display||{}));
  if(!dkeys.length) lines.push('(no rows)');
  else dkeys.forEach(d=>{
    const v=block.by_display[d];
    lines.push(String(d)+': '+v.matches+' / '+v.n+' ('+v.match_pct+'%)');
  });
  lines.push('=== '+sectionTitle+': by task ===');
  Object.keys(block.by_task||{}).sort((a,b)=>(parseInt(a,10)||0)-(parseInt(b,10)||0)).forEach(t=>{
    const v=block.by_task[t];
    lines.push('task '+t+': '+v.matches+' / '+v.n+' ('+v.match_pct+'%)');
  });
  lines.push('=== '+sectionTitle+': by benchmark ===');
  Object.keys(block.by_benchmark||{}).forEach(b=>{
    const v=block.by_benchmark[b];
    lines.push('benchmark '+b+': '+v.matches+' / '+v.n+' ('+v.match_pct+'%)');
    const bbd=(block.by_benchmark_by_display&&block.by_benchmark_by_display[b])||null;
    if(bbd&&Object.keys(bbd).length){
      regSortDisplayKeys(Object.keys(bbd)).forEach(d=>{
        const u=bbd[d];
        lines.push('  '+String(d)+': '+u.matches+' / '+u.n+' ('+u.match_pct+'%)');
      });
    }
  });
}
function regRenderAggregate(agg){
  const el=document.getElementById('reg-aggregate');
  if(!agg){ el.style.display='none'; el.textContent=''; return; }
  el.style.display='block';
  const lines=[];
  regPushRateBlock(lines, {
    by_display: agg.by_display,
    by_task: agg.by_task,
    by_benchmark: agg.by_benchmark,
    by_benchmark_by_display: agg.by_benchmark_by_display,
  }, '(3) Exact full JSON');
  lines.push('');
  regPushRateBlock(lines, agg.verb, '(3b) Verb field only');
  el.textContent=lines.join(String.fromCharCode(10));
}
function regRenderMismatches(agg){
  const host=document.getElementById('reg-mismatches');
  host.innerHTML='';
  if(!agg||!agg.mismatches_by_task) return;
  const h2=document.createElement('div');
  h2.className='group-head';
  h2.textContent='(4) Mismatches by task (benchmark labels)';
  host.appendChild(h2);
  Object.keys(agg.mismatches_by_task).sort((a,b)=>(parseInt(a,10)||0)-(parseInt(b,10)||0)).forEach(tid=>{
    const sec=document.createElement('section');
    sec.className='group-section';
    const hh=document.createElement('div');
    hh.className='group-head';
    hh.textContent='Task '+tid;
    sec.appendChild(hh);
    const tbl=document.createElement('table');
    tbl.innerHTML='<thead><tr><th>Image</th><th>Display</th><th>Benchmarks</th><th>Ground truth</th><th>Predicted</th></tr></thead>';
    const tb=document.createElement('tbody');
    (agg.mismatches_by_task[tid]||[]).forEach(m=>{
      const tr=document.createElement('tr');
      [m.image,m.display_setting,(m.benchmarks||[]).join(', '),m.ground_truth_json,m.predicted_json].forEach(txt=>{
        const td=document.createElement('td');
        const pre=document.createElement('pre');
        pre.style.margin='0'; pre.style.fontSize='.82rem'; pre.textContent=txt||'';
        td.appendChild(pre);
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
    tbl.appendChild(tb);
    sec.appendChild(tbl);
    host.appendChild(sec);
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
      model:document.getElementById('model').value,
      timeout:parseFloat(document.getElementById('timeout').value),
      max_output_tokens:parseInt(document.getElementById('max-out').value,10),
      thinking_budget:parseInt(document.getElementById('think').value,10),
      temperature:parseFloat(document.getElementById('temp').value),
      top_p:parseFloat(document.getElementById('top').value),
      top_k:parseInt(document.getElementById('topk').value,10),
      max_parallel:intInputClamped('max-parallel',1,64,8),
      retry_rounds:intInputClamped('retry-rounds',0,25,3),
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
      if(r.session_dir) img.dataset.session=r.session_dir;
      img.src=thumbSrc(r.image||'', r.session_dir||'');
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
      let statLine='Exact match: '+g.matches+' / '+g.n+' ('+pct+'%)';
      if(typeof g.verb_matches==='number'){
        const vp=g.n?((100*g.verb_matches/g.n).toFixed(1)):'0.0';
        statLine+=' · Verb only: '+g.verb_matches+' / '+g.n+' ('+vp+'%)';
      }
      st.textContent=statLine;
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
let regEvalBusy=false;
async function runRegistryEval(){
  if(regEvalBusy) return;
  const ids=regBenchIds();
  if(!ids.length){ alert('Load benchmarks (step 1) and keep at least one checked.'); return; }
  const btn=document.getElementById('btn-reg-run');
  const ld=document.getElementById('reg-eval-loading');
  regEvalBusy=true;
  btn.disabled=true;
  ld.hidden=false;
  try{
    const o=await j('/run_registry_eval','POST',{
      registry_path:document.getElementById('registry-path').value.trim(),
      benchmark_ids:ids,
      prompt_text:document.getElementById('prompt').value,
      infer_display_settings:document.getElementById('reg-infer-display').checked,
      selected_display_settings:document.getElementById('reg-infer-display').checked?[]:sels(),
      model:document.getElementById('model').value,
      timeout:parseFloat(document.getElementById('timeout').value),
      max_output_tokens:parseInt(document.getElementById('max-out').value,10),
      thinking_budget:parseInt(document.getElementById('think').value,10),
      temperature:parseFloat(document.getElementById('temp').value),
      top_p:parseFloat(document.getElementById('top').value),
      top_k:parseInt(document.getElementById('topk').value,10),
      max_parallel:intInputClamped('max-parallel',1,64,8),
      retry_rounds:intInputClamped('retry-rounds',0,25,3),
      filename_subset:document.getElementById('filename-subset').value
    });
    const err=o&&o.error;
    document.getElementById('sum').textContent=err?('Registry eval error: '+String(err)):(o.summary||'');
    document.getElementById('results').innerHTML='';
    document.getElementById('reg-mismatches').innerHTML='';
    if(err){ document.getElementById('reg-aggregate').style.display='none'; return; }
    regRenderAggregate(o.registry_aggregate||null);
    regRenderMismatches(o.registry_aggregate||null);
    const host=document.getElementById('results');
    function rowTr(r){
      const tr=document.createElement('tr');
      const hasGt=!!(r.ground_truth_json&&String(r.ground_truth_json).trim());
      tr.className=r.match===true?'match-ok':(hasGt?'match-no':'match-na');
      const img=document.createElement('img');
      img.className='thumb';
      img.alt=r.image||'';
      img.dataset.file=r.image||'';
      if(r.session_dir) img.dataset.session=r.session_dir;
      img.src=thumbSrc(r.image||'', r.session_dir||'');
      const td0=document.createElement('td');
      td0.className='thumb-cell';
      td0.appendChild(img);
      const cap=document.createElement('div');
      cap.className='fname';
      cap.textContent=(r.benchmark_id||'')+' | '+(r.image||'');
      td0.appendChild(cap);
      tr.appendChild(td0);
      const tdDisp=document.createElement('td');
      tdDisp.textContent=r.display_setting||'';
      tdDisp.style.fontWeight='600';
      tr.appendChild(tdDisp);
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
      groups=[{label:'All rows (registry)',display_setting:'',n:rs.length,matches:m,match_pct:parseFloat(pct),rows:rs}];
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
      let statLine='Exact match: '+g.matches+' / '+g.n+' ('+pct+'%)';
      if(typeof g.verb_matches==='number'){
        const vp=g.n?((100*g.verb_matches/g.n).toFixed(1)):'0.0';
        statLine+=' · Verb only: '+g.verb_matches+' / '+g.n+' ('+vp+'%)';
      }
      st.textContent=statLine;
      sec.appendChild(st);
      const tbl=document.createElement('table');
      tbl.innerHTML='<thead><tr><th>Image</th><th>Display</th><th>Match</th><th>Full prompt</th><th>Ground truth</th><th>Predicted</th><th>Raw reply</th></tr></thead>';
      const tb=document.createElement('tbody');
      (g.rows||[]).forEach(r=>tb.appendChild(rowTr(r)));
      tbl.appendChild(tb);
      sec.appendChild(tbl);
      host.appendChild(sec);
    });
  }catch(e){
    document.getElementById('sum').textContent='Registry eval failed: '+(e&&e.message?e.message:String(e));
  }finally{
    regEvalBusy=false;
    btn.disabled=false;
    ld.hidden=true;
  }
}
async function poll(){
  try{
    const o=await j('/status');
    const el=document.getElementById('st');
    if(o.gemini_up){ el.textContent='Gemini configured (API key / Vertex)'; el.className='ok'; }
    else { el.textContent='Gemini not configured — set GEMINI_API_KEY or Vertex env'; el.className='down'; }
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


def _safe_wfile_write(h: BaseHTTPRequestHandler, data: bytes) -> None:
    """Write response body; swallow client disconnects (aborted /image loads, tab close, etc.)."""
    try:
        h.wfile.write(data)
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
        pass


def _send(h: BaseHTTPRequestHandler, d: dict[str, Any], status: int = 200) -> None:
    raw = json.dumps(d, ensure_ascii=False).encode("utf-8")
    h.send_response(status)
    h.send_header("Content-Type", "application/json; charset=utf-8")
    h.send_header("Content-Length", str(len(raw)))
    h.end_headers()
    _safe_wfile_write(h, raw)


def _body(h: BaseHTTPRequestHandler) -> dict[str, Any]:
    n = int(h.headers.get("Content-Length", "0"))
    if n <= 0:
        return {}
    try:
        return json.loads(h.rfile.read(n).decode("utf-8"))
    except Exception:
        return {}


def _session_task_id(root: pathlib.Path) -> int | None:
    meta = root / "run_meta.json"
    if not meta.is_file():
        return None
    try:
        m = json.loads(meta.read_text(encoding="utf-8"))
        if m.get("task_id") is None:
            return None
        return int(m["task_id"])
    except Exception:
        return None


def _enrich_groups_verb_stats(groups: list[dict[str, Any]]) -> None:
    for g in groups:
        rs = list(g.get("rows") or [])
        n = int(g.get("n", len(rs)))
        vm = sum(1 for x in rs if x.get("verb_match") is True)
        g["verb_matches"] = vm
        g["verb_match_pct"] = round(100.0 * vm / n, 1) if n else 0.0


def _eval_one_gemini_row(
    fp: pathlib.Path,
    sidx: int,
    full_prompt: str,
    *,
    gt: dict[str, Any],
    model: str,
    timeout: float,
    max_output_tokens: int,
    thinking_budget: int,
    temperature: float,
    top_p: float,
    top_k: int,
    row_extras: dict[str, Any] | None,
) -> dict[str, Any]:
    img = np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8)
    t0 = time.perf_counter()
    try:
        raw = _query_gemini(
            img,
            full_prompt,
            model=model,
            timeout=timeout,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            thinking_budget=thinking_budget,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _r, pred = extract_reasoning_and_direction_dict(raw)
        g = gt.get(fp.name)
        match = qe._direction_match(g, pred, verb_mode=False)
        verb_match = qe._direction_match(g, pred, verb_mode=True)
        print(
            "[gemini] OK "
            f"image={fp.name!s} model={model!s} ms={elapsed_ms:.0f} "
            f"reply_chars={len(raw)} exact={match} verb={verb_match}",
            flush=True,
        )
    except Exception as e:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw = f"<error: {e}>"
        pred = None
        g = gt.get(fp.name)
        match = False
        verb_match = False
        err_one = str(e).replace("\n", " ")
        if len(err_one) > 500:
            err_one = err_one[:497] + "..."
        print(
            "[gemini] FAIL "
            f"image={fp.name!s} model={model!s} ms={elapsed_ms:.0f} error={err_one!s}",
            flush=True,
        )
    row: dict[str, Any] = {
        "image": fp.name,
        "display_setting": f"s{sidx}",
        "match": match,
        "verb_match": verb_match,
        "full_prompt_sent": full_prompt,
        "ground_truth_json": json.dumps(g, ensure_ascii=False, sort_keys=True) if g is not None else "",
        "predicted_json": json.dumps(pred, ensure_ascii=False, sort_keys=True) if pred is not None else "",
        "raw_reply": raw,
    }
    if row_extras:
        row.update(row_extras)
    return row


def _eval_gemini_session_rows(
    root: pathlib.Path,
    *,
    prompt_raw: str,
    sel: list[int],
    subset_needles: list[str],
    model: str,
    timeout: float,
    max_output_tokens: int,
    thinking_budget: int,
    temperature: float,
    top_p: float,
    top_k: int,
    row_extras: dict[str, Any] | None = None,
    include_image_basenames: frozenset[str] | None = None,
    max_parallel: int = 8,
    retry_rounds: int = 3,
    retry_sleep_s: float = 0.35,
) -> tuple[int, int, list[dict[str, Any]]]:
    """Evaluate one manual session directory; returns ``(n, n_exact_matches, rows)``.

    Each row includes ``match`` (exact full JSON) and ``verb_match`` (``verb`` field only).
    If ``include_image_basenames`` is set, only those image **filenames** (basename) are evaluated
    (in addition to display-setting and ``subset_needles`` filters).
    """
    root = root.resolve()
    _, img_dir, js = qe._session(str(root))
    if not img_dir.is_dir() or not js.is_file():
        return 0, 0, []
    gt = qe._gt(js)
    preview_matrix = qe._manual_preview_settings_matrix(root)
    task_desc = task_description_from_session_dir(root)
    jobs: list[tuple[pathlib.Path, int, str]] = []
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
        if include_image_basenames is not None and fp.name not in include_image_basenames:
            continue
        enabled = qe._layers_for_sidx(preview_matrix, sidx)
        prompt_with_task = vc.expand_task_placeholder(prompt_raw, task_desc)
        full_prompt = qe._expand_view_prompt_placeholders(prompt_with_task, enabled)
        jobs.append((fp, sidx, full_prompt))

    n_workers = max(1, min(_GEMINI_EVAL_PARALLEL_CAP, int(max_parallel)))
    rows: list[dict[str, Any]] = []
    if not jobs:
        return 0, 0, []
    if n_workers == 1:
        for fp, sidx, full_prompt in jobs:
            rows.append(
                _eval_one_gemini_row(
                    fp,
                    sidx,
                    full_prompt,
                    gt=gt,
                    model=model,
                    timeout=timeout,
                    max_output_tokens=max_output_tokens,
                    thinking_budget=thinking_budget,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    row_extras=row_extras,
                )
            )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [
                pool.submit(
                    _eval_one_gemini_row,
                    fp,
                    sidx,
                    full_prompt,
                    gt=gt,
                    model=model,
                    timeout=timeout,
                    max_output_tokens=max_output_tokens,
                    thinking_budget=thinking_budget,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    row_extras=row_extras,
                )
                for fp, sidx, full_prompt in jobs
            ]
            rows = [f.result() for f in futs]
    r_rounds = max(0, min(_GEMINI_EVAL_RETRY_ROUNDS_CAP, int(retry_rounds)))
    if r_rounds > 0:
        for rnd in range(r_rounds):
            to_retry = [
                i
                for i, r in enumerate(rows)
                if _retryable_gemini_row_error(str(r.get("raw_reply", "")))
            ]
            if not to_retry:
                break
            sample = ", ".join(jobs[i][0].name for i in to_retry[:10])
            if len(to_retry) > 10:
                sample += ", …"
            print(
                f"[gemini] sequential retry round {rnd + 1}/{r_rounds}: "
                f"{len(to_retry)} image(s) queued [{sample}]",
                flush=True,
            )
            rsleep = float(retry_sleep_s)
            for j, idx in enumerate(to_retry):
                if j > 0 and rsleep > 0:
                    time.sleep(rsleep)
                fp, sidx, full_prompt = jobs[idx]
                rows[idx] = _eval_one_gemini_row(
                    fp,
                    sidx,
                    full_prompt,
                    gt=gt,
                    model=model,
                    timeout=timeout,
                    max_output_tokens=max_output_tokens,
                    thinking_budget=thinking_budget,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    row_extras=row_extras,
                )
    n = len(rows)
    ok = sum(1 for r in rows if r.get("match") is True)
    return n, ok, rows


def _run(p: dict[str, Any]) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    root, img_dir, js = qe._session(str(p.get("session_dir", "")))
    if not img_dir.is_dir():
        return f"Missing images dir: {img_dir}", [], []
    if not js.exists():
        return f"Missing steering_events.jsonl: {js}", [], []
    prompt_raw = str(p.get("prompt_text", "")).strip()
    if not prompt_raw:
        return "Prompt required.", [], []
    sel = [qe._parse_s(s) for s in list(p.get("selected_display_settings", []) or [])]
    if not sel:
        return "Select at least one setting.", [], []
    if not _gemini_configured():
        return "Gemini not configured (GEMINI_API_KEY / GOOGLE_API_KEY or Vertex credentials).", [], []

    model = str(p.get("model", "gemini-2.5-flash"))
    timeout = float(p.get("timeout", 120.0))
    max_output_tokens = int(p.get("max_output_tokens", 2048))
    thinking_budget = int(p.get("thinking_budget", 1024))
    temperature = float(p.get("temperature", 0.6))
    top_p = float(p.get("top_p", 0.95))
    top_k = int(p.get("top_k", 40))
    subset_needles = qe.parse_filename_subset(p.get("filename_subset"))
    max_parallel = _max_parallel_requests(p)
    retry_rounds, retry_sleep_s = _retry_rounds_config(p)

    extras = {
        "session_dir": str(root),
        "task_id": _session_task_id(root),
    }
    n, ok, rows = _eval_gemini_session_rows(
        root,
        prompt_raw=prompt_raw,
        sel=sel,
        subset_needles=subset_needles,
        model=model,
        timeout=timeout,
        max_output_tokens=max_output_tokens,
        thinking_budget=thinking_budget,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        row_extras=extras,
        include_image_basenames=None,
        max_parallel=max_parallel,
        retry_rounds=retry_rounds,
        retry_sleep_s=retry_sleep_s,
    )
    verb_ok = sum(1 for r in rows if r.get("verb_match") is True)
    mism = n - ok
    groups = qe._build_groups(rows, str(p.get("session_dir", "")))
    _enrich_groups_verb_stats(groups)
    sub_note = f" | subset={len(subset_needles)} tokens" if subset_needles else ""
    parts = [
        f"Session {root}{sub_note} | parallel={max_parallel} retry_rounds={retry_rounds} | Evaluated {n} | Exact {ok}/{n} | Verb {verb_ok}/{n} | Mismatches (exact) {mism}"
    ]
    for g in groups:
        vm = int(g.get("verb_matches", 0))
        parts.append(
            f"{g['label']}: exact {g['matches']}/{g['n']} ({g['match_pct']}%) "
            f"verb {vm}/{g['n']} ({g.get('verb_match_pct', 0)}%)"
        )
    return " | ".join(parts), rows, groups


def _groups_from_rows_by_display(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One group per ``s#`` so registry/single multi-view results are not mixed in one table."""
    from collections import defaultdict

    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        ds = str(r.get("display_setting", "s0") or "s0")
        by_ds[ds].append(r)
    out: list[dict[str, Any]] = []
    for ds in mer.sort_display_setting_keys(list(by_ds.keys())):
        rs = by_ds[ds]
        n = len(rs)
        m = sum(1 for x in rs if x.get("match") is True)
        vm = sum(1 for x in rs if x.get("verb_match") is True)
        pct = round(100.0 * m / n, 1) if n else 0.0
        pct_v = round(100.0 * vm / n, 1) if n else 0.0
        out.append(
            {
                "display_setting": ds,
                "label": f"Display {ds}",
                "n": n,
                "matches": m,
                "match_pct": pct,
                "verb_matches": vm,
                "verb_match_pct": pct_v,
                "rows": rs,
            }
        )
    return out


def _run_registry(p: dict[str, Any]) -> dict[str, Any]:
    reg_s = str(p.get("registry_path", "")).strip()
    if not reg_s:
        return {"error": "registry_path required"}
    openpi_root = pathlib.Path(
        str(p.get("openpi_root") or os.environ.get("OPENPI_ROOT") or ".").strip() or "."
    ).expanduser().resolve()
    reg_path = pathlib.Path(reg_s).expanduser()
    if not reg_path.is_absolute():
        reg_path = (openpi_root / reg_path).resolve()
    else:
        try:
            reg_path = reg_path.resolve()
        except Exception:
            pass
    if not reg_path.is_file():
        return {"error": f"Registry file not found: {reg_path}"}
    try:
        registry = mer.load_registry(reg_path)
    except Exception as e:
        return {"error": f"Failed to load registry: {e!r}"}
    bids = [str(x).strip() for x in (p.get("benchmark_ids") or []) if str(x).strip()]
    if not bids:
        return {"error": "benchmark_ids required (select at least one benchmark)"}
    bset = set(bids)
    if not _gemini_configured():
        return {"error": "Gemini not configured (GEMINI_API_KEY / GOOGLE_API_KEY or Vertex credentials)."}
    prompt_raw = str(p.get("prompt_text", "")).strip()
    if not prompt_raw:
        return {"error": "prompt_text required"}
    sessions = mer.iter_selected_sessions(registry, bset, openpi_root=openpi_root)
    if not sessions:
        return {"error": "No sessions for the selected benchmark ids (check registry paths)."}
    infer_disp = p.get("infer_display_settings")
    if infer_disp is None:
        infer_disp = True
    if infer_disp:
        sel = mer.infer_display_setting_indices_for_sessions(sessions)
    else:
        sel = [qe._parse_s(s) for s in list(p.get("selected_display_settings", []) or [])]
        if not sel:
            return {
                "error": "Select at least one display setting under Session dir, or enable infer from registry."
            }
    subset_needles = qe.parse_filename_subset(p.get("filename_subset"))
    model = str(p.get("model", "gemini-2.5-flash"))
    timeout = float(p.get("timeout", 120.0))
    max_output_tokens = int(p.get("max_output_tokens", 2048))
    thinking_budget = int(p.get("thinking_budget", 1024))
    temperature = float(p.get("temperature", 0.6))
    top_p = float(p.get("top_p", 0.95))
    top_k = int(p.get("top_k", 40))
    max_parallel = _max_parallel_requests(p)
    retry_rounds, retry_sleep_s = _retry_rounds_config(p)

    all_rows: list[dict[str, Any]] = []
    n_tot = ok_tot = 0
    parts: list[str] = []
    for bid, blab, sroot, inc_names in sessions:
        imgd = sroot / "images"
        jf = sroot / "steering_events.jsonl"
        if not imgd.is_dir() or not jf.is_file():
            parts.append(f"skip {bid}@{sroot} (missing images/ or steering_events.jsonl)")
            continue
        tid = _session_task_id(sroot)
        extras = {
            "benchmark_id": bid,
            "benchmark_label": blab,
            "session_dir": str(sroot),
            "task_id": tid,
        }
        n, ok, rows = _eval_gemini_session_rows(
            sroot,
            prompt_raw=prompt_raw,
            sel=sel,
            subset_needles=subset_needles,
            model=model,
            timeout=timeout,
            max_output_tokens=max_output_tokens,
            thinking_budget=thinking_budget,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            row_extras=extras,
            include_image_basenames=inc_names,
            max_parallel=max_parallel,
            retry_rounds=retry_rounds,
            retry_sleep_s=retry_sleep_s,
        )
        n_tot += n
        ok_tot += ok
        parts.append(f"{bid} task={tid} @{sroot.name}: n={n} ok={ok}")
        all_rows.extend(rows)
    mism = n_tot - ok_tot
    verb_ok_tot = sum(1 for r in all_rows if r.get("verb_match") is True)
    agg = mer.aggregate_registry_metrics(all_rows)
    groups = _groups_from_rows_by_display(all_rows)
    disp_bits: list[str] = []
    for dk in mer.sort_display_setting_keys(list((agg.get("by_display") or {}).keys())):
        v = agg["by_display"][dk]
        disp_bits.append(f"{dk}={v['matches']}/{v['n']}")
    verb_disp_bits: list[str] = []
    vb = agg.get("verb") or {}
    for dk in mer.sort_display_setting_keys(list((vb.get("by_display") or {}).keys())):
        v = vb["by_display"][dk]
        verb_disp_bits.append(f"{dk}={v['matches']}/{v['n']}")
    disp_clause = f" | by_display (exact): {', '.join(disp_bits)}" if disp_bits else ""
    verb_disp_clause = (
        f" | by_display (verb): {', '.join(verb_disp_bits)}" if verb_disp_bits else ""
    )
    summary = (
        f"Registry {reg_path.name} | parallel={max_parallel} retry_rounds={retry_rounds} | display_indices={sel} | rows={n_tot} "
        f"exact={ok_tot}/{n_tot} verb={verb_ok_tot}/{n_tot} mism_exact={mism}"
        f"{disp_clause}{verb_disp_clause} | "
        + " | ".join(parts)
    )
    return {
        "summary": summary,
        "rows": all_rows,
        "groups": groups,
        "registry_aggregate": agg,
        "display_settings_indices": sel,
        "infer_display_settings": infer_disp,
        "max_parallel": max_parallel,
        "retry_rounds": retry_rounds,
        "retry_sleep_s": retry_sleep_s,
    }


class H(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/":
            raw = HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            _safe_wfile_write(self, raw)
            return
        parsed = urlparse(self.path)
        if parsed.path == "/status":
            _send(self, {"gemini_up": _gemini_configured()})
            return
        if parsed.path == "/image":
            q = parse_qs(parsed.query)
            session_dir = (q.get("session_dir") or [""])[0]
            file = (q.get("file") or [""])[0]
            path = qe._safe_session_image(session_dir, file)
            if path is None:
                self.send_response(HTTPStatus.NOT_FOUND)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                _safe_wfile_write(self, b"not found")
                return
            data = path.read_bytes()
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            _safe_wfile_write(self, data)
            return
        _send(self, {"error": "not found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        b = _body(self)
        try:
            if self.path == "/display_settings":
                _send(self, {"labels": qe._disp_labels(str(b.get("session_dir", "")))})
                return
            if self.path == "/run_eval":
                s, rows, groups = _run(b)
                _send(self, {"summary": s, "rows": rows, "groups": groups})
                return
            if self.path == "/registry_benchmarks":
                reg_s = str(b.get("registry_path", "")).strip()
                if not reg_s:
                    _send(self, {"error": "registry_path required"}, status=400)
                    return
                openpi_root = pathlib.Path(
                    str(b.get("openpi_root") or os.environ.get("OPENPI_ROOT") or ".").strip() or "."
                ).expanduser().resolve()
                rp = pathlib.Path(reg_s).expanduser()
                if not rp.is_absolute():
                    rp = (openpi_root / rp).resolve()
                else:
                    try:
                        rp = rp.resolve()
                    except Exception:
                        pass
                if not rp.is_file():
                    _send(self, {"error": f"Registry not found: {rp}"}, status=400)
                    return
                try:
                    reg = mer.load_registry(rp)
                    payload = mer.list_benchmarks_payload(reg, openpi_root=openpi_root)
                    _send(self, {"benchmarks": payload, "registry_path": str(rp), "openpi_root": str(openpi_root)})
                except Exception as e:
                    _send(self, {"error": str(e)}, status=500)
                return
            if self.path == "/run_registry_eval":
                out = _run_registry(b)
                if out.get("error"):
                    _send(self, out, status=400)
                else:
                    _send(self, out)
                return
            _send(self, {"error": "not found"}, status=404)
        except Exception as e:
            _send(self, {"error": str(e)}, status=500)

    def log_message(self, fmt: str, *args: object) -> None:
        return


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7861)
    a = p.parse_args()
    s = ThreadingHTTPServer((a.host, a.port), H)
    dpar = _max_parallel_requests(None)
    rr_d, rs_d = _retry_rounds_config(None)
    print(
        f"Gemini eval UI: http://{a.host}:{a.port} "
        f"(defaults: max_parallel={dpar}, retry_rounds={rr_d}, retry_sleep_s={rs_d}; "
        "env GEMINI_EVAL_MAX_PARALLEL, GEMINI_EVAL_RETRY_ROUNDS, GEMINI_EVAL_RETRY_SLEEP_S)"
    )
    s.serve_forever()


if __name__ == "__main__":
    main()

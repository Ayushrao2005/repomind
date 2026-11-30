// "Watch the agent think" + the hero terminal. Both only display recorded data from
// site/data/runs/<qid>.json — no text is invented here except UI labels.
import { esc, renderAnswer, citationResolver, callString, checkStates } from "./md.js";

const reduceMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = (ms) => new Promise((r) => setTimeout(r, reduceMotion() ? 0 : ms));
const cache = new Map();

export async function loadRun(qid) {
  if (!cache.has(qid)) cache.set(qid, fetch(`data/runs/${qid}.json`).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }));
  return cache.get(qid);
}

const GRADE_LABEL = { correct: "correct", partial: "partial", wrong: "wrong" };
const pill = (g) => `<span class="pill ${GRADE_LABEL[g] ? g : "neutral"}">${esc(g)}</span>`;

function codeBlock(rows, { highlight = () => false } = {}) {
  return `<pre class="code">${rows.map(([n, t]) =>
    `<span class="ln${highlight(n) ? " hl" : ""}"><span class="n">${n}</span>${esc(t)}</span>`).join("")}</pre>`;
}

function parseNumbered(text) {               // read_lines output: "  746| code"
  return String(text || "").split("\n").map((l) => {
    const m = /^\s*(\d+)\| ?(.*)$/.exec(l);
    return m ? [+m[1], m[2]] : ["", l];
  });
}

function startLine(loc) { const m = /:(\d+)/.exec(loc || ""); return m ? +m[1] : 1; }

// ---------------------------------------------------------------- terminal (hero)
let termToken = 0;
export async function playTerminal(run, el, titleEl, llm) {
  const token = ++termToken;
  const alive = () => token === termToken;
  titleEl.textContent = `replay · recorded run ${run.qid} · ${llm}`;
  el.innerHTML = "";
  const add = (cls, html) => { const p = document.createElement("div"); p.className = `term-line ${cls}`; p.innerHTML = html; el.appendChild(p); el.scrollTop = el.scrollHeight; return p; };

  const q = add("term-q", "");
  const caret = document.createElement("span"); caret.className = "caret";
  for (let i = 0; i <= run.question.length && alive(); i += 2) {
    q.textContent = run.question.slice(0, i); q.appendChild(caret);
    await sleep(18);
  }
  if (!alive()) return;
  caret.remove();
  for (const s of run.steps.filter((s) => s.kind === "tool")) {
    await sleep(420); if (!alive()) return;
    add("term-tool", `${callString(s.tool, s.args)} ${s.error ? "<span class='muted'>→ error</span>" : "<span class='muted'>✓</span>"}`);
  }
  const ans = run.steps.find((s) => s.kind === "answer");
  if (!ans) return;
  await sleep(500); if (!alive()) return;
  const box = add("term-ans", renderAnswer(ans.text, citationResolver(run.citations), { pending: true }));
  if (!reduceMotion()) {
    box.querySelectorAll("p, li, pre").forEach((n, i) => { n.classList.add("reveal"); setTimeout(() => n.classList.add("in"), 120 * i); });
  }
  await sleep(700);
  for (const chip of box.querySelectorAll(".cite.pending")) {
    if (!alive()) return;
    chip.classList.remove("pending");
    await sleep(260);
  }
  const passing = run.citations.filter((c) => c.exists && c.seen && c.support === "supported").length;
  add("term-meta", esc(`status: ${run.status} · ${run.steps.filter((s) => s.kind === "tool").length} tool calls · ` +
    `${passing}/${run.citations.length} citations pass all checks · hand grade: ${run.grade.grade}`));
}

// ---------------------------------------------------------------- replay section
export function initReplay(site) {
  const $ = (id) => document.getElementById(id);
  const select = $("run-select"), timeline = $("timeline"), panel = $("step-panel"), count = $("step-count"), verify = $("verify"), play = $("play");
  let run = null, idx = 0, timer = null;

  select.innerHTML = site.runs.map((r) =>
    `<option value="${esc(r.qid)}">${esc(r.qid)} · ${esc(r.question)} — ${esc(r.grade)}</option>`).join("");

  function stop() { clearInterval(timer); timer = null; play.setAttribute("aria-pressed", "false"); play.textContent = "▶ play"; }

  function citedRangesFor(path) {
    return run.citations.filter((c) => c.path === path && c.exists).map((c) => [c.start, c.end]);
  }

  function renderTool(s) {
    const o = s.output || {};
    if (s.error || o.error) return `<div class="errbox">${esc(s.error || o.error)}</div>`;
    if (s.tool === "search") {
      return `<div class="hits">${(o.results || []).map((h) => `<div class="hit"><div class="hit-head"><span class="loc">${esc(h.location)}</span>` +
        `<span class="muted">${esc(h.name)}</span><span class="pill neutral">${esc(h.role)}</span></div>` +
        codeBlock(String(h.preview || "").split("\n").map((t, i) => [startLine(h.location) + i, t])) + `</div>`).join("")}</div>`;
    }
    if (s.tool === "read_lines") {
      const cited = citedRangesFor(o.path);
      return `<p class="note">${esc(o.path)} · lines ${o.start}–${o.end} of ${o.total_lines}${o.truncated ? " (truncated)" : ""} · highlighted lines are cited in the final answer</p>` +
        codeBlock(parseNumbered(o.text), { highlight: (n) => cited.some(([a, b]) => n >= a && n <= b) });
    }
    if (s.tool === "find_definition") {
      const defs = o.definitions || [];
      if (!defs.length) return `<p class="muted">${esc(o.note || "no definition found")}</p>`;
      return `<div class="hits">${defs.map((d) => `<div class="hit"><div class="hit-head"><span class="loc">${esc(d.location)}</span>` +
        `<span class="pill neutral">${esc(d.type)}</span><span class="muted">${esc(d.role)}</span></div>` +
        (d.signature ? codeBlock([[startLine(d.location), d.signature]]) : "") + `</div>`).join("")}</div>`;
    }
    if (s.tool === "find_callers") {
      return `<p class="note">${esc(o.total)} call sites · ${esc(o.note || "")}</p>` +
        `<div class="hits">${(o.callers || []).map((c) => `<div class="hit"><div class="hit-head"><span class="loc">${esc(c.location)}</span><span class="muted">in ${esc(c.in)}</span></div>` +
          codeBlock([[startLine(c.location), c.line]]) + `</div>`).join("")}</div>`;
    }
    return `<pre class="code"><span class="ln">${esc(JSON.stringify(o, null, 2))}</span></pre>`;
  }

  function renderStep() {
    const s = run.steps[idx];
    count.textContent = `step ${idx + 1} / ${run.steps.length}`;
    timeline.querySelectorAll("button").forEach((b, i) => {
      if (i === idx) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current");
    });
    timeline.querySelectorAll("button")[idx]?.scrollIntoView({ block: "nearest", inline: "nearest" });
    let html = "";
    if (s.kind === "tool") {
      const shown = Object.entries(s.seen_added || {}).map(([p, rs]) => `${p} ${rs.map(([a, b]) => `${a}–${b}`).join(", ")}`).join(" · ");
      html = `<div class="panel-head"><span class="call">${callString(s.tool, s.args)}</span>` +
        (s.reproduced === "exact"
          ? `<span class="badge ok" title="recorded output size ${s.size.recorded} chars = reproduced ${s.size.reproduced}">reproduced · size matches</span>`
          : `<span class="badge part">reproduction differs from the original run</span>`) + `</div>` +
        (s.reproduced !== "exact" ? `<div class="warnbox">Recorded output was ${s.size.recorded} chars; this reproduction is ${s.size.reproduced}. Shown for reference only.</div>` : "") +
        (shown ? `<p class="note">Lines shown to the agent: ${esc(shown)}</p>` : "") + renderTool(s);
    } else {
      const resolve = citationResolver(run.citations);
      html = `<div class="panel-head"><span class="call"><span class="fn">final answer</span></span>` +
        (s.forced ? `<span class="badge part">forced: hit the ${esc(s.after)} limit</span>` : "") +
        `<span class="badge ${run.status === "verified" ? "ok" : run.status === "unverified" ? "bad" : "part"}">${esc(run.status)}</span></div>` +
        `<div class="answer">${renderAnswer(s.text, resolve)}</div>` +
        (run.citations.length ? `<h3 class="spaced">Citation checks</h3><div class="cites">${run.citations.map((c) => {
          const [e, r, p] = checkStates(c);
          return `<div class="cite-card"><div class="hit-head"><span class="loc">${esc(c.path)}:${c.start}-${c.end}</span><span class="badges">` +
            `<span class="badge ${e}">exists</span><span class="badge ${r}">read</span><span class="badge ${p || ""}">${esc(c.support || "not judged")}</span></span></div>` +
            (c.code ? codeBlock(c.code) : "") + (c.reason ? `<div class="reason">${esc(c.reason)}</div>` : "") + `</div>`;
        }).join("")}</div>` : `<p class="note spaced">No citations in this answer.</p>`) +
        `<div class="grade-box"><span>Hand grade ${pill(run.grade.grade)}</span><span class="muted">${esc(run.grade.reason)}</span>` +
        `<span class="small">Judge runs: ${pill(run.judge[0])} ${pill(run.judge[1])}</span></div>`;
    }
    panel.innerHTML = `<div class="panel" aria-live="polite">${html}</div>`;
  }

  async function open(qid, startAt = 0) {
    stop();
    select.value = qid;
    run = await loadRun(qid);
    idx = startAt;
    const v = run.verification;
    verify.innerHTML = v.exact
      ? `<span class="pill correct" title="${run.steps.filter((s) => s.kind === "tool").length} tool outputs match recorded sizes; citation 'read' flags match">replay verified</span>`
      : `<span class="pill partial">replay differs: ${v.steps_differing} step(s), ${v.seen_flag_mismatches} flag(s)</span>`;
    timeline.innerHTML = run.steps.map((s, i) => `<li><button type="button" data-i="${i}"><span class="ix">${i + 1}</span>` +
      `<span class="st">${s.kind === "tool" ? esc(s.tool) : s.forced ? "final answer (forced)" : "final answer"}` +
      `<small>${s.kind === "tool" ? esc(Object.values(s.args || {}).map(String).join(" · ")) : esc(run.status)}</small></span></button></li>`).join("");
    renderStep();
  }

  timeline.addEventListener("click", (e) => { const b = e.target.closest("button[data-i]"); if (b) { stop(); idx = +b.dataset.i; renderStep(); } });
  $("prev").addEventListener("click", () => { stop(); if (idx > 0) { idx--; renderStep(); } });
  $("next").addEventListener("click", () => { stop(); if (run && idx < run.steps.length - 1) { idx++; renderStep(); } });
  select.addEventListener("change", () => open(select.value));
  play.addEventListener("click", () => {
    if (timer) return stop();
    if (idx >= run.steps.length - 1) { idx = -1; }
    play.setAttribute("aria-pressed", "true"); play.textContent = "❚❚ pause";
    const tick = () => { if (idx < run.steps.length - 1) { idx++; renderStep(); } else stop(); };
    tick(); timer = setInterval(tick, 2600);
  });
  return { open };
}

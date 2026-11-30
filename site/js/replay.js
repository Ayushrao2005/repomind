// The hero terminal and the step-through replay. Both only show recorded data from
// site/data/runs/<qid>.json; the only text written here is UI labels.
import { esc, renderAnswer, citationResolver, callString } from "./md.js";

const reduceMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = (ms) => new Promise((r) => setTimeout(r, reduceMotion() ? 0 : ms));
const cache = new Map();

export function loadRun(qid) {
  if (!cache.has(qid)) cache.set(qid, fetch(`data/runs/${qid}.json`).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }));
  return cache.get(qid);
}

const GRADE = { correct: "correct", partial: "partly correct", wrong: "wrong" };
const passing = (run) => run.citations.filter((c) => c.exists && c.seen && c.support === "supported").length;

function codeBlock(rows, highlight = () => false) {
  return `<pre class="code">${rows.map(([n, t]) =>
    `<span class="ln${highlight(n) ? " hl" : ""}"><span class="n">${n}</span>${esc(t)}</span>`).join("")}</pre>`;
}

function parseNumbered(text) {               // read_lines output: "  746| code"
  return String(text || "").split("\n").map((l) => {
    const m = /^\s*(\d+)\| ?(.*)$/.exec(l);
    return m ? [+m[1], m[2]] : ["", l];
  });
}

const startLine = (loc) => { const m = /:(\d+)/.exec(loc || ""); return m ? +m[1] : 1; };

// ---------------------------------------------------------------- hero terminal
let termToken = 0;
export async function playTerminal(run, el, titleEl, llm) {
  const token = ++termToken;
  const alive = () => token === termToken;
  titleEl.textContent = `recorded run ${run.qid} · ${llm}`;
  el.innerHTML = "";
  const add = (cls, html) => { const p = document.createElement("div"); p.className = `term-line ${cls}`; p.innerHTML = html; el.appendChild(p); el.scrollTop = el.scrollHeight; return p; };

  const q = add("term-q", "");
  const caret = document.createElement("span"); caret.className = "caret";
  for (let i = 0; i <= run.question.length && alive(); i += 2) {
    q.textContent = run.question.slice(0, i); q.appendChild(caret);
    await sleep(18);
  }
  if (!alive()) return;
  q.textContent = run.question;
  for (const s of run.steps.filter((s) => s.kind === "tool")) {
    await sleep(420); if (!alive()) return;
    add("term-tool", `${callString(s.tool, s.args)} <span class="muted">${s.error ? "error" : "✓"}</span>`);
  }
  const ans = run.steps.find((s) => s.kind === "answer");
  if (!ans) return;
  await sleep(500); if (!alive()) return;
  const box = add("term-ans", renderAnswer(ans.text, citationResolver(run.citations), { pending: true }));
  if (!reduceMotion()) {
    box.querySelectorAll("p, li, pre").forEach((n, i) => { n.classList.add("fade"); setTimeout(() => n.classList.add("in"), 120 * i); });
  }
  await sleep(700);
  for (const chip of box.querySelectorAll(".cite.pending")) {
    if (!alive()) return;
    chip.classList.remove("pending");
    await sleep(260);
  }
  add("term-meta", esc(`${run.steps.filter((s) => s.kind === "tool").length} tool calls · ` +
    `${passing(run)}/${run.citations.length} citations pass all checks · hand grade: ${GRADE[run.grade.grade] || run.grade.grade}`));
}

// ---------------------------------------------------------------- step-through replay
export function initReplay(site) {
  const $ = (id) => document.getElementById(id);
  const select = $("run-select"), list = $("timeline"), panel = $("step-panel"), count = $("step-count");
  const prev = $("prev"), next = $("next");
  let run = null, idx = 0;

  select.innerHTML = site.runs.map((r) =>
    `<option value="${esc(r.qid)}">${esc(r.question)} (${esc(GRADE[r.grade] || r.grade)})</option>`).join("");

  const citedRanges = (path) => run.citations.filter((c) => c.path === path && c.exists).map((c) => [c.start, c.end]);

  function toolOutput(s) {
    const o = s.output || {};
    if (s.error || o.error) return `<div class="errbox">${esc(s.error || o.error)}</div>`;
    if (s.tool === "search") {
      return `<div class="hits">${(o.results || []).map((h) => `<div class="hit"><div class="hit-head"><span class="loc">${esc(h.location)}</span>` +
        `<span class="muted">${esc(h.name)}</span></div>` +
        codeBlock(String(h.preview || "").split("\n").map((t, i) => [startLine(h.location) + i, t])) + `</div>`).join("")}</div>`;
    }
    if (s.tool === "read_lines") {
      const cited = citedRanges(o.path);
      return `<p class="note">${esc(o.path)}, lines ${o.start} to ${o.end}${o.truncated ? " (cut short)" : ""}. Highlighted lines are cited in the final answer.</p>` +
        codeBlock(parseNumbered(o.text), (n) => cited.some(([a, b]) => n >= a && n <= b));
    }
    if (s.tool === "find_definition") {
      const defs = o.definitions || [];
      if (!defs.length) return `<p class="muted">${esc(o.note || "No definition found.")}</p>`;
      return `<div class="hits">${defs.map((d) => `<div class="hit"><div class="hit-head"><span class="loc">${esc(d.location)}</span>` +
        `<span class="muted">${esc(d.type)}</span></div>` + (d.signature ? codeBlock([[startLine(d.location), d.signature]]) : "") + `</div>`).join("")}</div>`;
    }
    if (s.tool === "find_callers") {
      return `<p class="note">${esc(o.total)} call sites. ${esc(o.note || "")}</p>` +
        `<div class="hits">${(o.callers || []).map((c) => `<div class="hit"><div class="hit-head"><span class="loc">${esc(c.location)}</span><span class="muted">in ${esc(c.in)}</span></div>` +
          codeBlock([[startLine(c.location), c.line]]) + `</div>`).join("")}</div>`;
    }
    return codeBlock([["", JSON.stringify(o)]]);
  }

  function toolStep(s) {
    const check = s.reproduced === "exact"
      ? `<p class="note">Re-created output matches the recorded size (${s.size.recorded} characters).</p>`
      : `<div class="warnbox">This reproduction differs from the original run: recorded ${s.size.recorded} characters, re-created ${s.size.reproduced}. Shown for reference only.</div>`;
    return `<p class="call">${callString(s.tool, s.args)}</p>${check}${toolOutput(s)}`;
  }

  function answerStep(s) {
    const resolve = citationResolver(run.citations);
    const yn = (ok) => `<span class="${ok ? "yes" : "no"}">${ok ? "yes" : "no"}</span>`;
    const rows = run.citations.map((c) => `<tr><td><details><summary>${esc(c.path)}:${c.start}-${c.end}</summary>` +
      (c.code ? codeBlock(c.code) : "") + (c.reason ? `<p class="reason">${esc(c.reason)}</p>` : "") + `</details></td>` +
      `<td>${yn(c.exists)}</td><td>${yn(c.exists && c.seen)}</td>` +
      `<td><span class="${c.support === "supported" ? "yes" : c.support === "partial" ? "part" : "no"}">${esc(c.support || "not judged")}</span></td></tr>`).join("");
    return `<p class="call"><span class="fn">final answer</span>${s.forced ? ` <span class="muted">(hit the ${esc(s.after)} limit, then asked to answer)</span>` : ""}</p>` +
      `<div class="answer">${renderAnswer(s.text, resolve)}</div>` +
      (run.citations.length
        ? `<h3 class="checks-title">Citation checks <span class="muted small">(${passing(run)} of ${run.citations.length} pass all three)</span></h3>` +
          `<div class="table-wrap"><table class="checks"><thead><tr><th>Citation</th><th>Exists</th><th>Read by agent</th><th>Supports claim</th></tr></thead><tbody>${rows}</tbody></table></div>`
        : `<p class="note">No citations in this answer.</p>`) +
      `<p class="grade"><b>Hand grade: ${esc(GRADE[run.grade.grade] || run.grade.grade)}.</b> <span class="muted">${esc(run.grade.reason)}</span></p>`;
  }

  function render() {
    const s = run.steps[idx];
    count.textContent = `step ${idx + 1} of ${run.steps.length}`;
    prev.disabled = idx === 0;
    next.disabled = idx === run.steps.length - 1;
    list.querySelectorAll("button").forEach((b, i) => { if (i === idx) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current"); });
    panel.innerHTML = `<div class="panel">${s.kind === "tool" ? toolStep(s) : answerStep(s)}</div>`;
  }

  async function open(qid) {
    select.value = qid;
    run = await loadRun(qid);
    idx = 0;
    list.innerHTML = run.steps.map((s, i) => `<li><button type="button" data-i="${i}"><span class="ix">${i + 1}</span>` +
      `<span class="st">${s.kind === "tool" ? esc(s.tool) : "final answer"}` +
      `<small>${s.kind === "tool" ? esc(Object.values(s.args || {}).map(String).join(" · ")) : esc(run.status)}</small></span></button></li>`).join("");
    render();
  }

  list.addEventListener("click", (e) => { const b = e.target.closest("button[data-i]"); if (b) { idx = +b.dataset.i; render(); } });
  prev.addEventListener("click", () => { if (idx > 0) { idx--; render(); } });
  next.addEventListener("click", () => { if (run && idx < run.steps.length - 1) { idx++; render(); } });
  select.addEventListener("change", () => open(select.value));
  return { open };
}

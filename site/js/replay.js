// Step through recorded agent runs. Everything shown comes from site/data/runs/<qid>.json;
// the only text written here is UI labels.
import { esc, renderAnswer, citationResolver, callString } from "./md.js";

const cache = new Map();
function loadRun(qid) {
  if (!cache.has(qid)) cache.set(qid, fetch(`data/runs/${qid}.json`).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }));
  return cache.get(qid);
}

const GRADE = { correct: "correct", partial: "partly correct", wrong: "wrong" };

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
const yesNo = (ok) => `<span class="${ok ? "yes" : "no"}">${ok ? "yes" : "no"}</span>`;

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
    if (s.error || o.error) return `<p class="no">${esc(s.error || o.error)}</p>`;
    if (s.tool === "search") {
      return (o.results || []).map((h) => `<div class="hit"><p class="loc">${esc(h.location)} <span class="muted">${esc(h.name)}</span></p>` +
        codeBlock(String(h.preview || "").split("\n").map((t, i) => [startLine(h.location) + i, t])) + `</div>`).join("");
    }
    if (s.tool === "read_lines") {
      const cited = citedRanges(o.path);
      return `<p class="muted">${esc(o.path)}, lines ${o.start} to ${o.end}${o.truncated ? " (cut short)" : ""}. Highlighted lines are cited in the final answer.</p>` +
        codeBlock(parseNumbered(o.text), (n) => cited.some(([a, b]) => n >= a && n <= b));
    }
    if (s.tool === "find_definition") {
      const defs = o.definitions || [];
      if (!defs.length) return `<p class="muted">${esc(o.note || "No definition found.")}</p>`;
      return defs.map((d) => `<div class="hit"><p class="loc">${esc(d.location)} <span class="muted">${esc(d.type)}</span></p>` +
        (d.signature ? codeBlock([[startLine(d.location), d.signature]]) : "") + `</div>`).join("");
    }
    if (s.tool === "find_callers") {
      return `<p class="muted">${esc(o.total)} call sites. ${esc(o.note || "")}</p>` +
        (o.callers || []).map((c) => `<div class="hit"><p class="loc">${esc(c.location)} <span class="muted">in ${esc(c.in)}</span></p>` +
          codeBlock([[startLine(c.location), c.line]]) + `</div>`).join("");
    }
    return `<pre class="code">${esc(JSON.stringify(o, null, 2))}</pre>`;
  }

  function toolStep(s) {
    const check = s.reproduced === "exact"
      ? `<p class="muted small">Re-created output matches the recorded size (${s.size.recorded} characters).</p>`
      : `<p class="warn small">This reproduction differs from the original run: recorded ${s.size.recorded} characters, re-created ${s.size.reproduced}. Shown for reference only.</p>`;
    return `<p class="call">${callString(s.tool, s.args)}</p>${check}${toolOutput(s)}`;
  }

  function answerStep(s) {
    const resolve = citationResolver(run.citations);
    const rows = run.citations.map((c) => `<tr><td><details><summary><code>${esc(c.path)}:${c.start}-${c.end}</code></summary>` +
      (c.code ? codeBlock(c.code) : "") + (c.reason ? `<p class="muted small">${esc(c.reason)}</p>` : "") + `</details></td>` +
      `<td>${yesNo(c.exists)}</td><td>${yesNo(c.exists && c.seen)}</td>` +
      `<td><span class="${c.support === "supported" ? "yes" : c.support === "partial" ? "warn" : "no"}">${esc(c.support || "not judged")}</span></td></tr>`).join("");
    return `<p class="call">Final answer${s.forced ? ` <span class="muted">(the agent hit its ${esc(s.after)} limit and was asked to answer)</span>` : ""}</p>` +
      `<div class="answer">${renderAnswer(s.text, resolve)}</div>` +
      (run.citations.length
        ? `<h3>Citation checks</h3><div class="table-scroll"><table class="checks"><thead><tr><th>Citation</th><th>Exists</th><th>Read by agent</th><th>Supports the claim</th></tr></thead><tbody>${rows}</tbody></table></div>`
        : `<p class="muted">No citations in this answer.</p>`) +
      `<p><b>Hand grade: ${esc(GRADE[run.grade.grade] || run.grade.grade)}.</b> <span class="muted">${esc(run.grade.reason)}</span></p>`;
  }

  function render() {
    const s = run.steps[idx];
    count.textContent = `Step ${idx + 1} of ${run.steps.length}`;
    prev.disabled = idx === 0;
    next.disabled = idx === run.steps.length - 1;
    list.querySelectorAll("button").forEach((b, i) => { if (i === idx) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current"); });
    panel.innerHTML = `<div class="panel">${s.kind === "tool" ? toolStep(s) : answerStep(s)}</div>`;
  }

  async function open(qid) {
    select.value = qid;
    run = await loadRun(qid);
    idx = 0;
    list.innerHTML = run.steps.map((s, i) =>
      `<li><button type="button" data-i="${i}">${i + 1}. ${s.kind === "tool" ? esc(s.tool) : "answer"}</button></li>`).join("");
    render();
  }

  list.addEventListener("click", (e) => { const b = e.target.closest("button[data-i]"); if (b) { idx = +b.dataset.i; render(); } });
  prev.addEventListener("click", () => { if (idx > 0) { idx--; render(); } });
  next.addEventListener("click", () => { if (run && idx < run.steps.length - 1) { idx++; render(); } });
  select.addEventListener("change", () => open(select.value));
  return { open };
}

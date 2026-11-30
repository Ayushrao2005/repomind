// Safe, tiny markdown + citation-chip rendering. Everything is HTML-escaped first;
// only our own tags are added afterwards, so recorded model text can't inject markup.

export const esc = (s) => String(s).replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// Same citation grammar as src/repomind/agent/citations.py
const BRACKET = /\[([^\[\]]*?\.[A-Za-z0-9]+:\d+[^\[\]]*)\]/g;
const LOC = /^([\w./\-]+\.[A-Za-z0-9]+):(\d+)(?:\s*[-–]\s*(\d+))?$/;
const BARE = /^(\d+)(?:\s*[-–]\s*(\d+))?$/;

export function parseBracket(inner) {
  const out = [];
  let path = null;
  for (let tok of inner.split(/[,;]/)) {
    tok = tok.trim();
    let m = LOC.exec(tok);
    if (m) {
      path = m[1].replace(/^[./]+/, "");
      const a = +m[2], b = m[3] ? +m[3] : a;
      out.push({ path, start: Math.min(a, b), end: Math.max(a, b) });
    } else if (path && (m = BARE.exec(tok))) {
      const a = +m[1], b = m[2] ? +m[2] : a;
      out.push({ path, start: Math.min(a, b), end: Math.max(a, b) });
    }
  }
  return out;
}

/** Returns a function that maps a parsed citation to its recorded check result (in answer order). */
export function citationResolver(records) {
  const used = new Set();
  return (c) => {
    const i = records.findIndex((r, ix) => !used.has(ix) && r.path === c.path && r.start === c.start && r.end === c.end);
    if (i < 0) return null;
    used.add(i);
    return records[i];
  };
}

export function checkStates(r) {
  if (!r) return ["", "", ""];
  const support = r.support === "supported" ? "ok" : r.support === "partial" ? "part" : r.support ? "bad" : "";
  return [r.exists ? "ok" : "bad", r.exists && r.seen ? "ok" : "bad", support];
}

export function chipHTML(c, r, pending = false) {
  const [e, s, p] = checkStates(r);
  const label = `${c.path.split("/").pop()}:${c.start === c.end ? c.start : `${c.start}-${c.end}`}`;
  const pass = r && r.exists && r.seen && r.support === "supported";
  const title = r
    ? `${c.path}:${c.start}-${c.end} · exists ${r.exists ? "✓" : "✗"} · read ${r.exists && r.seen ? "✓" : "✗"} · supported: ${r.support || "not judged"}`
    : `${c.path}:${c.start}-${c.end}`;
  return `<span class="cite${pass ? " pass" : ""}${pending ? " pending" : ""}" title="${esc(title)}">${esc(label)}` +
    `<span class="ck" aria-hidden="true"><i class="${e}"></i><i class="${s}"></i><i class="${p}"></i></span></span>`;
}

function inline(text, resolve, pending) {
  // split on `code` spans first so brackets inside code are never treated as citations
  return text.split(/(`[^`]+`)/g).map((part) => {
    if (/^`[^`]+`$/.test(part)) return `<code>${esc(part.slice(1, -1))}</code>`;
    let html = esc(part).replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
    return html.replace(BRACKET, (_, inner) =>
      parseBracket(inner.replace(/&amp;/g, "&")).map((c) => chipHTML(c, resolve ? resolve(c) : null, pending)).join(""));
  }).join("");
}

/** Markdown subset used by the agent: paragraphs, - / * / 1. lists, ``` fences, `code`, **bold**, citations. */
export function renderAnswer(text, resolve, { pending = false } = {}) {
  const lines = String(text).replace(/\r/g, "").split("\n");
  const out = [];
  let list = null, para = [], fence = null;
  const flushPara = () => { if (para.length) { out.push(`<p>${inline(para.join(" "), resolve, pending)}</p>`); para = []; } };
  const flushList = () => { if (list) { out.push(`<${list.tag}>${list.items.map((i) => `<li>${inline(i, resolve, pending)}</li>`).join("")}</${list.tag}>`); list = null; } };
  for (const raw of lines) {
    if (fence !== null) {
      if (/^\s*```/.test(raw)) { out.push(`<pre class="code">${fence.map((l) => `<span class="ln">${esc(l)}</span>`).join("")}</pre>`); fence = null; }
      else fence.push(raw);
      continue;
    }
    if (/^\s*```/.test(raw)) { flushPara(); flushList(); fence = []; continue; }
    const line = raw.trim();
    const ul = /^[-*•]\s+(.*)$/.exec(line), ol = /^\d+[.)]\s+(.*)$/.exec(line);
    if (ul || ol) {
      flushPara();
      const tag = ul ? "ul" : "ol";
      if (!list || list.tag !== tag) { flushList(); list = { tag, items: [] }; }
      list.items.push((ul || ol)[1]);
    } else if (!line) { flushPara(); flushList(); }
    else if (list && /^\s{2,}/.test(raw)) { list.items[list.items.length - 1] += " " + line; }
    else { flushList(); para.push(line.replace(/^#+\s*/, "")); }
  }
  if (fence) out.push(`<pre class="code">${fence.map((l) => `<span class="ln">${esc(l)}</span>`).join("")}</pre>`);
  flushPara(); flushList();
  return out.join("");
}

export function callString(tool, args) {
  const parts = Object.entries(args || {}).map(([k, v]) => `${k}=${typeof v === "string" ? JSON.stringify(v) : v}`);
  return `<span class="fn">${esc(tool)}</span>(${esc(parts.join(", "))})`;
}

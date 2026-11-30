// Every number on the page comes from data/site.json (made by scripts/export_site_data.py).
import { esc } from "./md.js";
import { loadRun, playTerminal, initReplay } from "./replay.js";

// The four search methods shown in the results table, in plain words.
const SEARCH_ROWS = [
  ["bm25", "Keywords only (BM25)"],
  ["vector: bge-small", "Embeddings only (bge-small)"],
  ["vector: jina-code", "Embeddings only (jina-code, a code model)"],
  ["hybrid: bm25 + bge-small", "Keywords + bge-small, combined (default)"],
];

const get = (obj, path) => path.split(".").reduce((o, k) => (o == null ? o : o[k]), obj);
const fmt = (v, f) => {
  if (v == null) return "?";
  if (f === "int") return Number(v).toLocaleString("en-US");
  if (f === "short") return String(v).slice(0, 7);
  return String(v);
};

function found(config, group) {           // hit@5 as "questions found", e.g. 0.8 of 20 -> 16
  const s = config.summary[group];
  return Math.round(s["hit@5"] * s.n);
}

function derived(site) {
  const R = site.retrieval, byId = Object.fromEntries(R.configs.map((c) => [c.id, c]));
  const def = R.configs.find((c) => c.default);
  return {
    n_author: R.group_sizes.author,
    n_retrieval: R.group_sizes.author + R.group_sizes.user,
    hybrid_found: found(def, "author"),
    rows: SEARCH_ROWS.filter(([id]) => byId[id]).map(([id, label]) => ({ label, n: found(byId[id], "author"), default: byId[id].default })),
  };
}

function bindAll(view) {
  document.querySelectorAll("[data-bind]").forEach((el) => { el.textContent = fmt(get(view, el.dataset.bind), el.dataset.fmt); });
}

function initSearchTable(calc) {
  document.getElementById("search-rows").innerHTML = calc.rows.map((r) =>
    `<tr${r.default ? ' class="default"' : ""}><td>${esc(r.label)}</td><td class="num">${r.n} of ${calc.n_author}</td></tr>`).join("");
}

function initTheme() {
  const btn = document.getElementById("theme-toggle"), label = document.getElementById("theme-label");
  const sync = () => {
    const dark = document.documentElement.dataset.theme === "dark";
    label.textContent = dark ? "Light mode" : "Dark mode";
    btn.setAttribute("aria-pressed", String(dark));
  };
  btn.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("repomind-theme", next); } catch (e) { /* storage blocked: the choice just isn't remembered */ }
    sync();
  });
  sync();
}

function initCopy() {
  document.querySelectorAll("button[data-copy]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pre = document.getElementById(btn.dataset.copy);
      try {
        await navigator.clipboard.writeText(pre.textContent);
        btn.textContent = "Copied"; btn.classList.add("done");
      } catch (e) {                         // clipboard blocked: select the text so Ctrl+C works
        const range = document.createRange();
        range.selectNodeContents(pre);
        const sel = window.getSelection();
        sel.removeAllRanges(); sel.addRange(range);
        btn.textContent = "Press Ctrl+C";
      }
      setTimeout(() => { btn.textContent = "Copy"; btn.classList.remove("done"); }, 1500);
    });
  });
}

async function main() {
  initTheme();
  initCopy();
  const site = await (await fetch("data/site.json")).json();
  const calc = derived(site);
  bindAll({ ...site, calc });
  initSearchTable(calc);
  const replay = initReplay(site);
  const first = site.agent.rows.find((r) => r.missed_by_search && r.grade !== "wrong");
  await replay.open(first ? first.qid : site.runs[0].qid);

  const term = document.getElementById("term-body"), title = document.getElementById("term-title");
  const heroRun = await loadRun(site.hero.run);
  const start = () => playTerminal(heroRun, term, title, site.llm);
  document.getElementById("term-replay").addEventListener("click", start);
  start();
}

main().catch((err) => {
  console.error(err);
  document.getElementById("step-panel").textContent = "Could not load the recorded runs.";
});

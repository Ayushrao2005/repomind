// Runs in <head> before first paint so the page never flashes the wrong theme.
// Light is the default for everyone; dark only if the visitor picked it (or ?theme= in tests).
(function () {
  var t = null;
  try { t = new URLSearchParams(location.search).get("theme") || localStorage.getItem("repomind-theme"); } catch (e) {}
  document.documentElement.setAttribute("data-theme", t === "dark" ? "dark" : "light");
})();

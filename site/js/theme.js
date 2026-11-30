// Runs before first paint (in <head>) so the page never flashes the wrong theme.
// Order: ?theme= (used by screenshot tests) > saved choice > system preference.
(function () {
  var t = null;
  try { t = new URLSearchParams(location.search).get("theme") || localStorage.getItem("repomind-theme"); } catch (e) {}
  if (t !== "light" && t !== "dark") {
    t = window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }
  document.documentElement.setAttribute("data-theme", t);
})();

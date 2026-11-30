"""Local QA for the website: errors, CSP, interactions, mobile overflow, screenshots.

    pip install playwright        # uses the installed Microsoft Edge, no browser download
    python scripts/check_site.py --shots <dir>

Serves site/ with render.yaml's headers (scripts/serve_site.py) and drives Edge headless.
Exit code 1 if any check fails.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import sys
import threading
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from serve_site import ROOT, Handler, load_headers  # noqa: E402

from playwright.sync_api import sync_playwright  # noqa: E402

SECTIONS = ["top", "use", "demo", "replay", "results", "limits"]
VIEWPORTS = {"desktop": dict(viewport={"width": 1280, "height": 900}),
             "mobile": dict(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True, device_scale_factor=2)}


def serve(port: int):
    Handler.headers_cfg = load_headers()
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=str(ROOT / "site")))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()
    args.shots.mkdir(parents=True, exist_ok=True)
    httpd = serve(args.port)
    base = f"http://127.0.0.1:{args.port}/"
    failures: list[str] = []
    check = lambda ok, msg: (print(("PASS " if ok else "FAIL ") + msg), ok or failures.append(msg))

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)

        # Light is the default for every visitor, even with a dark system setting; the choice is remembered.
        ctx = browser.new_context(color_scheme="dark")
        page = ctx.new_page()
        page.goto(base, wait_until="networkidle")
        check(page.evaluate("document.documentElement.dataset.theme") == "light", "default theme is light even when the system prefers dark")
        check(page.inner_text("#theme-label") == "Dark mode", "header toggle is labelled 'Dark mode'")
        page.locator("#term-body .term-meta").wait_for(timeout=30000)
        anims = page.evaluate("document.getAnimations().filter(a => !(a.effect && a.effect.target && a.effect.target.closest('.term'))).length")
        check(anims == 0, f"no animations outside the hero terminal replay ({anims})")
        page.click("#theme-toggle")
        page.reload(wait_until="networkidle")
        check(page.evaluate("document.documentElement.dataset.theme") == "dark", "dark choice is remembered after reload")
        page.click("#theme-toggle")
        page.reload(wait_until="networkidle")
        check(page.evaluate("document.documentElement.dataset.theme") == "light", "switching back to light is remembered")
        ctx.close()

        for vp_name, vp in VIEWPORTS.items():
            for theme in ("light", "dark"):
                ctx = browser.new_context(**vp, reduced_motion="reduce")   # terminal finishes instantly
                ctx.grant_permissions(["clipboard-read", "clipboard-write"], origin=base.rstrip("/"))
                page = ctx.new_page()
                errors, external, failed, bytes_total = [], set(), [], [0]
                page.on("console", lambda m: m.type in ("error", "warning") and errors.append(f"{m.type}: {m.text}"))
                page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
                page.on("requestfailed", lambda r: failed.append(f"{r.url} {r.failure}"))
                def on_response(r):
                    host = urlparse(r.url).hostname
                    if host not in ("127.0.0.1", None) and not r.url.startswith("data:"):
                        external.add(host)
                    if r.status >= 400:
                        failed.append(f"{r.status} {r.url}")
                    try:
                        bytes_total[0] += len(r.body())
                    except Exception:
                        pass
                page.on("response", on_response)
                resp = page.goto(f"{base}?theme={theme}", wait_until="networkidle")
                page.wait_for_selector("#search-rows tr")
                page.wait_for_selector("#timeline li")
                page.locator("#term-body .term-meta").wait_for(timeout=15000)
                tag = f"{vp_name}/{theme}"

                if vp_name == "desktop" and theme == "light":
                    hdrs = resp.headers
                    check("content-security-policy" in hdrs and "x-content-type-options" in hdrs, f"{tag}: security headers present")
                unbound = page.eval_on_selector_all("[data-bind]", "els => els.filter(e => !e.textContent.trim() || e.textContent.trim() === '?').map(e => e.dataset.bind)")
                check(not unbound, f"{tag}: all data-bound numbers filled {unbound if unbound else ''}")
                overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
                check(overflow <= 0, f"{tag}: no horizontal page scroll (overflow {overflow}px)")
                check(page.locator("#search-rows tr").count() == 4, f"{tag}: results table has 4 search methods")

                if theme == "light":   # interactions once per viewport
                    page.click("button[data-copy='cmd-1']")
                    clip = page.evaluate("navigator.clipboard.readText()")
                    check(clip == page.inner_text("#cmd-1"), f"{tag}: copy button copies the command ({clip!r})")
                    page.select_option("#run-select", "q06")
                    page.wait_for_load_state("networkidle")   # (wait_for_function would need eval, which our CSP blocks)
                    page.click("#next")
                    check(page.inner_text("#step-count").startswith("step 2"), f"{tag}: replay picker and Next work")
                    page.click("#timeline li:last-child button")
                    check(page.locator("#step-panel table.checks tbody tr").count() > 0, f"{tag}: final answer shows citation checks")
                    check(page.is_disabled("#next"), f"{tag}: Next is disabled on the last step")
                    page.select_option("#run-select", "q14")
                    page.locator("#step-count", has_text="step 1 of").wait_for()
                    text = page.inner_text("body")
                    check("—" not in text, f"{tag}: no em dashes in page text")

                page.evaluate("window.scrollTo(0, 0)")
                page.screenshot(path=str(args.shots / f"{vp_name}-{theme}-full.png"), full_page=True)
                for sec in SECTIONS:
                    el = page.locator(f"#{sec}")
                    el.scroll_into_view_if_needed()
                    el.screenshot(path=str(args.shots / f"{vp_name}-{theme}-{sec}.png"))

                csp = [e for e in errors if "Content Security Policy" in e or "Refused" in e]
                check(not csp, f"{tag}: no CSP violations {csp[:2] if csp else ''}")
                check(not [e for e in errors if e not in csp], f"{tag}: no console/page errors {errors[:3] if errors else ''}")
                check(not failed, f"{tag}: no failed requests {failed[:3] if failed else ''}")
                check(not external, f"{tag}: no third-party requests {sorted(external) if external else ''}")
                if vp_name == "desktop" and theme == "light":
                    print(f"     page weight (video not loaded until played): {bytes_total[0] / 1024:.0f} KB")
                ctx.close()
        browser.close()
    httpd.shutdown()
    print(f"\n{'ALL CHECKS PASSED' if not failures else f'{len(failures)} FAILED'} · screenshots in {args.shots}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

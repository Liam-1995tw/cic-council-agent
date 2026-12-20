"""Start the dashboard, open every page in a headless browser and save real screenshots.

Usage: python dashboard/screenshots.py [--out DIR] [--port 8610] [--mode full_tools] [--session 0]
Requires: pip install playwright && playwright install chromium
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["market", "backtest", "session", "ablation", "cost"]


def wait_up(url: str, timeout: float = 90) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except Exception:
            time.sleep(1)
    raise RuntimeError("dashboard did not start")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "screenshots"))
    ap.add_argument("--port", type=int, default=8610)
    ap.add_argument("--mode", default="full_tools")
    ap.add_argument("--session", type=int, default=0)
    ap.add_argument("--width", type=int, default=1500)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = f"http://localhost:{a.port}"
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard" / "app.py"), "--server.port", str(a.port),
                             "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_up(base)
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            browser = None
            for channel in (None, "msedge", "chrome"):      # bundled Chromium first, then an installed browser
                try:
                    browser = pw.chromium.launch(channel=channel) if channel else pw.chromium.launch()
                    break
                except Exception:
                    continue
            if browser is None:
                raise RuntimeError("no browser available: run `playwright install chromium`")
            page = browser.new_page(viewport={"width": a.width, "height": 950}, device_scale_factor=2)
            for name in PAGES:
                url = f"{base}/?page={name}" + (f"&mode={a.mode}&session={a.session}" if name == "session" else "")
                page.goto(url, wait_until="networkidle")
                page.wait_for_timeout(6000)
                # Streamlit scrolls inside its own container: grow the viewport to the full content height.
                h = page.evaluate("() => Math.max(...[...document.querySelectorAll('section.main, [data-testid=stMain]')]"
                                  ".map(e => e.scrollHeight), document.body.scrollHeight)")
                page.set_viewport_size({"width": a.width, "height": min(int(h) + 40, 6000)})
                page.wait_for_timeout(2500)
                page.screenshot(path=str(out / f"dash_{name}.png"))
                page.set_viewport_size({"width": a.width, "height": 950})
                page.screenshot(path=str(out / f"dash_{name}_top.png"))
                print("saved", name, h)
            browser.close()
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()

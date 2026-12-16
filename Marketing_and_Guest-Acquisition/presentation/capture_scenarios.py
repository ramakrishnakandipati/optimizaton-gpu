"""Drive the Streamlit app through the deck's scenarios and save one screenshot for each step of the story.

The servers started here write to a temporary folder, so the repository's outputs/ are not touched.
Run from the project root:  python presentation/capture_scenarios.py
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests
from playwright.sync_api import expect, sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SHOTS = HERE / "screenshots"
API_PORT, UI_PORT = 5055, 8555


def wait(url):
    for _ in range(240):
        try:
            if requests.get(url, timeout=2).ok:
                return
        except requests.ConnectionError:
            pass
        time.sleep(0.5)
    raise TimeoutError(url)


def idle(page):
    page.wait_for_timeout(1200)
    expect(page.locator('[data-testid="stStatusWidget"]')).to_have_count(0, timeout=600_000)
    page.wait_for_timeout(1500)


def slider(page, label, start, step, value):
    handle = page.get_by_role("slider", name=label)
    handle.focus()
    page.keyboard.press("Home")
    for _ in range(round((value - start) / step)):
        page.keyboard.press("ArrowRight")
    page.wait_for_timeout(600)


def visible(page, testid):
    return page.locator(f'[data-testid="{testid}"]:visible')


def clip(page, first, last, name):
    """Screenshot from the top of `first` to the bottom of `last`, across the main column."""
    idle(page)
    a, b = first.bounding_box(), last.bounding_box()
    main = page.locator('[data-testid="stMainBlockContainer"]').bounding_box()
    page.screenshot(path=SHOTS / f"{name}.png", clip={
        "x": main["x"] + 40, "y": a["y"] - 10, "width": main["width"] - 80, "height": b["y"] + b["height"] - a["y"] + 20})
    print("ok", name, flush=True)


def shown(page, testid):
    """Visible elements of the main column only, never the sidebar."""
    return page.locator(f'[data-testid="stMain"] [data-testid="{testid}"]:visible')


def kpis(page, name):
    clip(page, shown(page, "stMetric").first, shown(page, "stMetric").last, name)


def media(page, name, budget, roas):
    slider(page, "Total marketing budget ($)", 150_000, 25_000, budget)
    slider(page, "Minimum blended ROAS", 0.0, 0.25, roas)
    page.get_by_role("button", name="Re-optimise media").click()
    idle(page)
    kpis(page, f"{name}_kpi")
    clip(page, page.get_by_text("Saturation curves and optimal operating points"), shown(page, "stPlotlyChart").first, name)


def offers(page, name, promo, suite, first, last):
    slider(page, "Promotional budget ($)", 0, 10_000, promo)
    slider(page, "Oceanfront Suite upgrade cap (× available)", 0.0, 0.1, suite)
    page.get_by_role("button", name="Re-allocate offers").click()
    idle(page)
    kpis(page, f"{name}_kpi")
    clip(page, first(), last(), name)


def main():
    SHOTS.mkdir(exist_ok=True)
    env = {**os.environ, "HMO_PORT": str(API_PORT), "HMO_OUTPUT_DIR": tempfile.mkdtemp(),
           "PYTHONDONTWRITEBYTECODE": "1"}
    log = open(Path(tempfile.gettempdir()) / "hmo_capture.log", "w")
    servers = [subprocess.Popen([sys.executable, "src/api/app.py"], cwd=ROOT, env=env, stdout=log, stderr=log),
               subprocess.Popen([sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py",
                                 "--server.headless", "true", "--server.port", str(UI_PORT), "--server.address",
                                 "127.0.0.1", "--browser.gatherUsageStats", "false"],
                                cwd=ROOT, env=env, stdout=log, stderr=log)]
    try:
        wait(f"http://127.0.0.1:{API_PORT}/api/v1/health")
        wait(f"http://127.0.0.1:{UI_PORT}/_stcore/health")
        with sync_playwright() as pw:
            page = pw.chromium.launch().new_page(viewport={"width": 1500, "height": 3200})
            page.goto(f"http://127.0.0.1:{UI_PORT}")
            page.get_by_role("button", name="Run End-to-End GPU Pipeline").click(timeout=120_000)
            expect(page.get_by_text("Incremental room revenue", exact=True)).to_be_visible(timeout=900_000)
            idle(page)
            clip(page, shown(page, "stMetric").first, shown(page, "stGraphVizChart"), "overview")
            clip(page, page.get_by_text("Loop rounds", exact=True), visible(page, "stDataFrame").first, "loop_rounds")

            page.get_by_role("tab", name="2 · Media & Meta-Search").click()
            idle(page)
            media(page, "budget_300k", 300_000, 3.5)
            media(page, "budget_1200k", 1_200_000, 3.5)
            media(page, "roas_floor_6", 1_200_000, 6.0)
            media(page, "base_650k", 650_000, 3.5)
            clip(page, page.get_by_text("Spend moves away from sold-out nights"), shown(page, "stPlotlyChart").nth(1), "sellout")

            page.get_by_role("tab", name="3 · Offers & Loyalty").click()
            idle(page)
            audit = (lambda: page.get_by_text("Cannibalisation audit (scored on ground truth)"),
                     lambda: page.get_by_text("Offers are planned on expected acceptances"))
            rooms = (lambda: page.get_by_text("Upgrade shadow prices by room tier"),
                     lambda: shown(page, "stPlotlyChart").nth(1))
            offers(page, "promo_50k", 50_000, 1.0, *audit)
            offers(page, "promo_400k", 400_000, 1.0, *audit)
            offers(page, "suite_0", 200_000, 0.0, *rooms)
            offers(page, "suite_3", 200_000, 3.0, *rooms)

            page.get_by_role("tab", name="4 · Solver Diagnostics").click()
            idle(page)
            clip(page, page.get_by_text("Convergence", exact=True), visible(page, "stPlotlyChart").first, "convergence")

            page.get_by_role("tab", name="5 · API Inspector").click()
            idle(page)
            page.get_by_role("button", name="Send GET").click()
            expect(page.get_by_text("HTTP 200")).to_be_visible(timeout=60_000)
            clip(page, visible(page, "stSelectbox").first, visible(page, "stJson"), "api")
    finally:
        for proc in servers:
            proc.terminate()
            proc.wait(timeout=30)
        log.close()


if __name__ == "__main__":
    main()

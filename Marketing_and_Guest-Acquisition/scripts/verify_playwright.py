"""Start Flask and Streamlit headlessly, drive /apidocs and all six tabs, save full-page screenshots.

Fails on any Streamlit exception or error box, or a browser page error.
Only the two server processes started here are stopped afterwards.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "outputs" / "screenshots"
API_PORT = int(os.environ.get("HMO_PORT", "5000"))
UI_PORT = int(os.environ.get("HMO_UI_PORT", "8501"))
WIDTH = 1500
TABS = [("1 · Executive Overview", "tab1_executive_overview.png", "Incremental room revenue"),
        ("2 · Media & Meta-Search", "tab2_media_meta_search.png", "Meta-search bid multipliers"),
        ("3 · Offers & Loyalty", "tab3_offers_loyalty.png", "Upgrade shadow prices by room tier"),
        ("4 · Solver Diagnostics", "tab4_solver_diagnostics.png", "Constraint audit"),
        ("5 · API Inspector", "tab5_api_inspector.png", "HTTP 200"),
        ("6 · End-to-End Flow", "tab6_end_to_end_flow.png", "Overall results")]


def port_busy(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_for(url: str, proc: subprocess.Popen, timeout: float = 120):
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"server for {url} exited with code {proc.returncode}")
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


def check_clean(page, where: str):
    bad = page.locator('[data-testid="stException"], [data-testid="stAlertContentError"]')
    if bad.count():
        raise AssertionError(f"{where}: {bad.all_inner_texts()}")


def full_page_shot(page, path: Path):
    """Streamlit scrolls inside its own container, so grow the window to fit the whole tab first."""
    page.set_viewport_size({"width": WIDTH, "height": 900})
    height = page.evaluate("() => document.querySelector('[data-testid=\"stMain\"]').scrollHeight")
    page.set_viewport_size({"width": WIDTH, "height": max(900, int(height) + 40)})
    idle(page)
    page.screenshot(path=path)


def main() -> int:
    for port in (API_PORT, UI_PORT):
        if port_busy(port):
            print(f"port {port} is already in use; stop that server or set HMO_PORT / HMO_UI_PORT")
            return 1
    SHOTS.mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "logs").mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HMO_PORT": str(API_PORT), "PYTHONDONTWRITEBYTECODE": "1"}
    log = open(ROOT / "outputs" / "logs" / "playwright_servers.log", "w")
    servers = []
    try:
        api = subprocess.Popen([sys.executable, "src/api/app.py"], cwd=ROOT, env=env, stdout=log, stderr=log)
        servers.append(api)
        ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py",
                               "--server.headless", "true", "--server.port", str(UI_PORT),
                               "--server.address", "127.0.0.1", "--browser.gatherUsageStats", "false"],
                              cwd=ROOT, env=env, stdout=log, stderr=log)
        servers.append(ui)
        wait_for(f"http://127.0.0.1:{API_PORT}/api/v1/health", api)
        wait_for(f"http://127.0.0.1:{UI_PORT}/_stcore/health", ui)

        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": WIDTH, "height": 1000})
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))

            page.goto(f"http://127.0.0.1:{API_PORT}/apidocs/")
            expect(page.locator(".opblock")).to_have_count(6, timeout=60_000)
            page.screenshot(path=SHOTS / "swagger_apidocs.png", full_page=True)
            if errors:
                raise AssertionError(f"/apidocs page errors: {errors}")
            print("ok  /apidocs (6 operations)")

            page.goto(f"http://127.0.0.1:{UI_PORT}")
            page.get_by_role("button", name="Run End-to-End GPU Pipeline").click(timeout=120_000)
            expect(page.get_by_text("Incremental room revenue", exact=True)).to_be_visible(timeout=900_000)
            idle(page)

            for name, shot, marker in TABS:
                page.set_viewport_size({"width": WIDTH, "height": 1000})
                page.get_by_role("tab", name=name).click()
                idle(page)
                if name.startswith("2"):
                    page.get_by_role("button", name="Re-optimise media").click()
                    idle(page)
                if name.startswith("3"):
                    page.get_by_role("button", name="Re-allocate offers").click()
                    idle(page)
                if name.startswith("5"):
                    page.get_by_role("button", name="Send GET").click()
                expect(page.get_by_text(marker).first).to_be_visible(timeout=600_000)
                idle(page)
                check_clean(page, name)
                full_page_shot(page, SHOTS / shot)
                print(f"ok  {name} -> {shot}")
                if name.startswith("6"):
                    for number, key in enumerate(("media", "offers", "overall"), 1):
                        page.locator(f".st-key-flow_{key}").screenshot(path=SHOTS / f"flow_{number}_{key}.png")
                        print(f"ok  flow_{number}_{key}.png")
            if errors:
                raise AssertionError(f"browser page errors: {errors}")
            browser.close()
        print("Playwright verification passed")
        return 0
    finally:
        for proc in servers:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
        log.close()


if __name__ == "__main__":
    sys.exit(main())

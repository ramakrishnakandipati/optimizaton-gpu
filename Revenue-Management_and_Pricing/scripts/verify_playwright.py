"""Start Flask and Streamlit headlessly, drive all 6 tabs and /apidocs, save screenshots.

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
API_PORT, UI_PORT = 5000, 8501
TABS = [("1 · Executive", "tab1_executive_command_center.png"),
        ("2 · Elasticity Lab", "tab2_gpu_elasticity_lab.png"),
        ("3 · Network RM", "tab3_network_rm_bid_prices.png"),
        ("4 · Dynamic Pricing", "tab4_dynamic_pricing_sandbox.png"),
        ("5 · Booking Simulator", "tab5_live_booking_simulator.png"),
        ("6 · End-to-End Flow", "tab6_end_to_end_flow.png")]
FLOW_STAGES = ["data", "forecast", "network", "pricing", "booking", "overall"]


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


def check_clean(page, where: str):
    bad = page.locator('[data-testid="stException"], [data-testid="stAlertContentError"]')
    # a FENCE booking decision is also drawn as an error box; it is a result, not a failure
    texts = [t for t in bad.all_inner_texts() if not t.startswith("FENCE")]
    if texts:
        raise AssertionError(f"{where}: {texts}")


def idle(page):
    page.wait_for_timeout(1200)
    expect(page.locator('[data-testid="stStatusWidget"]')).to_have_count(0, timeout=600_000)
    page.wait_for_timeout(1500)


def main() -> int:
    for port in (API_PORT, UI_PORT):
        if port_busy(port):
            print(f"port {port} is already in use; stop that server first")
            return 1
    SHOTS.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "RMS_PORT": str(API_PORT), "PYTHONDONTWRITEBYTECODE": "1"}
    log = open(ROOT / "outputs" / "logs" / "playwright_servers.log", "w")
    servers = []
    try:
        api = subprocess.Popen([sys.executable, "api/app.py"], cwd=ROOT, env=env, stdout=log, stderr=log)
        servers.append(api)
        ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py",
                               "--server.headless", "true", "--server.port", str(UI_PORT),
                               "--server.address", "127.0.0.1", "--browser.gatherUsageStats", "false"],
                              cwd=ROOT, env=env, stdout=log, stderr=log)
        servers.append(ui)
        wait_for(f"http://127.0.0.1:{API_PORT}/api/v1/health", api)
        wait_for(f"http://127.0.0.1:{UI_PORT}/_stcore/health", ui)

        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1500, "height": 1900})
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))

            page.goto(f"http://127.0.0.1:{API_PORT}/apidocs/")
            expect(page.locator(".opblock").first).to_be_visible(timeout=60_000)
            page.screenshot(path=SHOTS / "swagger_api_docs.png", full_page=True)
            if errors:
                raise AssertionError(f"/apidocs page errors: {errors}")

            page.goto(f"http://127.0.0.1:{UI_PORT}")
            page.get_by_role("button", name="Run full pipeline").click(timeout=60_000)
            expect(page.get_by_text("RevPAR", exact=True)).to_be_visible(timeout=600_000)
            idle(page)

            for name, shot in TABS:
                page.get_by_role("tab", name=name).click()
                idle(page)
                if name.startswith("3"):
                    page.get_by_role("button", name="Re-solve network with this buffer").click()
                    expect(page.get_by_text("Expected network revenue")).to_be_visible(timeout=600_000)
                if name.startswith("4"):
                    page.get_by_role("button", name="Re-price with these guardrails").click()
                    expect(page.get_by_text("Showing sandbox rates")).to_be_visible(timeout=600_000)
                if name.startswith("5"):
                    page.get_by_role("button", name="Evaluate request").click()
                    expect(page.get_by_text("Decision trace")).to_be_visible(timeout=120_000)
                if name.startswith("6"):
                    expect(page.locator(".st-key-flow_overall")).to_be_visible(timeout=120_000)
                idle(page)
                check_clean(page, name)
                if name.startswith("6"):
                    # Streamlit scrolls inside its own container, so make the window tall enough for the whole tab
                    page.set_viewport_size({"width": 1500, "height": 3600})
                    idle(page)
                    for number, stage in enumerate(FLOW_STAGES, 1):
                        part = f"flow_{number}_{stage}.png"
                        page.locator(f".st-key-flow_{stage}").screenshot(path=SHOTS / part)
                        print(f"ok  {name} -> {part}")
                page.screenshot(path=SHOTS / shot)
                print(f"ok  {name} -> {shot}")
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

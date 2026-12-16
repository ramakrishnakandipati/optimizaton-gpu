"""Drive the Streamlit app through booking, overbooking and guardrail scenarios and save screenshots.

The API started here writes to a temporary folder, so the repository's outputs/ are not touched.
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
API = """
import tempfile
from api.app import create_app
from src.pipeline import RMSPipeline
from src.utils.artifact_exporter import ArtifactExporter
create_app(RMSPipeline(exporter=ArtifactExporter(tempfile.mkdtemp()))).run(port=5055, threaded=True)
"""
BOOKINGS = [("booking_accept", "2027-02-23", 2, "STD", "Transient_BAR", 0),
            ("booking_upsell", "2027-01-16", 1, "STD", "Corporate_Negotiated", 157.16),
            ("booking_fence", "2027-01-16", 1, "EXEC", "Corporate_Negotiated", 379.94)]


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


def choose(page, label, value):
    box = page.locator('[data-testid="stSelectbox"]:visible').filter(has_text=label).first
    box.locator("input").click()
    page.keyboard.type(value)
    page.wait_for_timeout(300)
    page.keyboard.press("Enter")
    page.wait_for_timeout(300)


def number(page, label, value):
    field = page.get_by_label(label, exact=True)
    field.fill(str(value))
    field.press("Tab")


def clip(page, first, last, name):
    """Screenshot the page from the top of `first` to the bottom of `last`."""
    a, b = first.bounding_box(), last.bounding_box()
    page.screenshot(path=SHOTS / f"{name}.png",
                    clip={"x": 60, "y": a["y"] - 12, "width": 1380, "height": b["y"] + b["height"] - a["y"] + 24})


def main():
    SHOTS.mkdir(exist_ok=True)
    env = {**os.environ, "RMS_API_URL": "http://127.0.0.1:5055/api/v1", "PYTHONDONTWRITEBYTECODE": "1"}
    log = open(Path(tempfile.gettempdir()) / "rms_capture.log", "w")
    servers = [subprocess.Popen([sys.executable, "-c", API], cwd=ROOT, env=env, stdout=log, stderr=log),
               subprocess.Popen([sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py", "--server.headless",
                                 "true", "--server.port", "8555", "--server.address", "127.0.0.1",
                                 "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env, stdout=log, stderr=log)]
    try:
        wait("http://127.0.0.1:5055/api/v1/health")
        wait("http://127.0.0.1:8555/_stcore/health")
        with sync_playwright() as pw:
            page = pw.chromium.launch().new_page(viewport={"width": 1500, "height": 2600})
            page.goto("http://127.0.0.1:8555")
            page.get_by_role("button", name="Run full pipeline").click(timeout=60_000)
            expect(page.get_by_text("RevPAR", exact=True).first).to_be_visible(timeout=600_000)
            idle(page)

            page.get_by_role("tab", name="5 · Booking Simulator").click()
            idle(page)
            for name, date, nights, room, segment, offer in BOOKINGS:
                choose(page, "Arrival date", date)
                number(page, "Nights", nights)
                choose(page, "Requested room", room)
                choose(page, "Guest segment", segment)
                number(page, "Offered nightly rate (0 = use our quote)", offer)
                page.get_by_role("button", name="Evaluate request").click()
                idle(page)
                clip(page, page.locator('[data-testid="stForm"]'),
                     page.locator('[data-testid="stDataFrame"]:visible').last, name)
                print("ok", name)

            page.get_by_role("tab", name="3 · Network RM").click()
            idle(page)
            slider = page.get_by_role("slider").first
            for pct in (0, 20):
                slider.focus()
                page.keyboard.press("Home")
                for _ in range(pct):
                    page.keyboard.press("ArrowRight")
                idle(page)
                page.get_by_role("button", name="Re-solve network with this buffer").click()
                idle(page)
                expect(page.get_by_text("Expected network revenue")).to_be_visible(timeout=600_000)
                clip(page, page.get_by_text("Overbooking buffer simulator"),
                     page.get_by_text("Sandbox only: deliverables"), f"overbooking_{pct}")
                print("ok overbooking", pct)

            page.get_by_role("tab", name="4 · Dynamic Pricing").click()
            idle(page)
            smoothing = page.get_by_role("slider", name="Max day-over-day change")
            smoothing.focus()
            page.keyboard.press("End")
            idle(page)
            page.get_by_role("button", name="Re-price with these guardrails").click()
            expect(page.get_by_text("Showing sandbox rates")).to_be_visible(timeout=600_000)
            idle(page)
            charts = page.locator('[data-testid="stPlotlyChart"]:visible')
            clip(page, page.get_by_text("Guardrail sandbox"), charts.nth(0), "guardrail_relaxed")
            print("ok guardrail")
    finally:
        for proc in servers:
            proc.terminate()
            proc.wait(timeout=30)
        log.close()


if __name__ == "__main__":
    main()

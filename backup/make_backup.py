"""Backup for the live demo: screenshots of the running app saved into one HTML file.

Run from the repo root with the address of the app:
    python backup/make_backup.py https://team26-income.streamlit.app/~/+/
Streamlit Cloud shows the app inside a frame. The /~/+/ address opens the app page itself.
For a local run start streamlit run app.py and use http://localhost:8501.
It needs playwright (pip install playwright) and Chromium.
"""
import base64
import shutil
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
OUT = Path(__file__).resolve().parent / "app_backup.html"
SCENARIOS = [
    ("Example A: 40, married, Prof-school (the model is right)", None,
     "Example A. A 40-year-old married man with Prof-school education. He earns >50K and the model is right."),
    ("Example B: 32, married clerk (the model misses her)", None,
     "Example B. A 32-year-old married clerk. She earns >50K, but the model says <=50K."),
    ("Example B: 32, married clerk (the model misses her)", 8000,
     "Example B with a capital gain of 8,000 USD. The probability jumps, because in the data almost everybody "
     "with a gain above 7,000 earns >50K."),
]


def shoot(page, example, gain):
    page.goto(URL, wait_until="networkidle")
    page.get_by_role("button", name="Predict").wait_for(timeout=60000)
    page.locator("div[data-testid='stSelectbox']").first.click()
    page.get_by_role("option", name=example).click()
    page.wait_for_timeout(1500)
    if gain is not None:
        page.get_by_label("Capital gain (USD per year)").fill(str(gain))
    page.get_by_role("button", name="Predict").click()
    page.get_by_test_id("stImage").wait_for(timeout=60000)
    page.wait_for_timeout(3000)
    print(example[:9], gain, page.get_by_test_id("stMetricValue").all_inner_texts())
    return base64.b64encode(page.screenshot(full_page=True)).decode()


with sync_playwright() as p:
    chromium = shutil.which("chromium")
    browser = p.chromium.launch(executable_path=chromium) if chromium else p.chromium.launch()
    page = browser.new_page(viewport={"width": 1400, "height": 2300})
    parts = []
    for example, gain, text in SCENARIOS:
        image = shoot(page, example, gain)
        parts.append(f'<h2>{text}</h2>\n<img src="data:image/png;base64,{image}">')
    browser.close()

OUT.write_text(
    "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"><title>Team 26 app backup</title>\n"
    "<style>body{font-family:sans-serif;max-width:1400px;margin:20px auto;padding:0 16px}"
    "img{width:100%;border:1px solid #ccc;margin-bottom:40px}</style></head><body>\n"
    "<h1>Income >50K app, team 26: saved output</h1>\n"
    "<p>Screenshots of the deployed app at https://team26-income.streamlit.app/, used if the live app does not open.</p>\n"
    + "\n".join(parts) + "\n</body></html>\n")
print("saved", OUT)

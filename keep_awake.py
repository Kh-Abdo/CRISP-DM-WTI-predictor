"""Visit the Streamlit app with a headless browser; click the wake-up button if it is asleep.
Used by .github/workflows/keep-awake.yml. Not needed by the app itself."""
import os
from playwright.sync_api import sync_playwright

URL = os.environ.get("APP_URL", "https://crisp-dm-wti-predictor.streamlit.app/")

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(URL, wait_until="domcontentloaded", timeout=60_000)
    page.wait_for_timeout(5_000)
    wake = page.get_by_role("button", name="Yes, get this app back up")
    if wake.count():
        print("App was asleep: waking it up")
        wake.first.click()
        page.wait_for_timeout(120_000)        # give it time to boot
    else:
        print("App is awake")
        page.wait_for_timeout(20_000)
    browser.close()

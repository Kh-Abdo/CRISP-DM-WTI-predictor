"""Keep the Streamlit app awake. Used by .github/workflows/keep-awake.yml (not by the app itself).

Opens the app in a headless browser, clicks "wake up" if it is asleep, then waits until the
dashboard has really loaded inside Streamlit's iframe and stays connected for a while, so the
visit counts as real activity. Exits with an error if the dashboard never appears, so a failed
visit shows up as a red run in the Actions tab instead of a silent "success".
"""
import os
import sys
import time
from playwright.sync_api import sync_playwright

URL = os.environ.get("APP_URL", "https://crisp-dm-wti-predictor.streamlit.app/")
READY_TEXT = "Next-Day Forecast"      # appears once the app has made its forecast
WAKE_BUTTON = "Yes, get this app back up"
LOAD_TIMEOUT = 300                    # seconds to wait for the dashboard
STAY = 60                             # seconds to stay connected once it has loaded
SCREENSHOT = os.environ.get("SCREENSHOT", "keep_awake.png")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def dashboard_loaded(page):
    """True once any frame (the app runs inside an iframe) shows the forecast."""
    for frame in page.frames:
        try:
            if READY_TEXT in frame.inner_text("body", timeout=1_000):
                return True
        except Exception:
            pass
    return False


def main():
    with sync_playwright() as p:
        # BROWSER_CHANNEL=chrome uses an installed Chrome instead of Playwright's own Chromium.
        browser = p.chromium.launch(channel=os.environ.get("BROWSER_CHANNEL") or None)
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        log(f"Opening {URL}")
        page.goto(URL, wait_until="domcontentloaded", timeout=60_000)

        woke, start = False, time.time()
        while time.time() - start < LOAD_TIMEOUT:
            if dashboard_loaded(page):
                break
            button = page.get_by_role("button", name=WAKE_BUTTON)
            if not woke and button.count():
                log("App was asleep: clicking the wake-up button")
                button.first.click()
                woke = True
            time.sleep(3)
        else:
            page.screenshot(path=SCREENSHOT, full_page=True)
            log(f"Dashboard did not load within {LOAD_TIMEOUT} s (screenshot: {SCREENSHOT})")
            browser.close()
            sys.exit(1)

        log(f"Dashboard loaded after {time.time() - start:.0f} s"
            + (" (woken from sleep)" if woke else " (app was awake)"))
        time.sleep(STAY)
        page.screenshot(path=SCREENSHOT, full_page=True)
        log(f"Stayed {STAY} s, done")
        browser.close()


if __name__ == "__main__":
    main()

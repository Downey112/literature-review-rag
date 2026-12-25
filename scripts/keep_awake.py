"""Open the live Streamlit app in a headless browser so it doesn't go to sleep.

If the app is already asleep, click "Yes, get this app back up!" and wait for
it to boot. Exits 1 (red run, email to the repo owner) if the app never loads.

Env: APP_URL (default: the live app), BROWSER_PATH (optional, e.g. a local
Brave/Chrome exe for testing on Windows).
"""

import os
import re
import sys
import time

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

APP_URL = os.environ.get("APP_URL", "https://luqman-literature-review-rag.streamlit.app/?selftest=1")
FRAME_URL_MARKER = "/~/+/"
READY_TEXT = "Ask the papers"
SELF_TEST = "Self-test:"
SELF_TEST_OK = "search and statement checker are ready"
SELF_TEST_WAIT_S = 180  # the first one after a restart downloads two models
WAKE_BUTTON = re.compile(r"get this app back up", re.IGNORECASE)
BOOT_WAIT_S = 300   # a cold start after sleep can take a few minutes
STAY_S = 20         # keep the session open so it counts as a visit
ERROR_BOX = '[data-testid="stException"]'  # Streamlit's red box for a crash


def short_text(locator) -> str:
    try:
        return locator.inner_text(timeout=3_000)[:900]
    except PlaywrightError as exc:
        return f"<could not read text: {exc}>"


def app_frames(page):
    return [f for f in page.frames if FRAME_URL_MARKER in f.url]


def report_page_text(page) -> None:
    print(f"Page text (first 900 chars): {short_text(page.locator('body'))}")
    frames = app_frames(page)
    if frames:
        print(f"App frame text (first 900 chars): {short_text(frames[0].locator('body'))}")
    else:
        print("App frame text: <no app frame found>")


def report_errors(frame) -> None:
    """Log what a visitor sees, and fail if the app shows a crash."""
    print(f"App text: {' '.join(short_text(frame.locator('body')).split())}")
    crashes = frame.locator(ERROR_BOX)
    if crashes.count():
        raise RuntimeError(f"The app shows an error: {short_text(crashes.first)}")


def check_self_test(frame) -> None:
    """Fail if the app says one of its two small models doesn't work."""
    deadline = time.monotonic() + SELF_TEST_WAIT_S
    while time.monotonic() < deadline:
        text = frame.locator("body").inner_text(timeout=3_000)
        if SELF_TEST in text:
            line = next(row for row in text.splitlines() if SELF_TEST in row)
            print(line.strip())
            if SELF_TEST_OK not in line:
                raise RuntimeError(line.strip())
            return
        time.sleep(3)
    raise RuntimeError(f"No self-test result within {SELF_TEST_WAIT_S} s.")


def click_wake_button(page) -> bool:
    for target in [page, *page.frames]:
        button = target.get_by_role("button", name=WAKE_BUTTON)
        try:
            if button.count() and button.first.is_visible():
                print("app was asleep, waking")
                button.first.click()
                return True
        except PlaywrightError:
            pass
    return False


def visit_once(browser) -> None:
    page = browser.new_page()
    try:
        page.goto(APP_URL, wait_until="domcontentloaded", timeout=60_000)
        try:
            page.wait_for_load_state("networkidle", timeout=30_000)
        except PlaywrightTimeoutError:
            print("Network not idle after 30 s; continuing.")

        woke = False
        deadline = time.monotonic() + BOOT_WAIT_S
        while time.monotonic() < deadline:
            if not woke:
                woke = click_wake_button(page)
            # The app used to sit in an iframe ("/~/+/"); it now loads at the
            # top level, so check every frame including the main one.
            for frame in page.frames:
                try:
                    if READY_TEXT in frame.locator("body").inner_text(timeout=1_000):
                        print(f"App loaded ({READY_TEXT!r} visible); staying {STAY_S} s.")
                        time.sleep(STAY_S)
                        report_errors(frame)
                        check_self_test(frame)
                        return
                except PlaywrightError:
                    pass
            time.sleep(2)
        raise RuntimeError(f"App did not show {READY_TEXT!r} within {BOOT_WAIT_S} s.")
    except Exception:
        report_page_text(page)
        raise
    finally:
        page.close()


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True, executable_path=os.environ.get("BROWSER_PATH") or None
        )
        try:
            for attempt in (1, 2):
                try:
                    visit_once(browser)
                    print("App is awake and ready.")
                    return 0
                except Exception as exc:
                    print(f"Visit attempt {attempt} failed: {type(exc).__name__}: {exc}")
            print("Keep-awake failed after two visits.")
            return 1
        finally:
            browser.close()


if __name__ == "__main__":
    sys.exit(main())

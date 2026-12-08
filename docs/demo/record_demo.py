"""Record the demonstration video (demo.webm) and README preview (demo.gif).

    python -m churn.train
    uvicorn churn.api:app --port 8765          # in another terminal
    pip install playwright pillow
    playwright install ffmpeg
    python docs/demo/record_demo.py

Uses the installed Google Chrome. Set DEMO_URL to record a server on another address.
"""
from __future__ import annotations

import io
import os
import shutil
import tempfile
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

URL = os.getenv("DEMO_URL", "http://127.0.0.1:8765")
OUT = Path(__file__).resolve().parent
SIZE = {"width": 1280, "height": 800}


def caption(page: Page, text: str) -> None:
    page.evaluate(
        """text => {
            let box = document.getElementById('demo-caption');
            if (!box) {
                box = document.createElement('div');
                box.id = 'demo-caption';
                box.style.cssText = 'position:fixed;left:50%;bottom:24px;transform:translateX(-50%);z-index:999999;'
                    + 'background:#191919;color:#fff;padding:12px 22px;border-radius:8px;'
                    + 'font:600 18px system-ui,sans-serif;white-space:nowrap';
                document.body.appendChild(box);
            }
            box.textContent = text;
        }""",
        text,
    )


def scroll(page: Page, pixels: int) -> None:
    page.mouse.move(760, 400)
    for _ in range(12):
        page.mouse.wheel(0, pixels / 12)
        page.wait_for_timeout(70)


def main() -> None:
    frames: list[Image.Image] = []

    with tempfile.TemporaryDirectory() as videos, sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        context = browser.new_context(viewport=SIZE, record_video_dir=videos, record_video_size=SIZE)
        page = context.new_page()

        def show(text: str, wait: int = 3000) -> None:
            caption(page, text)
            page.wait_for_timeout(wait)
            image = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
            frames.append(image.resize((960, 600), Image.LANCZOS))

        def open_view(name: str) -> None:
            page.evaluate("window.scrollTo(0, 0)")
            page.locator(f"nav a[data-v={name}]").click()

        page.goto(URL)
        page.locator("#tiles .tile").first.wait_for(timeout=120_000)
        show("Churn monitoring for a subscription business (synthetic data)")

        page.locator("#play").click()
        caption(page, "Replaying 12 weeks in which customer behaviour drifts")
        page.wait_for_timeout(12_000)
        show("Week 12: the original model has degraded and the policy says RETRAIN")
        page.locator("#mode button[data-m=managed]").click()
        show("The policy-managed model was retrained and recovered")
        scroll(page, 480)
        show("Which inputs moved, and how the predictions shifted")

        open_view("predict")
        page.locator("#f button.btn:not(.ghost)").click()
        page.locator("#result .big").wait_for()
        show("Score an at-risk customer through the API")
        page.locator("[data-p=loyal]").click()
        page.locator("#f button.btn:not(.ghost)").click()
        page.locator("#result .pill.low").wait_for()
        show("...and a loyal one")

        open_view("models")
        show("Logistic regression, random forest and XGBoost are close on held-out data", 4000)
        open_view("policy")
        show("Drift alone warns; retraining needs evidence the model got worse", 4000)

        video = page.video
        context.close()
        shutil.copy(video.path(), OUT / "demo.webm")
        browser.close()

    frames[0].save(OUT / "demo.gif", save_all=True, append_images=frames[1:], duration=2500, loop=0, optimize=True)
    for name in ("demo.webm", "demo.gif"):
        print(f"{name}: {(OUT / name).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""驱动本机 Chrome 打开 Gradio 界面，发送一个真实问题并截图。

前置：先运行 python app.py --server-port 7860
用法：python tools/capture_demo.py
"""

from pathlib import Path

from playwright.sync_api import sync_playwright

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "results" / "figures"
URL = "http://127.0.0.1:7861"
QUESTION = "这份心电图提示左心室肥厚，意味着什么？"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(
            viewport={"width": 1500, "height": 1050},
            device_scale_factor=1.5,
            locale="zh-CN",
        )
        page.goto(URL, wait_until="networkidle", timeout=180000)
        page.wait_for_selector("textarea", timeout=120000)
        page.fill("textarea", QUESTION)
        page.get_by_role("button", name="发送").click()

        page.wait_for_timeout(2000)
        page.wait_for_function(
            "() => !document.body.innerText.toLowerCase().includes('processing')",
            timeout=240000,
        )
        page.wait_for_timeout(2000)

        # 展开第一条引用来源，展示英文原文
        try:
            page.locator("details summary").first.click(timeout=5000)
            page.wait_for_timeout(800)
        except Exception:  # noqa: BLE001
            pass

        out = OUT_DIR / "demo_ui.png"
        page.screenshot(path=str(out), full_page=True)
        print(f"[截图] {out}")
        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

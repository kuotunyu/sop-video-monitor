"""Optional UI regression test. Requires Playwright and its Chromium browser."""

import json
import threading
from pathlib import Path

import pytest

from sop_monitor.review import make_server, read_jsonl


def test_late_response_keeps_next_review_and_note(tmp_path: Path) -> None:
    playwright = pytest.importorskip("playwright.sync_api")
    queue = tmp_path / "queue.jsonl"
    decisions = tmp_path / "decisions.jsonl"
    split = tmp_path / "val.csv"
    split.write_text(
        "video_id,subject,recording,view\nS07A04I01M0,S07,S07A04I01,0\n", encoding="utf-8"
    )
    items = [
        {
            "id": k,
            "recording": "S07A04I01",
            "subject": "S07",
            "plate": "A",
            "source": "pred",
            "kind": "order",
            "step": k,
            "step_description": k,
            "start_s": 1,
            "end_s": 2,
            "evidence": {"rule": "demo"},
            "videos": {},
        }
        for k in "ABC"
    ]
    queue.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    server = make_server(queue, decisions, split, tmp_path, port=0, reviewer="test")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with playwright.sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page()
            page.set_default_timeout(5000)
            pending = []

            def hold(route):
                pending.append((route, route.fetch()))

            page.route("**/api/decisions", hold)
            page.goto(f"http://127.0.0.1:{server.server_port}")
            cards = page.locator(".item")
            cards.first.click()
            page.fill("#note", "note A")
            with page.expect_request("**/api/decisions"):
                page.click("[data-d=accept]")
            cards.nth(1).click()
            page.keyboard.press("r")
            page.fill("#note", "draft B")
            assert page.is_disabled("[data-d=accept]")
            ((route, response),) = pending
            route.fulfill(response=response)
            cards.first.locator(".badge.accept").wait_for()
            assert cards.nth(1).locator(".badge").count() == 0
            assert page.inner_text("#title") == "order: B"
            assert page.input_value("#note") == "draft B"
            assert page.is_enabled("[data-d=accept]")
            assert [row["id"] for row in read_jsonl(decisions)] == ["A"]
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()

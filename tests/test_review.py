"""Deviation queue, decision store, range parsing and the local review server."""

from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path

import pytest

from sop_monitor.havid_sop import (
    Step,
    learn_duration_bounds,
    learn_plate_graphs,
    mandatory_steps,
    write_knowledge,
    write_steps,
)
from sop_monitor.review import (
    DecisionStore,
    build_queue,
    describe_step,
    make_handler,
    make_server,
    parse_range,
    read_jsonl,
    review_summary,
    write_queue,
)

ORDER = ["pckbx", "icbck", "ibscb", "sshc1"]
PRIORITY = {"omission": 0, "order": 1, "duration": 2, "unknown": 3}


def _seq(labels: list[str], length: int = 30) -> list[Step]:
    return [Step(label, i * length, (i + 1) * length - 1, "lh") for i, label in enumerate(labels)]


def _sop_run(tmp_path: Path) -> Path:
    train = {f"S{n:02d}A04I01": _seq(ORDER) for n in range(1, 7)}
    plates = {rec: "cylinder" for rec in train}
    graphs_dir = tmp_path / "knowledge"
    write_knowledge(
        graphs_dir,
        learn_plate_graphs(train, plates, min_support=3),
        learn_duration_bounds(train, plates, min_count=5),
        mandatory_steps(train, plates),
        {"granularity": "pt"},
    )
    run = tmp_path / "sop_run"
    run.mkdir()
    s08 = [
        Step("pckbx", 0, 299, "lh"),
        Step("icbck", 300, 329, "lh"),
        Step("sshc1", 330, 359, "lh"),
    ]
    s08.append(Step("pbx", 360, 369, "rh"))  # never seen in train, ibscb omitted, pckbx too long
    val = {"S07A04I01": _seq(["icbck", "pckbx", "ibscb", "sshc1"]), "S08A04I01": s08}
    write_steps(run / "steps_val.csv", {"gt": val, "pred": val}, {r: "cylinder" for r in val})
    (run / "wrong_val.csv").write_text("recording,source,hand,start,end\n", encoding="utf-8")
    (run / "sop_checks.json").write_text(
        json.dumps({"config": {"graphs_dir": graphs_dir.as_posix(), "seed": 0}}), encoding="utf-8"
    )
    return run


def test_describe_step_reads_hrsat_and_sheet_labels() -> None:
    assert (
        describe_step("sshc1dh") == "screw hex screw → cylinder plate hole 1 with hex screwdriver"
    )
    assert describe_step("sshc") == "screw hex screw → cylinder plate hole"
    assert describe_step("rgw") == "rotate worm gear"
    assert describe_step("null") == "pause" and describe_step("zzz") == "zzz"


def test_queue_items_are_deterministic_and_prioritised(tmp_path: Path) -> None:
    run = _sop_run(tmp_path)
    items = build_queue(run, "pred")
    kinds = [i.kind for i in items]
    assert kinds == sorted(kinds, key=PRIORITY.__getitem__)
    assert set(kinds) == {"order", "omission", "duration", "unknown"}
    order = next(i for i in items if i.kind == "order")
    assert order.recording == "S07A04I01" and order.start_frame == 0
    assert order.evidence["missing_predecessors"][0]["step"] == "pckbx"
    omission = next(i for i in items if i.kind == "omission")
    assert omission.step == "ibscb" and omission.start_frame is None
    duration = next(i for i in items if i.kind == "duration")
    assert duration.evidence["kind"] == "too_long"
    assert duration.to_dict()["end_s"] == pytest.approx(20.0)
    assert order.videos == {"side": "S07A04I01M0", "front": "S07A04I01S1", "top": "S07A04I01S2"}
    assert [i.id for i in build_queue(run, "pred")] == [i.id for i in items]
    with pytest.raises(ValueError):
        build_queue(run, "other")
    path = tmp_path / "queue.jsonl"
    write_queue(path, items)
    assert [r["id"] for r in read_jsonl(path)] == [i.id for i in items]


def test_decision_store_latest_wins_and_summary(tmp_path: Path) -> None:
    items = [
        {"id": "a", "kind": "order"},
        {"id": "b", "kind": "order"},
        {"id": "c", "kind": "omission"},
    ]
    store = DecisionStore(tmp_path / "d.jsonl", ["a", "b", "c"])
    store.record("a", "reject", "false alarm")
    store.record("a", "accept", "on second look")
    store.record("b", "reject")
    store.record("c", "skip")
    with pytest.raises(KeyError):
        store.record("x", "accept")
    with pytest.raises(ValueError):
        store.record("a", "maybe")
    latest = store.latest()
    assert latest["a"]["decision"] == "accept" and len(read_jsonl(tmp_path / "d.jsonl")) == 4
    summary = review_summary(items, latest)
    assert summary["order"] == {
        "queued": 2,
        "accepted": 1,
        "rejected": 1,
        "skipped": 0,
        "precision_reviewed": 0.5,
    }
    assert summary["omission"]["precision_reviewed"] is None


def test_parse_range() -> None:
    assert parse_range(None, 100) is None and parse_range("bytes=abc", 100) is None
    assert parse_range("bytes=0-9", 100) == (0, 9)
    assert parse_range("bytes=90-", 100) == (90, 99)
    assert parse_range("bytes=-10", 100) == (90, 99)
    assert parse_range("bytes=50-500", 100) == (50, 99)
    assert parse_range("bytes=200-", 100) is None


def test_server_serves_items_decisions_and_only_split_videos(tmp_path: Path) -> None:
    run = _sop_run(tmp_path)
    queue = tmp_path / "queue.jsonl"
    write_queue(queue, build_queue(run, "pred"))
    rgb = tmp_path / "rgb" / "s07"
    rgb.mkdir(parents=True)
    (rgb / "S07A04I01M0.mp4").write_bytes(bytes(range(256)) * 4)
    (rgb / "S09A04I01M0.mp4").write_bytes(b"not in the split")
    split = tmp_path / "val.csv"
    split.write_text(
        "video_id,subject,recording,view\nS07A04I01M0,S07,S07A04I01,0\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="test"):
        make_server(queue, tmp_path / "d.jsonl", tmp_path / "test.csv", tmp_path / "rgb", port=0)
    server = make_server(
        queue, tmp_path / "d.jsonl", split, tmp_path / "rgb", port=0, reviewer="r1"
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode("utf-8")
        assert "SOP deviation review" in page
        data = json.loads(urllib.request.urlopen(base + "/api/items").read())
        assert len(data["items"]) == len(read_jsonl(queue)) and data["reviewer"] == "r1"
        item_id = data["items"][0]["id"]
        request = urllib.request.Request(
            base + "/api/decisions",
            data=json.dumps({"id": item_id, "decision": "accept", "note": "seen"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        answer = json.loads(urllib.request.urlopen(request).read())
        assert answer["decision"]["reviewer"] == "r1" and answer["decision"]["decision"] == "accept"
        bad = urllib.request.Request(
            base + "/api/decisions", data=b'{"id": "nope", "decision": "accept"}', method="POST"
        )
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(bad)
        assert caught.value.code == 400
        ranged = urllib.request.Request(
            base + "/video/S07A04I01M0.mp4", headers={"Range": "bytes=10-19"}
        )
        response = urllib.request.urlopen(ranged)
        assert response.status == 206 and response.read() == bytes(range(10, 20))
        assert response.headers["Content-Range"] == "bytes 10-19/1024"
        for blocked in ("S09A04I01M0", "..%2F..%2Fsecret"):
            with pytest.raises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(base + f"/video/{blocked}.mp4")
            assert caught.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
    assert read_jsonl(tmp_path / "d.jsonl")[0]["note"] == "seen"


class _BoundedBody(io.RawIOBase):
    """Body of a synthetic POST; an unbounded ``read(-1)`` fails the test instead of blocking."""

    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            raise AssertionError(f"do_POST asked for an unbounded read: rfile.read({size!r})")
        return self._body[: min(size, 4096)]


def _decision_handler(tmp_path: Path) -> tuple[type, DecisionStore]:
    """The real ``do_POST`` of ``make_handler`` over an in-memory socket and a temporary store."""
    items = [{"id": "item0001", "kind": "order"}, {"id": "item0002", "kind": "omission"}]
    store = DecisionStore(tmp_path / "decisions.jsonl", (str(item["id"]) for item in items))
    handler = make_handler(items, store, {}, "<page/>", "r1")

    class Synthetic(handler):  # type: ignore[valid-type,misc]
        def __init__(self, content_length: str | None, body: bytes) -> None:
            self.path = "/api/decisions"
            self.headers = Message()
            if content_length is not None:
                self.headers["Content-Length"] = content_length
            self.rfile = _BoundedBody(body)
            self.wfile = io.BytesIO()
            self.status: int | None = None

        def send_response(self, code: object, message: object = None) -> None:
            self.status = int(code)  # type: ignore[call-overload]

        def send_header(self, keyword: object, value: object) -> None:
            return

        def end_headers(self) -> None:
            return

    return Synthetic, store


def _post(handler: type, content_length: str | None, body: bytes) -> tuple[int | None, dict]:
    request = handler(content_length, body)
    request.do_POST()
    return request.status, json.loads(request.wfile.getvalue())


def test_post_decisions_rejects_malformed_content_length(tmp_path: Path) -> None:
    handler, store = _decision_handler(tmp_path)
    valid = b'{"id": "item0001", "decision": "accept"}'
    for header in ("abc", "12.5", "0x10", "-1", "²"):
        status, answer = _post(handler, header, valid)
        assert (status, "error" in answer) == (400, True), (header, status, answer)
    # digits over the cap stay 413, however many of them there are: never read, never int()-parsed
    for header in ("10001", "9" * 6, "9" * 5000):
        assert _post(handler, header, b"x")[0] == 413, header
    assert _post(handler, None, b"")[0] == 400
    assert _post(handler, "0", b"")[0] == 400
    assert _post(handler, str(len(valid)), valid)[0] == 200
    assert _post(handler, f"  {len(valid)}  ", valid)[0] == 200
    assert [entry["id"] for entry in read_jsonl(store.path)] == ["item0001", "item0001"]


def test_post_decisions_rejects_non_object_json_and_keeps_persisting(tmp_path: Path) -> None:
    handler, store = _decision_handler(tmp_path)
    non_objects = (
        b"[]",
        b'[{"id": "item0001", "decision": "accept"}]',
        b'"item0001"',
        b"3",
        b"1.5",
        b"null",
        b"true",
    )
    for body in non_objects:
        status, answer = _post(handler, str(len(body)), body)
        assert (status, "error" in answer) == (400, True), (body, status, answer)
    for body in (
        b'{"id": "nope", "decision": "accept"}',
        b'{"id": "item0001", "decision": "burn"}',
        b'{"id": "item0001"}',
        b"{}",
        b"<html>",
        b'{"id": "item0001"',
    ):
        assert _post(handler, str(len(body)), body)[0] == 400, body
    assert read_jsonl(store.path) == []
    accept = b'{"id": "item0001", "decision": "accept", "note": "ok"}'
    reject = b'{"id": "item0002", "decision": "reject"}'
    assert _post(handler, str(len(accept)), accept)[0] == 200
    assert _post(handler, str(len(reject)), reject)[0] == 200
    records = read_jsonl(store.path)
    assert [(entry["id"], entry["decision"]) for entry in records] == [
        ("item0001", "accept"),
        ("item0002", "reject"),
    ]
    assert records[0]["note"] == "ok" and records[1]["reviewer"] == "r1"
    assert sorted(store.latest()) == ["item0001", "item0002"]


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\u0085", "\n"])
def test_notes_round_trip_without_splitting_json(tmp_path: Path, separator: str) -> None:
    store = DecisionStore(tmp_path / "d.jsonl", ["a", "b"])
    store.record("a", "accept", f"one{separator}two")
    store.record("b", "reject")
    assert store.latest()["a"]["note"] == f"one{separator}two"
    assert len(store.latest()) == 2


def test_long_note_is_not_silently_truncated(tmp_path: Path) -> None:
    store = DecisionStore(tmp_path / "d.jsonl", ["a"])
    store.record("a", "accept", "x" * 2000)
    with pytest.raises(ValueError, match="2000"):
        store.record("a", "reject", "x" * 2001)
    assert store.latest()["a"]["decision"] == "accept"


def test_review_rejects_duplicate_ids_and_unreadable_history(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        DecisionStore(tmp_path / "d.jsonl", ["a", "a"])
    path = tmp_path / "d.jsonl"
    path.write_text('{"broken":', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        DecisionStore(path, ["a"])
    assert path.read_text(encoding="utf-8") == '{"broken":'

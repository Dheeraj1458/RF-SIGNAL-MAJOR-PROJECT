"""Parallel training-pipeline scheduler: slot limit, FIFO queue, cancel while queued."""

import threading
import time

import pytest

from app.services import dataset_pipeline as dp


@pytest.fixture()
def fake_runs(monkeypatch, client):
    """Replace the real pipeline with a stand-in that blocks until released."""
    from app.db.session import SessionLocal

    started: list[int] = []
    release: dict[int, threading.Event] = {}

    def fake_run_pipeline(run_id: int) -> None:
        started.append(run_id)
        release.setdefault(run_id, threading.Event()).wait(timeout=10)

    monkeypatch.setattr(dp, "run_pipeline", fake_run_pipeline)
    dp._active.clear()
    dp._queue.clear()

    def new_run() -> int:
        with SessionLocal() as db:
            return dp.create_run(db, None, {}).id

    def launch(rid: int) -> str:
        return dp.submit(rid, lambda r: threading.Thread(target=dp.execute, args=(r,), daemon=True).start())

    yield started, release, new_run, launch
    for ev in release.values():
        ev.set()
    client.post("/api/settings/reset")
    dp._active.clear()
    dp._queue.clear()


def _wait(cond, timeout=5.0):
    t = time.time()
    while not cond():
        if time.time() - t > timeout:
            raise AssertionError("condition not met")
        time.sleep(0.02)


def test_limit_one_queues_and_dispatches_in_order(client, fake_runs):
    started, release, new_run, launch = fake_runs
    client.put("/api/settings", json={"max_parallel_runs": 1})
    a, b, c = new_run(), new_run(), new_run()
    assert [launch(a), launch(b), launch(c)] == ["started", "queued", "queued"]
    _wait(lambda: started == [a])
    assert dp.queue_position(b) == 1 and dp.queue_position(c) == 2
    assert client.get(f"/api/pipeline/runs/{c}").json()["queue_position"] == 2
    release.setdefault(a, threading.Event()).set()
    _wait(lambda: started == [a, b])                     # next run starts by itself when a slot frees
    assert dp.queue_position(c) == 1
    release.setdefault(b, threading.Event()).set()
    _wait(lambda: started == [a, b, c])


def test_two_runs_execute_simultaneously(client, fake_runs):
    started, release, new_run, launch = fake_runs
    client.put("/api/settings", json={"max_parallel_runs": 2})
    a, b, c = new_run(), new_run(), new_run()
    assert [launch(a), launch(b), launch(c)] == ["started", "started", "queued"]
    _wait(lambda: sorted(started) == sorted([a, b]))     # both running at the same time
    assert client.get("/api/pipeline/scheduler").json() == {"active": sorted([a, b]), "queued": [c], "max_parallel": 2}


def test_cancel_queued_run(client, fake_runs):
    started, release, new_run, launch = fake_runs
    client.put("/api/settings", json={"max_parallel_runs": 1})
    a, b = new_run(), new_run()
    launch(a)
    launch(b)
    assert client.post(f"/api/pipeline/runs/{b}/cancel").status_code == 200
    r = client.get(f"/api/pipeline/runs/{b}").json()
    assert r["status"] == "cancelled" and r["queue_position"] is None
    release.setdefault(a, threading.Event()).set()
    time.sleep(0.3)
    assert b not in started                               # a cancelled queued run never starts


def test_parallel_limit_setting_bounds(client):
    assert client.put("/api/settings", json={"max_parallel_runs": 0}).status_code == 422
    assert client.put("/api/settings", json={"max_parallel_runs": 5}).status_code == 422
    assert client.get("/api/settings").json()["max_parallel_runs"] == 2


def test_same_dataset_ingestion_is_serialised(monkeypatch):
    """Two runs on one dataset must not ingest it twice at the same time."""
    inside, overlap = [], []

    def fake_ingest(run):
        inside.append(1)
        if len(inside) > 1:
            overlap.append(True)
        time.sleep(0.1)
        inside.pop()
        return {}

    monkeypatch.setattr(dp, "_ingest_or_reuse", fake_ingest)

    class R:
        dataset_id = 4242

    ts = [threading.Thread(target=dp._stage_ingestion, args=(R(),)) for _ in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not overlap

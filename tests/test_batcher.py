"""Micro-batcher behaviour with a fake engine: batching, backpressure, deadlines, isolation."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest

from src.api.batcher import (
    BatcherConfig,
    BatcherHooks,
    DeadlineExceededError,
    MicroBatcher,
    QueueFullError,
)


class FakeEngine:
    def __init__(self, seconds: float = 0.02) -> None:
        self.seconds = seconds
        self.batches: list[list[Any]] = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def decode(self, image_bytes: bytes) -> Any:
        if image_bytes == b"bad":
            raise ValueError("bad image")
        return image_bytes

    def predict_batch(self, images: list[Any], confs: Any = None, ioss: Any = None) -> list[Any]:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.seconds)
        with self._lock:
            self.active -= 1
        self.batches.append(images)
        if b"boom" in images:
            raise RuntimeError("GPU failure")
        return [(im, conf) for im, conf in zip(images, confs, strict=True)]


async def _with_batcher(engine: FakeEngine, config: BatcherConfig, body: Any, hooks: Any = None) -> Any:
    batcher = MicroBatcher(engine, config, hooks)
    await batcher.start()
    try:
        return await body(batcher)
    finally:
        await batcher.stop()


def test_concurrent_requests_share_batches_and_keep_their_own_result() -> None:
    engine = FakeEngine()
    payloads = [f"img{i}".encode() for i in range(12)]

    async def body(b: MicroBatcher) -> list[Any]:
        return await asyncio.gather(*(b.submit(p, i / 100, None) for i, p in enumerate(payloads)))

    results = asyncio.run(_with_batcher(engine, BatcherConfig(max_batch=4), body))
    assert results == [(p, i / 100) for i, p in enumerate(payloads)]
    assert max(map(len, engine.batches)) > 1
    assert all(len(b) <= 4 for b in engine.batches)
    assert engine.max_active == 1  # the GPU never runs two batches at once


def test_single_request_does_not_pay_the_batching_wait() -> None:
    async def body(b: MicroBatcher) -> float:
        t0 = time.perf_counter()
        await b.submit(b"x", None, None)
        return time.perf_counter() - t0

    elapsed = asyncio.run(_with_batcher(FakeEngine(0.0), BatcherConfig(max_wait_ms=1000), body))
    assert elapsed < 0.5


def test_backpressure_rejects_immediately_and_recovers() -> None:
    async def body(b: MicroBatcher) -> tuple[list[Any], Any]:
        burst = await asyncio.gather(
            *(b.submit(b"x", None, None) for _ in range(10)), return_exceptions=True
        )
        return burst, await b.submit(b"later", None, None)

    burst, later = asyncio.run(
        _with_batcher(FakeEngine(), BatcherConfig(max_batch=2, max_pending=4), body)
    )
    assert sum(isinstance(r, QueueFullError) for r in burst) == 6
    assert later == (b"later", None)


def test_deadline_and_abandoned_jobs_are_not_computed() -> None:
    engine = FakeEngine(0.15)

    async def body(b: MicroBatcher) -> list[Any]:
        first = asyncio.create_task(b.submit(b"first", None, None))
        await asyncio.sleep(0.02)
        second = asyncio.create_task(b.submit(b"second", None, None))
        results = await asyncio.gather(first, second, return_exceptions=True)
        await asyncio.sleep(0.2)
        assert b.pending == 0
        return results

    results = asyncio.run(
        _with_batcher(engine, BatcherConfig(max_batch=1, timeout_s=0.1), body)
    )
    assert all(isinstance(r, DeadlineExceededError) for r in results)
    assert engine.batches == [[b"first"]]  # the expired request never reached the GPU


def test_errors_stay_isolated_and_worker_survives() -> None:
    async def body(b: MicroBatcher) -> None:
        with pytest.raises(ValueError, match="bad image"):
            await b.submit(b"bad", None, None)
        with pytest.raises(RuntimeError, match="GPU failure"):
            await b.submit(b"boom", None, None)
        assert await b.submit(b"ok", 0.3, None) == (b"ok", 0.3)
        assert b.pending == 0

    asyncio.run(_with_batcher(FakeEngine(), BatcherConfig(), body))


def test_hooks_report_batches_and_pending() -> None:
    sizes: list[int] = []
    pending: list[int] = []
    hooks = BatcherHooks(on_batch=sizes.append, on_pending=pending.append)

    async def body(b: MicroBatcher) -> None:
        await asyncio.gather(*(b.submit(b"x", None, None) for _ in range(5)))

    asyncio.run(_with_batcher(FakeEngine(), BatcherConfig(max_batch=8), body, hooks))
    assert sum(sizes) == 5
    assert max(pending) == 5 and pending[-1] == 0

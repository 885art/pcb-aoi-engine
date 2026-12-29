"""Async micro-batching queue with backpressure, deadlines and graceful shutdown.

Requests are decoded in a thread pool, collected for at most `max_wait_ms` (or until `max_batch`
images are ready) and sent to the GPU as one batch on a dedicated thread. While that batch runs,
new requests pile up in the queue, so batch size grows with load by itself.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


class QueueFullError(Exception):
    """Admission refused: the service already holds as many requests as it can serve in time."""


class DeadlineExceededError(Exception):
    """The request waited longer than its deadline."""


class BatchEngine(Protocol):
    def decode(self, image_bytes: bytes) -> np.ndarray: ...
    def predict_batch(
        self,
        images_bgr: list[np.ndarray],
        conf_thresholds: list[float | None] | None = None,
        ios_thresholds: list[float | None] | None = None,
    ) -> list[Any]: ...


@dataclass(frozen=True)
class BatcherConfig:
    max_batch: int = 4
    max_wait_ms: float = 4.0
    max_pending: int = 32  # admitted and unfinished requests, including those being decoded
    timeout_s: float = 2.0
    decode_workers: int = 8


@dataclass
class _Job:
    image: np.ndarray
    conf: float | None
    ios: float | None
    enqueued: float
    future: asyncio.Future[Any]


@dataclass
class BatcherHooks:
    """Metric callbacks; the defaults do nothing so the batcher stays independent of Prometheus."""

    on_batch: Callable[[int], None] = field(default=lambda size: None)
    on_queue_wait: Callable[[float], None] = field(default=lambda seconds: None)
    on_pending: Callable[[int], None] = field(default=lambda pending: None)


class MicroBatcher:
    def __init__(
        self, engine: BatchEngine, config: BatcherConfig | None = None, hooks: BatcherHooks | None = None
    ) -> None:
        self.engine = engine
        self.config = config or BatcherConfig()
        self.hooks = hooks or BatcherHooks()
        self.pending = 0
        self._queue: asyncio.Queue[_Job] = asyncio.Queue()
        self._decode_pool = ThreadPoolExecutor(self.config.decode_workers, "decode")
        self._gpu_thread = ThreadPoolExecutor(1, "gpu")  # one GPU: batches never run in parallel
        self._worker: asyncio.Task[None] | None = None

    @property
    def is_full(self) -> bool:
        return self.pending >= self.config.max_pending

    async def start(self) -> None:
        self._worker = asyncio.create_task(self._run(), name="micro-batcher")

    async def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
        while not self._queue.empty():
            job = self._queue.get_nowait()
            if not job.future.done():
                job.future.set_exception(RuntimeError("Service is shutting down."))
        self._decode_pool.shutdown(wait=False, cancel_futures=True)
        self._gpu_thread.shutdown(wait=True)

    async def submit(self, image_bytes: bytes, conf: float | None, ios: float | None) -> Any:
        """Run one request. Raises QueueFullError, DeadlineExceededError or ValueError (bad image)."""
        if self.is_full:
            raise QueueFullError
        self._set_pending(+1)
        try:
            async with asyncio.timeout(self.config.timeout_s):
                loop = asyncio.get_running_loop()
                image = await loop.run_in_executor(self._decode_pool, self.engine.decode, image_bytes)
                job = _Job(image, conf, ios, time.perf_counter(), loop.create_future())
                self._queue.put_nowait(job)
                return await job.future  # a timeout cancels the future, which `_collect` then skips
        except TimeoutError as exc:
            raise DeadlineExceededError from exc
        finally:
            self._set_pending(-1)

    def _set_pending(self, delta: int) -> None:
        self.pending += delta
        self.hooks.on_pending(self.pending)

    async def _collect(self) -> list[_Job]:
        """Block for the first live job, then fill the batch until it is full or the wait is over."""
        batch: list[_Job] = []
        while not batch:
            job = await self._queue.get()
            if not job.future.done():
                batch.append(job)
        close_at = time.perf_counter() + self.config.max_wait_ms / 1000.0
        while len(batch) < self.config.max_batch:
            try:
                job = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                # Nobody else is in flight, so waiting would only add latency
                remaining = close_at - time.perf_counter()
                if remaining <= 0 or self.pending <= len(batch):
                    break
                try:
                    job = await asyncio.wait_for(self._queue.get(), remaining)
                except TimeoutError:
                    break
            if not job.future.done():  # skip requests whose client already gave up
                batch.append(job)
        return batch

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch = await self._collect()
            now = time.perf_counter()
            self.hooks.on_batch(len(batch))
            for job in batch:
                self.hooks.on_queue_wait(now - job.enqueued)
            try:
                results = await loop.run_in_executor(
                    self._gpu_thread,
                    self.engine.predict_batch,
                    [j.image for j in batch],
                    [j.conf for j in batch],
                    [j.ios for j in batch],
                )
            except asyncio.CancelledError:
                for job in batch:
                    if not job.future.done():
                        job.future.set_exception(RuntimeError("Service is shutting down."))
                raise
            except Exception as exc:  # one failed batch must not kill the worker
                for job in batch:
                    if not job.future.done():
                        job.future.set_exception(exc)
                continue
            for job, result in zip(batch, results, strict=True):
                if not job.future.done():
                    job.future.set_result(result)

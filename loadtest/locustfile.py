"""Closed-loop load: every user posts a real Test board, waits for the answer, then posts again.

Run through scripts/run_load_test.py, which sweeps the user count. By hand:
  locust -f loadtest/locustfile.py --headless -u 8 -r 8 -t 15s -H http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

from locust import FastHttpUser, constant, events, task

IMAGE_DIR = Path(os.getenv("LOAD_IMAGES", "data/raw/PCB_DATASET/images"))
RESULT = os.getenv("LOAD_RESULT")
RECORDS: list[tuple[float, float, int]] = []  # (end time, latency ms, HTTP status)


def _payloads(limit: int = 20) -> list[bytes]:
    paths = sorted(p for p in IMAGE_DIR.rglob("*.jpg") if p.stem[:2] in ("11", "12"))
    if not paths:
        raise SystemExit(f"No Test boards under {IMAGE_DIR}")
    return [p.read_bytes() for p in paths[:: max(1, len(paths) // limit)][:limit]]


PAYLOADS = _payloads()


class InspectionStation(FastHttpUser):
    wait_time = constant(0)

    @task
    def predict(self) -> None:
        files = {"file": ("board.jpg", random.choice(PAYLOADS), "image/jpeg")}
        with self.client.post("/predict", files=files, catch_response=True) as resp:
            if resp.status_code == 503:  # deliberate load shedding: obey Retry-After, briefly
                resp.failure("503 queue full")
        if resp.status_code == 503:
            time.sleep(0.05)


@events.request.add_listener
def _record(response_time: float, response: Any = None, **_: Any) -> None:
    # Locust rounds its own percentiles; keep raw samples instead
    status = getattr(response, "status_code", 0) or 0
    RECORDS.append((time.time(), response_time, status))


@events.quitting.add_listener
def _dump(**_: Any) -> None:
    if RESULT:
        Path(RESULT).write_text(json.dumps(RECORDS))

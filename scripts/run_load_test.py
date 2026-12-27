#!/usr/bin/env python3
"""Start the API in one serving mode, sweep Locust users, store QPS and latency percentiles.

  python -m scripts.run_load_test run --mode direct
  python -m scripts.run_load_test run --mode batch
  python -m scripts.run_load_test plot
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.environment import gpu_snapshot

OUT = Path("reports/phase4/load_test")
FP16, FP16_B32 = "models/yolo11s_pcb_tiled_fp16.engine", "models/phase4/fp16_b32.engine"
MODES: dict[str, dict[str, str]] = {
    # Phase 3 behaviour: synchronous inference inside the event loop
    "direct": {"SERVING_MODE": "direct", "MODEL_PATH": FP16},
    # Same engine; only the serving layer changes
    "queue": {"SERVING_MODE": "batch", "MODEL_PATH": FP16},
    # Tiles of several boards share one dynamic-batch execution
    "batch": {"SERVING_MODE": "batch", "MODEL_PATH": FP16_B32},
    "batch_cpp": {"SERVING_MODE": "batch", "MODEL_PATH": FP16_B32, "ENGINE_BACKEND": "cpp"},
}
LABELS = {
    "direct": "Phase 3 direct",
    "queue": "Queue + thread pool",
    "batch": "+ batched engine",
    "batch_cpp": "+ C++ core",
}


def wait_healthy(url: str, proc: subprocess.Popen[bytes], timeout: float = 60) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"API exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1) as resp:
                if resp.status == 200:
                    return
        except OSError:
            time.sleep(0.3)
    raise TimeoutError("API did not become healthy")


def probe_health(url: str) -> float:
    """Latency of /health during load: shows whether inference blocks the event loop."""
    t0 = time.perf_counter()
    urllib.request.urlopen(f"{url}/health", timeout=30).read()
    return (time.perf_counter() - t0) * 1e3


def run_level(url: str, users: int, seconds: int, skip: float = 2.0) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json") as tmp:
        env = {**os.environ, "LOAD_RESULT": tmp.name}
        cmd = [sys.executable, "-m", "locust", "-f", "loadtest/locustfile.py", "--headless"]
        cmd += ["-u", str(users), "-r", str(users), "-t", f"{seconds}s", "-H", url]
        cmd += ["--only-summary", "--exit-code-on-error", "0", "--stop-timeout", "5"]
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(4)
        health = []
        while proc.poll() is None:
            health.append(probe_health(url))
            time.sleep(0.1)
        records = np.array(json.loads(Path(tmp.name).read_text()), dtype=np.float64)
    # Drop the ramp-up, and the tail where users stop one by one
    start = records[:, 0].min() + skip
    end = records[:, 0].min() + seconds - 1.0
    records = records[(records[:, 0] >= start) & (records[:, 0] <= end)]
    ok = records[records[:, 2] == 200, 1]
    return {
        "users": users,
        "qps": round(float(len(ok) / (end - start)), 2),
        **{f"p{q}_ms": round(float(np.percentile(ok, q)), 1) for q in (50, 95, 99)},
        "requests_ok": len(ok),
        "rejected_503": int((records[:, 2] == 503).sum()),
        "timeout_504": int((records[:, 2] == 504).sum()),
        "other_errors": int((~np.isin(records[:, 2], (200, 503, 504))).sum()),
        "health_p95_ms": round(float(np.percentile(health, 95)), 1) if health else None,
    }


def cmd_run(args: argparse.Namespace) -> None:
    url = f"http://127.0.0.1:{args.port}"
    env = {**os.environ, **MODES[args.mode]}
    record: dict[str, Any] = {"mode": args.mode, "env": MODES[args.mode], "environment": gpu_snapshot()}
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api.main:app", "--port", str(args.port)]
        + ["--workers", "1", "--log-level", "warning"],
        env=env,
    )
    try:
        wait_healthy(url, server)
        levels = []
        for users in args.users:
            levels.append(run_level(url, users, args.seconds))
            print(args.mode, levels[-1], flush=True)
        with urllib.request.urlopen(f"{url}/metrics", timeout=5) as resp:
            text = resp.read().decode()
        record["levels"] = levels
        record["mean_batch"] = _mean_batch(text)
    finally:
        server.terminate()
        server.wait(timeout=20)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.mode}{args.suffix}.json").write_text(json.dumps(record, indent=1) + "\n")


def _mean_batch(metrics: str) -> float | None:
    values = dict(ln.rsplit(" ", 1) for ln in metrics.splitlines() if ln and ln[0] != "#")
    count = float(values.get("pcb_aoi_batch_size_count", 0))
    return round(float(values["pcb_aoi_batch_size_sum"]) / count, 2) if count else None


def cmd_plot(_: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip(MODES, ("#257de0", "#f47230", "#00b894", "#f2a600"), strict=True))
    ink, muted = "#191919", "#666666"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted})  # fmt: skip
    data = {m: json.loads((OUT / f"{m}.json").read_text()) for m in MODES if (OUT / f"{m}.json").is_file()}
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), dpi=130)
    panels = (("qps", "Throughput (boards/s)"), ("p50_ms", "Latency p50 (ms, log)"),
              ("p95_ms", "Latency p95 (ms, log)"), ("p99_ms", "Latency p99 (ms, log)"))  # fmt: skip
    top = 1.3 * max(lv["p99_ms"] for rec in data.values() for lv in rec["levels"])
    for ax, (key, title) in zip(axes, panels, strict=True):
        for mode, rec in data.items():
            x = [lv["users"] for lv in rec["levels"]]
            y = [lv[key] for lv in rec["levels"]]
            ax.plot(x, y, color=colors[mode], lw=2, marker="o", ms=6, mec="white", mew=1.2, label=LABELS[mode])
        ax.set_title(title, loc="left", fontsize=11, color=ink, fontweight="bold")
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, [str(v) for v in x])
        ax.set_xlabel("Concurrent users")
        if key == "qps":
            ax.set_ylim(0)
        else:  # latency spans 40 ms to 10 s: log scale, shared by the three panels
            ax.set_yscale("log")
            ax.set_ylim(30, top)
            ax.set_yticks([50, 100, 500, 1000, 5000, 10000], ["50", "100", "500", "1,000", "5,000", "10,000"])
            ax.minorticks_off()
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0.005, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig("assets/phase4_load_test.png")
    print("assets/phase4_load_test.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("run")
    p.add_argument("--mode", choices=tuple(MODES), required=True)
    p.add_argument("--users", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--seconds", type=int, default=12)
    p.add_argument("--suffix", default="", help="Appended to the result file name.")
    p.add_argument("--port", type=int, default=8011)
    p.set_defaults(func=cmd_run)
    sub.add_parser("plot").set_defaults(func=cmd_plot)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Prove that label-free drift signals follow real detection quality, offline and on the live stack.

  python -m scripts.simulate_drift reference   # reference statistics from half of the Test boards
  python -m scripts.simulate_drift offline     # other half: true recall vs drift signals
  python -m scripts.simulate_drift live        # needs: docker compose --profile monitoring up -d
  python -m scripts.simulate_drift plot

The reference and the simulated traffic use disjoint images of the same products, as in a plant
where the reference is recorded when a line is qualified.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.evaluation.dataset import load_split
from src.evaluation.errors import match_image
from src.monitoring.degrade import DEGRADATIONS
from src.monitoring.drift import DriftMonitor, DriftReference, image_quality

REFERENCE = Path("monitoring/drift_reference.json")
OFFLINE = Path("reports/phase4/drift_offline.json")
LIVE = Path("reports/phase4/drift_live.json")
ENGINE = "models/yolo11s_pcb_tiled_fp16.engine"
CONF = 0.25
SIGNALS = ("confidence_psi", "mean_confidence", "detections_ratio", "brightness_ratio", "sharpness_ratio")


def split_halves() -> tuple[list[Path], list[Path], Any]:
    paths, gts = load_split("test")
    return paths[::2], paths[1::2], gts


def jpeg_roundtrip(img: np.ndarray) -> np.ndarray:
    """The live path sends JPEG, so the offline path must see the same compression.

    Quality 100 on purpose: quality 95 alone adds dozens of false alarms (see the "jpeg" case).
    """
    return cv2.imdecode(encode(img), cv2.IMREAD_COLOR)


def encode(img: np.ndarray) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 100])
    assert ok
    return buf


def _infer(engine: Any, images: list[np.ndarray]) -> list[np.ndarray]:
    out = []
    for img in images:
        dets = engine.predict_bgr(img, CONF).detections
        rows = [[d.x1, d.y1, d.x2, d.y2, d.confidence, d.class_id] for d in dets]
        out.append(np.array(rows, dtype=np.float32).reshape(-1, 6))
    return out


def cmd_reference(_: argparse.Namespace) -> None:
    from src.inference.engine import PCBAOIEngine

    paths, _, _ = split_halves()
    images = [jpeg_roundtrip(cv2.imread(str(p))) for p in paths]
    preds = _infer(PCBAOIEngine(model_path=ENGINE), images)
    ref = DriftReference.build([p[:, 4].tolist() for p in preds], [image_quality(im) for im in images])
    ref.save(REFERENCE)
    print(ref)


def _study(kind: str) -> list[dict[str, Any]]:
    """All severities of one degradation, in its own process."""
    from src.inference.engine import PCBAOIEngine

    cv2.setNumThreads(4)
    _, paths, gts = split_halves()
    engine = PCBAOIEngine(model_path=ENGINE)
    clean = [cv2.imread(str(p)) for p in paths]
    reference = DriftReference.load(REFERENCE)
    fn, levels = (None, (0.0,)) if kind == "clean" else DEGRADATIONS[kind]
    rows = []
    for severity in levels:
        monitor = DriftMonitor(reference, window=len(clean), min_images=1)
        tp = fp = total = 0
        snap = None
        for path, original in zip(paths, clean, strict=True):
            img = jpeg_roundtrip(fn(original, severity) if fn else original)
            pred = _infer(engine, [img])[0]
            boxes, cls = gts[path.stem]
            errors = match_image(boxes, cls, pred, CONF)
            tp, fp, total = tp + len(errors.matches), fp + len(errors.fp), total + len(boxes)
            snap = monitor.update(pred[:, 4].tolist(), *image_quality(img))
        assert snap is not None
        rows.append(
            {"kind": kind, "severity": float(severity), "recall": round(tp / total, 4),
             "precision": round(tp / max(tp + fp, 1), 4), "fp": fp,
             **{s: round(getattr(snap, s), 4) for s in SIGNALS}}  # fmt: skip
        )
    return rows


def cmd_offline(_: argparse.Namespace) -> None:
    with multiprocessing.get_context("spawn").Pool(5) as pool:
        rows = [r for part in pool.map(_study, ["clean", *DEGRADATIONS], chunksize=1) for r in part]
    for row in rows:
        print(row)
    num_images = len(split_halves()[1])
    OFFLINE.write_text(json.dumps({"images": num_images, "conf": CONF, "rows": rows}, indent=1) + "\n")


def _get_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read())


def cmd_live(args: argparse.Namespace) -> None:
    import requests

    _, paths, _ = split_halves()
    clean = [cv2.imread(str(p)) for p in paths]
    phases = [("clean", None, 0.0), *((k, DEGRADATIONS[k][0], s) for k, s in
              (("dim_light", 0.55), ("defocus", 1.8), ("noise", 20.0))), ("recovered", None, 0.0)]  # fmt: skip

    def query(expr: str) -> float | None:
        data = _get_json(f"{args.prometheus}/api/v1/query?query={urllib.parse.quote(expr)}")
        result = data["data"]["result"]
        return round(float(result[0]["value"][1]), 4) if result else None

    records = []
    for name, fn, severity in phases:
        with ThreadPoolExecutor(8) as pool:
            payloads = list(
                pool.map(lambda im, f=fn, s=severity: encode(f(im, s) if f else im).tobytes(), clean)
            )
        fired: dict[str, float] = {}
        codes: dict[int, int] = {}
        start = time.time()
        i = 0
        while time.time() - start < args.seconds:
            # About 4 boards/s, a realistic line rate far below saturation
            r = requests.post(f"{args.api}/predict", files={"file": ("b.jpg", payloads[i % len(payloads)])}, timeout=10)
            codes[r.status_code] = codes.get(r.status_code, 0) + 1
            i += 1
            if i % 8 == 0:
                for alert in _get_json(f"{args.prometheus}/api/v1/alerts")["data"]["alerts"]:
                    if alert["state"] == "firing":
                        fired.setdefault(alert["labels"]["alertname"], round(time.time() - start, 1))
            time.sleep(max(0.0, start + i * 0.2 - time.time()))
        time.sleep(6)  # let Prometheus scrape the final window
        firing = sorted(
            a["labels"]["alertname"]
            for a in _get_json(f"{args.prometheus}/api/v1/alerts")["data"]["alerts"]
            if a["state"] == "firing"
        )
        record = {
            "phase": name, "severity": severity, "requests": i, "http": codes,
            "started": start, "ended": time.time(),
            **{s: query(f"pcb_aoi_drift_{s}") for s in SIGNALS},
            "alerts_first_seen_s": fired, "alerts_firing_at_end": firing,
        }  # fmt: skip
        records.append(record)
        print(json.dumps(record), flush=True)
    LIVE.write_text(json.dumps(records, indent=1) + "\n")


def cmd_plot(_: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads(OFFLINE.read_text())["rows"]
    ink, muted = "#191919", "#666666"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted})  # fmt: skip
    titles = {"dim_light": "Dim light (gain)", "defocus": "Defocus (blur sigma, px)", "noise": "Sensor noise (sigma)", "jpeg": "JPEG quality"}
    lines = (("recall", "True recall", "#257de0"), ("precision", "True precision", "#f47230"),
             ("mean_confidence", "Mean confidence (monitored)", "#00b894"))  # fmt: skip
    fig, axes = plt.subplots(2, len(titles), figsize=(18, 7), dpi=130, height_ratios=(1.5, 1), sharex="col")
    psi_top = 1.15 * max(r["confidence_psi"] for r in rows)
    for col, (kind, title) in enumerate(titles.items()):
        sub = [rows[0], *(r for r in rows if r["kind"] == kind)]
        x = range(len(sub))
        top, bottom = axes[0, col], axes[1, col]
        for key, label, color in lines:
            top.plot(x, [r[key] for r in sub], color=color, lw=2, marker="o", ms=6, mec="white", mew=1.2, label=label)
        top.set_ylim(0, 1.05)
        top.set_title(title, loc="left", fontsize=11, fontweight="bold", color=ink)
        bottom.bar(x, [r["confidence_psi"] for r in sub], width=0.5, color="#6a4ce2")
        bottom.axhline(0.25, color=muted, lw=1, ls="--")
        bottom.text(-0.4, 0.25, "alert 0.25", va="bottom", fontsize=8.5, color=muted)
        bottom.set_ylim(0, max(psi_top, 0.3))
        bottom.set_xticks(x, ["clean", *(f"{r['severity']:g}" for r in sub[1:])])
        for ax in (top, bottom):
            ax.grid(axis="y", color="#e6e6e6", lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
    axes[1, 0].set_ylabel("Confidence PSI")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left", ncol=len(lines), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig("assets/phase4_drift.png")
    print("assets/phase4_drift.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(required=True)
    sub.add_parser("reference").set_defaults(func=cmd_reference)
    sub.add_parser("offline").set_defaults(func=cmd_offline)
    p = sub.add_parser("live")
    p.add_argument("--api", default="http://127.0.0.1:8000")
    p.add_argument("--prometheus", default="http://127.0.0.1:9090")
    p.add_argument("--seconds", type=float, default=50)
    p.set_defaults(func=cmd_live)
    sub.add_parser("plot").set_defaults(func=cmd_plot)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

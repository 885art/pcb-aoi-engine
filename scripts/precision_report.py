#!/usr/bin/env python3
"""FP32 / FP16 / INT8 accuracy on the Test boards plus a self-contained HTML failure-case report.

  python -m scripts.precision_report predict --name fp16     # one engine: Val and Test predictions
  python -m scripts.precision_report report                  # tables, confidence intervals, HTML

Two operating points are reported for every engine:
  fixed    conf = 0.25, the Phase 3 setting
  matched  the highest conf that reaches 95% recall on *Val*, then applied to Test unchanged
"""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from scripts.quant_lab import CONF_GRID, OP_CONF, TARGET_RECALL, evaluate, predict_engine
from src.evaluation.dataset import GroundTruth, load_split
from src.evaluation.errors import (
    iou_matrix,
    match_image,
    recall_precision_curve,
    threshold_for_recall,
)
from src.inference.tiling import CLASS_NAMES

ENGINES: dict[str, tuple[str, str]] = {
    "fp32": ("FP32", "models/phase4/fp32.engine"),
    "fp16": ("FP16", "models/yolo11s_pcb_tiled_fp16.engine"),
    "int8_minmax": ("INT8 min-max (Phase 3)", "models/yolo11s_pcb_tiled_int8.engine"),
    "int8_entropy": ("INT8 entropy", "models/phase4/int8_entropy.engine"),
    "int8_mixed": ("INT8 entropy + FP16 head", "models/phase4/int8_mixed.engine"),
    "fp16_b32": ("FP16 dynamic batch (served)", "models/phase4/fp16_b32.engine"),
}
HTML_ENGINES = ("fp32", "fp16", "int8_minmax", "int8_mixed")
PRED_DIR = Path("outputs/phase4/preds")
JSON_OUT = Path("reports/phase4/precision_comparison.json")
HTML_OUT = Path("docs/failure_cases.html")
CROP = 224
Preds = dict[str, np.ndarray]


def cmd_predict(args: argparse.Namespace) -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        _, preds = predict_engine(Path(ENGINES[args.name][1]), split)
        np.savez_compressed(PRED_DIR / f"{args.name}_{split}.npz", **preds)


def load_preds(name: str, split: str) -> Preds:
    with np.load(PRED_DIR / f"{name}_{split}.npz") as data:
        return {k: data[k] for k in data.files}


def counts_per_image(gts: GroundTruth, preds: Preds, conf: float) -> np.ndarray:
    rows = []
    for stem, (boxes, cls) in gts.items():
        e = match_image(boxes, cls, preds[stem], conf)
        rows.append((len(e.matches), len(e.fp), len(boxes)))
    return np.array(rows, dtype=np.float64)


def bootstrap_delta(base: np.ndarray, other: np.ndarray, rounds: int = 5000) -> dict[str, list[float]]:
    """95% CI of (other - base) with images resampled in pairs."""
    idx = np.random.default_rng(0).integers(0, len(base), (rounds, len(base)))

    def rates(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = c[idx].sum(axis=1)
        return s[:, 0] / s[:, 2], s[:, 0] / np.maximum(s[:, 0] + s[:, 1], 1)

    (r0, p0), (r1, p1) = rates(base), rates(other)
    return {
        "recall": [round(float(v), 4) for v in np.percentile(r1 - r0, (2.5, 97.5))],
        "precision": [round(float(v), 4) for v in np.percentile(p1 - p0, (2.5, 97.5))],
    }


# ---------------------------------------------------------------- failure cases


def collect_cases(gts: GroundTruth, preds: dict[str, Preds], conf: float) -> list[dict[str, Any]]:
    """One case per missed GT, and one per false alarm (merged across engines by IoU)."""
    cases: list[dict[str, Any]] = []
    for stem, (boxes, cls) in gts.items():
        errors = {n: match_image(boxes, cls, p[stem], conf) for n, p in preds.items()}
        for j in range(len(boxes)):
            why = {n: f["reason"] for n, e in errors.items() for f in e.fn if f["gt"] == j}
            if why:
                cases.append({"type": "FN", "stem": stem, "box": boxes[j], "cls": int(cls[j]), "why": why})
        groups: list[dict[str, Any]] = []
        for n, e in errors.items():
            for f in e.fp:
                row = preds[n][stem][f["pred"]]
                for g in groups:
                    if g["cls"] == int(row[5]) and iou_matrix(row[None, :4], g["box"][None])[0, 0] > 0.5:
                        g["why"].setdefault(n, f["reason"])
                        break
                else:
                    groups.append({"type": "FP", "stem": stem, "box": row[:4], "cls": int(row[5]),
                                   "why": {n: f["reason"]}})  # fmt: skip
        cases += groups
    return cases


def crop_uri(img: np.ndarray, box: np.ndarray) -> tuple[str, int, int]:
    h, w = img.shape[:2]
    x = int(np.clip((box[0] + box[2]) / 2 - CROP / 2, 0, w - CROP))
    y = int(np.clip((box[1] + box[3]) / 2 - CROP / 2, 0, h - CROP))
    _, buf = cv2.imencode(".jpg", img[y : y + CROP, x : x + CROP], [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode(), x, y


def rect(box: np.ndarray, x: int, y: int, css: str) -> str:
    return (f'<rect class="{css}" x="{box[0] - x:.1f}" y="{box[1] - y:.1f}" '
            f'width="{box[2] - box[0]:.1f}" height="{box[3] - box[1]:.1f}"/>')  # fmt: skip


def panel(name: str, case: dict[str, Any], gts: GroundTruth, preds: Preds, x: int, y: int, idx: int, conf: float) -> str:
    """Same crop for every engine; GT dashed, predictions solid, scores listed below."""
    window = np.array([[x, y, x + CROP, y + CROP]], dtype=np.float32)
    boxes, cls = gts[case["stem"]]
    marks = [rect(b, x, y, "gt") for b in boxes if iou_matrix(b[None], window)[0, 0] > 0]
    notes = []
    rows = preds[case["stem"]]
    near = rows[iou_matrix(rows[:, :4], case["box"][None])[:, 0] > 0.05] if len(rows) else rows
    for r in sorted(near[near[:, 4] >= 0.05], key=lambda r: -r[4])[:3]:
        on = r[4] >= conf
        marks.append(rect(r[:4], x, y, "on" if on else "off"))
        same = [b for b, c in zip(boxes, cls, strict=True) if c == int(r[5])]
        best = iou_matrix(r[None, :4], np.array(same))[0].max() if same else 0.0
        notes.append(f'<li class="{"on" if on else "off"}">{CLASS_NAMES[int(r[5])]} <b>{r[4]:.2f}</b> IoU {best:.2f}</li>')
    why = case["why"].get(name)
    status = f'<span class="bad">✕ {why.replace("_", " ")}</span>' if why else '<span class="ok">✓ correct</span>'
    return (
        f'<figure><svg viewBox="0 0 {CROP} {CROP}" role="img" aria-label="{html.escape(name)} on {case["stem"]}">'
        f'<use href="#c{idx}"/>{"".join(marks)}</svg><figcaption><strong>{ENGINES[name][0]}</strong> {status}'
        f'<ul>{"".join(notes) or "<li class=off>no box ≥ 0.05</li>"}</ul></figcaption></figure>'
    )


def table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def build_html(result: dict[str, Any], gts: GroundTruth, preds: dict[str, Preds], conf: float) -> str:
    paths = {p.stem: p for p in load_split("test")[0]}
    cases = collect_cases(gts, preds, conf)
    # Cases where engines disagree first: they show what quantization changed
    cases.sort(key=lambda c: (c["type"] == "FP", len(c["why"]) == len(preds), c["cls"], c["stem"]))
    defs, cards = [], []
    cache: tuple[str, np.ndarray] | None = None
    order = sorted(range(len(cases)), key=lambda i: cases[i]["stem"])
    uris: dict[int, tuple[str, int, int]] = {}
    for i in order:
        stem = cases[i]["stem"]
        if cache is None or cache[0] != stem:
            cache = (stem, cv2.imread(str(paths[stem]), cv2.IMREAD_COLOR))
        uris[i] = crop_uri(cache[1], cases[i]["box"])
    for i, c in enumerate(cases):
        uri, x, y = uris[i]
        defs.append(f'<image id="c{i}" href="{uri}" width="{CROP}" height="{CROP}"/>')
        side = float(np.sqrt(np.prod(c["box"][2:] - c["box"][:2])))
        panels = "".join(panel(n, c, gts, preds[n], x, y, i, conf) for n in preds)
        cards.append(
            f'<article data-type="{c["type"]}" data-cls="{CLASS_NAMES[c["cls"]]}" data-engines="{" ".join(c["why"])}" '
            f'data-why="{" ".join(sorted(set(c["why"].values())))}">'
            f'<h3>{"Missed" if c["type"] == "FN" else "False alarm"}: {CLASS_NAMES[c["cls"]]} '
            f'<small>{c["stem"]}, {side:.0f} px</small></h3><div class="row">{panels}</div></article>'
        )
    names = list(preds)
    fixed = [[ENGINES[n][0], *(f'{result[n]["test_fixed"]["overall"][k]:.4f}' for k in ("precision", "recall", "map50", "map50_95")),
              result[n]["test_fixed"]["overall"]["fn"], result[n]["test_fixed"]["overall"]["fp"]] for n in names]  # fmt: skip
    matched = [[ENGINES[n][0], f'{m["conf"]:.2f}', f'{m["overall"]["precision"]:.4f}', f'{m["overall"]["recall"]:.4f}',
                m["overall"]["fn"], m["overall"]["fp"]] for n in names if (m := result[n]["test_matched"])]  # fmt: skip
    sizes = [[b, result[names[0]]["test_fixed"]["recall_by_size"][b]["gt"],
              *(f'{result[n]["test_fixed"]["recall_by_size"][b]["recall"]:.3f}' for n in names)]
             for b in result[names[0]]["test_fixed"]["recall_by_size"]]  # fmt: skip

    def options(values: list[str], labels: dict[str, str] | None = None) -> str:
        return "".join(f'<option value="{v}">{(labels or {}).get(v, v.replace("_", " "))}</option>' for v in values)

    reasons = sorted({w for c in cases for w in c["why"].values()})
    labels = {n: ENGINES[n][0] for n in names}
    engine_heads = [labels[n] for n in names]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>PCB AOI failure cases by precision</title>
<style>
:root{{color-scheme:light dark;--bg:#fff;--card:#f6f6f6;--ink:#191919;--mute:#666;--line:#ddd;--bad:#b3261e;--ok:#00701a}}
@media(prefers-color-scheme:dark){{:root{{--bg:#191919;--card:#242424;--ink:#efefef;--mute:#a5a5a5;--line:#3a3a3a;--bad:#ff8a80;--ok:#6fd487}}}}
*{{box-sizing:border-box}}body{{margin:0 auto;max-width:1180px;padding:24px 16px;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}}
h1{{font-size:26px;margin:0 0 8px}}h2{{font-size:18px;margin:28px 0 8px}}h3{{font-size:15px;margin:0 0 8px}}small,p.note{{color:var(--mute);font-weight:400}}
.scroll{{overflow-x:auto}}table{{border-collapse:collapse;font-variant-numeric:tabular-nums}}th,td{{padding:6px 14px 6px 0;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}
.filters{{position:sticky;top:0;background:var(--bg);padding:10px 0;display:flex;flex-wrap:wrap;gap:12px;align-items:center;border-bottom:1px solid var(--line);z-index:1}}select{{font:inherit;padding:4px 6px}}
article{{background:var(--card);border-radius:8px;padding:14px;margin:14px 0;content-visibility:auto;contain-intrinsic-size:auto 380px}}article[hidden]{{display:none}}
.row{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px}}figure{{margin:0;min-width:0}}svg{{width:100%;display:block;border-radius:4px}}
rect{{fill:none;stroke-width:2.5;vector-effect:non-scaling-stroke}}rect.gt{{stroke:#00e5ff;stroke-dasharray:6 4}}rect.on{{stroke:#ff9100}}rect.off{{stroke:#fff;stroke-width:1.5}}
figcaption{{font-size:13px;margin-top:6px}}ul{{margin:4px 0 0;padding:0;list-style:none}}li.off{{color:var(--mute)}}.bad{{color:var(--bad)}}.ok{{color:var(--ok)}}
.key{{display:inline-block;width:22px;height:0;border-top:3px solid;vertical-align:middle;margin:0 4px 0 12px}}
</style></head><body>
<h1>Failure cases by precision</h1>
<p>{len(gts)} unseen Test boards (motherboards 11 and 12), {sum(len(b) for b, _ in gts.values())} defects. A detection counts when class matches and IoU ≥ 0.5.</p>
<h2>Fixed threshold, conf = {conf}</h2>{table(["Engine", "Precision", "Recall", "mAP50", "mAP50-95", "Missed", "False alarms"], fixed)}
<h2>Threshold chosen on Val for {TARGET_RECALL:.0%} recall</h2>{table(["Engine", "conf", "Precision", "Recall", "Missed", "False alarms"], matched)}
<h2>Recall by defect size (square root of box area), conf = {conf}</h2>{table(["Size", "Defects", *engine_heads], sizes)}
<p class="note">The smallest Test defect is 38 px, so no defect is "small" by the COCO definition (&lt; 32 px).</p>
<h2>Cases</h2><p><span class="key" style="border-color:#00b8d4;border-top-style:dashed;margin-left:0"></span>ground truth
<span class="key" style="border-color:#ff9100"></span>prediction at or above {conf}<span class="key" style="border-color:#999"></span>prediction below {conf}</p>
<div class="filters"><label>Type <select id="type"><option value="">all</option><option value="FN">missed</option><option value="FP">false alarm</option></select></label>
<label>Class <select id="cls"><option value="">all</option>{options(list(CLASS_NAMES))}</select></label>
<label>Wrong in <select id="eng"><option value="">any engine</option>{options(names, labels)}</select></label>
<label>Reason <select id="why"><option value="">all</option>{options(reasons)}</select></label><span id="n"></span></div>
<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>{"".join(defs)}</defs></svg>
<main>{"".join(cards)}</main>
<script>
const $=id=>document.getElementById(id),cards=[...document.querySelectorAll('article')];
function apply(){{let n=0;for(const c of cards){{const d=c.dataset;const show=(!$('type').value||d.type===$('type').value)&&(!$('cls').value||d.cls===$('cls').value)
&&(!$('eng').value||d.engines.split(' ').includes($('eng').value))&&(!$('why').value||d.why.split(' ').includes($('why').value));c.hidden=!show;n+=show}}$('n').textContent=n+' of '+cards.length+' cases'}}
for(const id of ['type','cls','eng','why'])$(id).addEventListener('change',apply);apply();
</script></body></html>
"""


def cmd_report(_: argparse.Namespace) -> None:
    _, val_gt = load_split("val")
    _, test_gt = load_split("test")
    names = [n for n in ENGINES if (PRED_DIR / f"{n}_test.npz").is_file()]
    test = {n: load_preds(n, "test") for n in names}
    result: dict[str, Any] = {}
    base_fixed = counts_per_image(test_gt, test["fp16"], OP_CONF)
    base_matched = None
    for n in ["fp16", *(x for x in names if x != "fp16")]:
        val = load_preds(n, "val")
        chosen = threshold_for_recall(recall_precision_curve(val_gt, val, CONF_GRID), TARGET_RECALL)
        rec: dict[str, Any] = {
            "engine": ENGINES[n][1],
            "size_mb": round(Path(ENGINES[n][1]).stat().st_size / 2**20, 2),
            "test_fixed": evaluate(test_gt, test[n], OP_CONF),
            "test_matched": evaluate(test_gt, test[n], chosen[0]) if chosen else None,
            "val_threshold": chosen,
        }
        if chosen:
            matched = counts_per_image(test_gt, test[n], chosen[0])
            base_matched = matched if n == "fp16" else base_matched
        if n != "fp16":
            rec["ci95_vs_fp16_fixed"] = bootstrap_delta(base_fixed, counts_per_image(test_gt, test[n], OP_CONF))
            if chosen and base_matched is not None:
                rec["ci95_vs_fp16_matched"] = bootstrap_delta(base_matched, matched)
        reasons: dict[str, dict[str, int]] = {"fn": {}, "fp": {}}
        for stem, (boxes, cls) in test_gt.items():
            e = match_image(boxes, cls, test[n][stem], OP_CONF)
            for kind, items in (("fn", e.fn), ("fp", e.fp)):
                for f in items:
                    reasons[kind][f["reason"]] = reasons[kind].get(f["reason"], 0) + 1
        rec["reasons_fixed"] = reasons
        result[n] = rec
    JSON_OUT.write_text(json.dumps(result, indent=1) + "\n")
    HTML_OUT.parent.mkdir(exist_ok=True)
    HTML_OUT.write_text(build_html(result, test_gt, {n: test[n] for n in HTML_ENGINES if n in test}, OP_CONF), encoding="utf-8")
    for n in names:
        r = result[n]
        print(n, r["test_fixed"]["overall"], "\n   matched", r["test_matched"] and r["test_matched"]["overall"], r["val_threshold"],
              "\n   CI fixed", r.get("ci95_vs_fp16_fixed"), "CI matched", r.get("ci95_vs_fp16_matched"), "\n  ", r["reasons_fixed"],
              "\n  ", {k: v["recall"] for k, v in r["test_fixed"]["recall_by_size"].items()})  # fmt: skip
    print(HTML_OUT, round(HTML_OUT.stat().st_size / 2**20, 2), "MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("predict")
    p.add_argument("--name", choices=tuple(ENGINES), required=True)
    p.set_defaults(func=cmd_predict)
    sub.add_parser("report").set_defaults(func=cmd_report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# Reproduce every Phase 4 number. Needs the dataset, models/yolo11s_pcb_tiled.{pt,onnx}, the Phase 3
# engines and an idle NVIDIA GPU.
#   scripts/reproduce_phase4.sh            engines, benchmark, precision report, load test, drift
#   scripts/reproduce_phase4.sh --quant    also the 3-seed INT8 study (adds roughly 25 minutes)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=.venv/bin/python

"${PY}" -m pip install -q -r requirements-dev.txt
cpp/build.sh
"${PY}" -m pytest -q

[[ -f models/phase4/yolo11s_pcb_tiled_dyn.onnx ]] || "${PY}" -m scripts.quant_lab onnx
[[ -f models/phase4/entropy256.cache ]] || "${PY}" -m scripts.quant_lab calibrate --algo entropy --size 256

if [[ "${1:-}" == "--quant" ]]; then
    [[ -f models/phase4/minmax256.cache ]] || "${PY}" -m scripts.quant_lab calibrate --algo minmax --size 256
    [[ -f models/phase4/minmax64.cache ]] || "${PY}" -m scripts.quant_lab calibrate --algo minmax --size 64
    # A new timing cache makes old trials incomparable, so seeds are only created once
    for s in 0 1 2; do
        [[ -f "models/phase4/timing_seed${s}.cache" ]] || "${PY}" -m scripts.quant_lab seed --seed "${s}"
    done
    for c in minmax64 minmax256 entropy256; do "${PY}" -m scripts.quant_lab trial --cache "${c}"; done
    pids=()
    for k in 0 1 2 3; do "${PY}" -m scripts.quant_lab sweep --cache entropy256 --shard "${k}/4" & pids+=($!); done
    for pid in "${pids[@]}"; do wait "${pid}"; done
    "${PY}" -m scripts.quant_lab trial --cache entropy256 --modules 22 23
    "${PY}" -m scripts.quant_lab trial --cache entropy256 --modules 16 19 22 23
    "${PY}" -m scripts.quant_lab summary
fi

# Kernels are selected by timing, so final engines are built one at a time
for name in fp16_b32 int8_mixed int8_entropy fp32; do
    [[ -f "models/phase4/${name}.engine" ]] || "${PY}" -m scripts.quant_lab build --name "${name}"
done

"${PY}" -m scripts.bench_cpp_vs_python
"${PY}" -m scripts.bench_cpp_vs_python --repeats 1 --output reports/phase4/latency_fp32_fp16.json \
    --engines models/phase4/fp32.engine models/yolo11s_pcb_tiled_fp16.engine
"${PY}" -m scripts.bench_cpp_vs_python --repeats 1 --output reports/phase4/latency_int8.json \
    --engines models/yolo11s_pcb_tiled_int8.engine models/phase4/int8_mixed.engine

for name in fp32 fp16 int8_minmax int8_entropy int8_mixed fp16_b32; do
    "${PY}" -m scripts.precision_report predict --name "${name}"
done
"${PY}" -m scripts.precision_report report

for mode in direct queue batch batch_cpp; do "${PY}" -m scripts.run_load_test run --mode "${mode}"; done
"${PY}" -m scripts.run_load_test plot

"${PY}" -m scripts.simulate_drift reference
"${PY}" -m scripts.simulate_drift offline
"${PY}" -m scripts.simulate_drift plot
echo "Live alert check: see README section 6.4"

#!/usr/bin/env bash
set -euo pipefail

MODELS_DIR="${MODELS_DIR:-/app/models}"
MODEL_PRECISION="${MODEL_PRECISION:-int8}"
REBUILD_ENGINE="${REBUILD_ENGINE:-0}"
BASE_PT="${MODELS_DIR}/yolo11s_pcb_tiled.pt"
CALIB_YAML="${CALIB_YAML:-/app/data/processed/pcb_calib.yaml}"

if [[ "${MODEL_PRECISION}" == "fp16" || "${MODEL_PRECISION}" == "int8" ]]; then
    TARGET_ENGINE="${MODELS_DIR}/yolo11s_pcb_tiled_${MODEL_PRECISION}.engine"
    NEEDS_BUILD=0

    if [[ "${REBUILD_ENGINE}" == "1" ]]; then
        echo "[ENTRYPOINT] REBUILD_ENGINE=1 requested; rebuilding ${TARGET_ENGINE}..."
        NEEDS_BUILD=1
    elif [[ ! -f "${TARGET_ENGINE}" ]]; then
        echo "[ENTRYPOINT] Target engine not found: ${TARGET_ENGINE}"
        NEEDS_BUILD=1
    else
        # Verify TensorRT engine deserializes cleanly against this container's TRT & GPU
        if ! python3 -c "
import json, struct, sys, tensorrt as trt
raw = open('${TARGET_ENGINE}', 'rb').read()
if len(raw) > 4:
    ml = struct.unpack('<I', raw[:4])[0]
    if 2 <= ml <= min(1048576, len(raw) - 4):
        try:
            json.loads(raw[4:4+ml].decode('utf-8'))
            raw = raw[4+ml:]
        except Exception:
            pass
rt = trt.Runtime(trt.Logger(trt.Logger.ERROR))
eng = rt.deserialize_cuda_engine(raw)
sys.exit(0 if eng is not None else 1)
" ; then
            echo "[ENTRYPOINT] Existing engine failed TensorRT deserialization (version/GPU mismatch)."
            NEEDS_BUILD=1
        else
            echo "[ENTRYPOINT] Verified compatible TensorRT engine: ${TARGET_ENGINE}"
        fi
    fi

    if [[ "${NEEDS_BUILD}" == "1" ]]; then
        if [[ -f "${BASE_PT}" ]]; then
            BUILD_TARGET="${MODEL_PRECISION}"
            if [[ "${BUILD_TARGET}" == "int8" && ! -f "${CALIB_YAML}" ]]; then
                echo "[ENTRYPOINT] WARNING: INT8 calibration YAML (${CALIB_YAML}) not mounted; falling back to FP16 engine build."
                BUILD_TARGET="fp16"
                export MODEL_PRECISION="fp16"
            fi
            echo "[ENTRYPOINT] Building TensorRT (${BUILD_TARGET}) engine inside container from ${BASE_PT}..."
            python3 /app/scripts/export_and_benchmark.py \
                --weights "${BASE_PT}" \
                --calib-data "${CALIB_YAML}" \
                --output-dir "${MODELS_DIR}" \
                --export-only \
                --export-target "${BUILD_TARGET}"
        else
            echo "[ENTRYPOINT] Base weights ${BASE_PT} not found; engine will fall back to available ONNX/TRT model."
        fi
    fi
fi

echo "[ENTRYPOINT] Starting Uvicorn (--workers 1 to keep single CUDA context)..."
exec uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 1

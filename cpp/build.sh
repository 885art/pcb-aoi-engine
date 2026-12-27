#!/usr/bin/env bash
# Build the C++ core. Needs only g++ and the project venv (pip: see requirements-dev.txt).
#   cpp/build.sh             full GPU build
#   cpp/build.sh --cpu-only  parity module only, no CUDA/TensorRT needed
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-${ROOT}/.venv/bin/python}"
BUILD="${ROOT}/cpp/build"
TRT_TAG="v10.16"
TRT_COMMIT="52399f555c2f80cb690a4a558b604e1a5f227e7c"
TRT_SRC="${ROOT}/cpp/third_party/TensorRT"

PATH="$(dirname "$(command -v "${PY}")"):${PATH}"
ARGS=(-S "${ROOT}/cpp" -B "${BUILD}" -G Ninja -DCMAKE_BUILD_TYPE=Release
      -DPython_EXECUTABLE="$(command -v "${PY}")" -Dpybind11_DIR="$("${PY}" -m pybind11 --cmakedir)")

if [[ "${1:-}" == "--cpu-only" ]]; then
    ARGS+=(-DPCB_AOI_CPU_ONLY=ON)
else
    # The pip wheel ships TensorRT libraries without headers; NVIDIA publishes them (Apache-2.0).
    if [[ ! -f "${TRT_SRC}/include/NvInferRuntime.h" ]]; then
        git clone -q -c advice.detachedHead=false --depth 1 --filter=blob:none --sparse \
            -b "${TRT_TAG}" https://github.com/NVIDIA/TensorRT.git "${TRT_SRC}"
        git -C "${TRT_SRC}" sparse-checkout set include
    fi
    if [[ "$(git -C "${TRT_SRC}" rev-parse HEAD)" != "${TRT_COMMIT}" ]]; then
        echo "TensorRT headers are not at the pinned commit ${TRT_COMMIT}" >&2
        exit 1
    fi
    ARGS+=(-DPCB_AOI_CPU_ONLY=OFF -DTRT_INCLUDE_DIR="${TRT_SRC}/include"
           -DSITE_PACKAGES="$("${PY}" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')")
fi

cmake "${ARGS[@]}"
cmake --build "${BUILD}"

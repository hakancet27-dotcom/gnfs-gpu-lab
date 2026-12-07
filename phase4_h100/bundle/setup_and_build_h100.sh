#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKDIR="${WORKDIR:-$HOME/gnfs_phase4}"
REPO_DIR="$WORKDIR/cado-nfs-gpu"
CADO_SIEVE_BUILD="$REPO_DIR/gpu-siever/build/cado-sieve"
CADO_PINNED_COMMIT="b5ca9c4"

export PATH="/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH"
if [ -d /usr/local/cuda/lib64 ]; then
  export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
fi

echo "=== [1/5] Detecting GPU & CUDA Architecture ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found" >&2
  exit 1
fi
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader
DETECTED_SM="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.[:space:]')"
CUDA_ARCH="${CUDA_ARCH:-${DETECTED_SM:-90}}"
JOBS="${JOBS:-$(nproc)}"
echo "Using CUDA_ARCH=sm_${CUDA_ARCH}, JOBS=${JOBS}, WORKDIR=${WORKDIR}"

echo "=== [2/5] Checking Build Dependencies ==="
SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
fi
MISSING_PKGS=()
for cmd in cmake git g++ gcc make python3; do
  command -v "$cmd" >/dev/null 2>&1 || MISSING_PKGS+=("$cmd")
done
for pkg in libgmp-dev libhwloc-dev libecm-dev libmpfr-dev python3-flask bc; do
  if ! dpkg -s "$pkg" >/dev/null 2>&1; then MISSING_PKGS+=("$pkg"); fi
done
if [ "${#MISSING_PKGS[@]}" -gt 0 ]; then
  echo "Installing packages: ${MISSING_PKGS[*]}"
  $SUDO apt-get update -qq
  DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq build-essential cmake git python3 libgmp-dev libhwloc-dev libecm-dev libmpfr-dev python3-flask bc
fi

echo "=== [3/5] Cloning & Patching cado-nfs-gpu ($CADO_PINNED_COMMIT) ==="
mkdir -p "$WORKDIR"
if [ ! -d "$REPO_DIR/.git" ]; then
  git clone https://github.com/cognition-research/cado-nfs-public "$REPO_DIR"
fi
git -C "$REPO_DIR" fetch --all --quiet || true
git -C "$REPO_DIR" checkout -f "$CADO_PINNED_COMMIT"

# Copy our Phase 2 (gpu-ropt) and Phase 3 (glas-gpu-opt) sources without altering stock files
cp "$SCRIPT_DIR/src/sieve_core_gpu_opt.cu" "$REPO_DIR/gpu-siever/src/"
cp "$SCRIPT_DIR/polyselect/"gpu_ropt_* "$REPO_DIR/gpu-siever/polyselect/"
cp "$SCRIPT_DIR/polyselect/ropt_stage2_gpu.cpp" "$REPO_DIR/gpu-siever/polyselect/"
mkdir -p "$WORKDIR/polys" "$WORKDIR/params" "$WORKDIR/results"
cp "$SCRIPT_DIR/polys/"* "$WORKDIR/polys/"
cp "$SCRIPT_DIR/params/"* "$WORKDIR/params/"

echo "=== [4/5] Building CADO-NFS Tree & Stock GPU Targets (sm_${CUDA_ARCH}) ==="
T0="$(date +%s)"
# Configure once via call_cmake.sh, then build needed targets in a single parallel CMake pass
if [ ! -f "$CADO_SIEVE_BUILD/Makefile" ]; then
  rm -rf "$CADO_SIEVE_BUILD"
  NO_PYTHON_CHECK=1 force_build_tree="$CADO_SIEVE_BUILD" make -C "$REPO_DIR" -j "$JOBS" cmake
fi
if ! make -C "$CADO_SIEVE_BUILD" -j "$JOBS" makefb polyselect_ropt las facul utils; then
  echo "Direct CMake pass incomplete, falling back to full cado-sieve build..."
  NO_PYTHON_CHECK=1 force_build_tree="$CADO_SIEVE_BUILD" make -C "$REPO_DIR" -j "$JOBS"
fi

cd "$REPO_DIR/gpu-siever"
make glas-gpu gps1 eprime CUDA_ARCH="$CUDA_ARCH" CADO_BUILD="$CADO_SIEVE_BUILD"

echo "=== [5/5] Building glas-gpu-opt & gpu-ropt (sm_${CUDA_ARCH}) ==="
NVCC="${NVCC:-nvcc}"
CXX="${CXX:-g++}"
CXXFLAGS="${CXXFLAGS:--O3 -std=c++20 -march=native -Wall -Wextra}"
CADO_INCLUDES="-I$REPO_DIR -I$REPO_DIR/utils -I$REPO_DIR/utils/embedded -I$REPO_DIR/sieve -I$CADO_SIEVE_BUILD"

# Build glas-gpu-opt (Opt 3A + Opt 3B)
$NVCC -O3 -std=c++17 -arch=sm_"${CUDA_ARCH}" --extended-lambda -c -o sieve_core_gpu_opt.o src/sieve_core_gpu_opt.cu
if [ -f "$CADO_SIEVE_BUILD/utils/libutils.a" ]; then
  LIBUTILS_LINK="$CADO_SIEVE_BUILD/utils/libutils.a"
else
  LIBUTILS_LINK="-L$CADO_SIEVE_BUILD/utils -lutils -Wl,-rpath,$CADO_SIEVE_BUILD/utils"
fi
$CXX $CXXFLAGS $CADO_INCLUDES -o glas-gpu-opt \
  src/glas.cpp src/sieve_core_cpu.cpp sieve_core_gpu_opt.o \
  "$CADO_SIEVE_BUILD"/sieve/ecm/CMakeFiles/facul.dir/*.o \
  $LIBUTILS_LINK -lgmp -lpthread -fopenmp -lcudart -L/usr/local/cuda/lib64

# Build gpu-ropt (CUDA 1D root sieve + batched alpha & MurphyE)
ROPT_DIR="$CADO_SIEVE_BUILD/polyselect/CMakeFiles/polyselect_ropt.dir"
ROPT_OBJ_LIST=()
for f in "$ROPT_DIR"/*.o; do
  [ "$(basename "$f")" = "ropt_stage2.cpp.o" ] && continue
  ROPT_OBJ_LIST+=("$f")
done

$NVCC -O3 -std=c++17 -arch=sm_"${CUDA_ARCH}" -Ipolyselect -c polyselect/gpu_ropt_sieve.cu -o gpu_ropt_sieve.o
$NVCC -O3 -std=c++17 -arch=sm_"${CUDA_ARCH}" -Ipolyselect -c polyselect/gpu_ropt_murphy.cu -o gpu_ropt_murphy.o
$CXX -O3 -std=c++20 -fopenmp \
  -I"$REPO_DIR" -I"$REPO_DIR/polyselect" -I"$REPO_DIR/utils" -I"$REPO_DIR/utils/embedded" \
  -I"$CADO_SIEVE_BUILD" -I"$REPO_DIR/gpu-siever/polyselect" -I/usr/local/cuda/include \
  -c polyselect/ropt_stage2_gpu.cpp -o ropt_stage2_gpu.o

if [ -f "$CADO_SIEVE_BUILD/polyselect/libpolyselect_common.so" ]; then
  LIBPOLY_COMMON="$CADO_SIEVE_BUILD/polyselect/libpolyselect_common.so"
elif [ -f "$CADO_SIEVE_BUILD/polyselect/libpolyselect_common.a" ]; then
  LIBPOLY_COMMON="$CADO_SIEVE_BUILD/polyselect/libpolyselect_common.a"
else
  LIBPOLY_COMMON="-L$CADO_SIEVE_BUILD/polyselect -lpolyselect_common"
fi

$CXX -O3 -std=c++20 -fopenmp -export-dynamic \
  "${ROPT_OBJ_LIST[@]}" ropt_stage2_gpu.o gpu_ropt_sieve.o gpu_ropt_murphy.o \
  -o gpu-ropt \
  -Wl,-rpath,"$CADO_SIEVE_BUILD/polyselect:$CADO_SIEVE_BUILD/utils:/usr/local/cuda/lib64" \
  "$LIBPOLY_COMMON" $LIBUTILS_LINK -lpthread -lgmp -lm -lhwloc -lcudart -L/usr/local/cuda/lib64

T1="$(date +%s)"
echo "=== BUILD COMPLETE in $((T1 - T0))s ==="
ls -lh "$REPO_DIR/gpu-siever/glas-gpu" "$REPO_DIR/gpu-siever/glas-gpu-opt" "$REPO_DIR/gpu-siever/gpu-ropt" \
  "$REPO_DIR/gpu-siever/gps1" "$REPO_DIR/gpu-siever/eprime" \
  "$CADO_SIEVE_BUILD/sieve/makefb" "$CADO_SIEVE_BUILD/polyselect/polyselect_ropt"

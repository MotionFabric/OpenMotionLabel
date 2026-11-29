#!/usr/bin/env bash
# Build the BTK reference environment: Python 3.10 with BTK 0.4dev built from source, pyCGM2
# 4.4rc2 and ezc3d, to compare OpenMotionLabel's BTK layer with BTK itself (see README.md).
#
#   tools/btk_reference/build_reference_env.sh PREFIX [WORKDIR]
#
# PREFIX   where the conda environment goes (about 1.5 GB; reused when it exists).
# WORKDIR  where the sources are fetched and BTK is built (default: PREFIX-build).
#
# Needs conda (or CONDA=mamba) and git; on macOS, Xcode's command line tools. Tested on macOS
# (Apple Silicon); Linux is untested. This environment is for comparisons only: BTK never
# ships with OpenMotionLabel, and nothing here touches OpenMotionLabel's own environment.
set -euo pipefail

BTKCORE_COMMIT=d4c03aa9e354be16265d0efe0815c09b35abc642   # BTKCore's last commit, 13 Dec 2015
FEEDSTOCK_COMMIT=cca0b3efb0856f48eaac3b559b210d6a2c3d0de6 # conda-forge/btk-feedstock, 23 Apr 2026
PYCGM2_COMMIT=83112a73bf5170f3a2d0b60620af28727fcfee43    # pyCGM2 4.4rc2, 12 Nov 2026

if [ $# -lt 1 ]; then
  sed -n '2,13p' "$0"
  exit 1
fi
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$(dirname "$1")"
PREFIX=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
WORK=${2:-$PREFIX-build}
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)
CONDA=${CONDA:-conda}

echo "== 1. Environment: $PREFIX"
if [ ! -x "$PREFIX/bin/python" ]; then
  "$CONDA" create -y -p "$PREFIX" -c conda-forge --override-channels \
    python=3.10 "numpy>=1.25,<1.26" scipy pandas matplotlib-base scikit-learn lxml \
    beautifulsoup4 pyyaml yamlordereddictloader python-dotenv onnxruntime swig cmake make \
    cxx-compiler
fi
PY="$PREFIX/bin/python"
NUMPY=$("$PY" -c "import numpy; print(numpy.__version__)")
"$PY" -m pip install --disable-pip-version-check -q ezc3d "numpy==$NUMPY" seaborn openpyxl \
  python-docx docxtpl jinja2

echo "== 2. Sources: $WORK"
fetch() {  # fetch URL COMMIT FOLDER [sparse-checkout patterns...]
  url=$1
  commit=$2
  folder=$3
  shift 3
  if [ ! -d "$folder/.git" ]; then
    git clone -q --filter=blob:none --no-checkout "$url" "$folder"
    if [ $# -gt 0 ]; then
      git -C "$folder" sparse-checkout set --no-cone "$@"
    fi
  fi
  git -C "$folder" checkout -q "$commit"
}
fetch https://github.com/Biomechanical-ToolKit/BTKCore.git "$BTKCORE_COMMIT" "$WORK/BTKCore"
fetch https://github.com/conda-forge/btk-feedstock.git "$FEEDSTOCK_COMMIT" "$WORK/btk-feedstock"
fetch https://github.com/pyCGM2/pyCGM2.git "$PYCGM2_COMMIT" "$WORK/pyCGM2" \
  '/*.py' '/*.txt' '/*.cfg' '/README*' '/MANIFEST.in' '/licence' '/pyCGM2/**/*.py' \
  '/pyCGM2/Settings/**' '/Data/normativeData/**' '/Data/intellEventModels/**'

echo "== 3. BTK: conda-forge's Python 3 patch, then patch_btk.py, then CMake"
rm -rf "$WORK/btk-src" "$WORK/btk-build"
cp -R "$WORK/BTKCore" "$WORK/btk-src"
(cd "$WORK/btk-src" && git apply --whitespace=fix --ignore-whitespace --reject \
  "$WORK/btk-feedstock/recipe/0001-Python-3-support.patch")
"$PY" "$HERE/patch_btk.py" "$WORK/btk-src"
case "$(uname -s)" in
  Darwin)
    CC_PATH=$(xcrun --find clang)
    CXX_PATH=$(xcrun --find clang++)
    SYSROOT="-DCMAKE_OSX_SYSROOT=$(xcrun --show-sdk-path)"
    LIBPYTHON="$PREFIX/lib/libpython3.10.dylib"
    JOBS=$(sysctl -n hw.ncpu)
    ;;
  *)
    CC_PATH=${CC:-gcc}
    CXX_PATH=${CXX:-g++}
    SYSROOT=""
    LIBPYTHON="$PREFIX/lib/libpython3.10.so"
    JOBS=$(nproc 2>/dev/null || echo 4)
    ;;
esac
mkdir -p "$WORK/btk-build"
if ! (cd "$WORK/btk-build" && "$PREFIX/bin/cmake" "$WORK/btk-src" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_C_COMPILER="$CC_PATH" -DCMAKE_CXX_COMPILER="$CXX_PATH" $SYSROOT \
  -DCMAKE_CXX_STANDARD=11 -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_CXX_FLAGS="-Wno-c++11-narrowing -Wno-deprecated-declarations -Wno-deprecated-register -w" \
  -DBTK_WRAP_PYTHON=1 -DBUILD_SHARED_LIBS=0 -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_DOCUMENTATION=0 -DBUILD_TESTING=0 \
  -DPYTHON_EXECUTABLE="$PREFIX/bin/python3.10" \
  -DPYTHON_INCLUDE_DIR="$PREFIX/include/python3.10" \
  -DPYTHON_LIBRARY="$LIBPYTHON" \
  -DSWIG_EXECUTABLE="$PREFIX/bin/swig" > "$WORK/btk-configure.log" 2>&1); then
  tail -20 "$WORK/btk-configure.log"
  exit 1
fi
if ! "$PREFIX/bin/cmake" --build "$WORK/btk-build" -j "$JOBS" > "$WORK/btk-make.log" 2>&1; then
  grep -n "error" "$WORK/btk-make.log" | head -20
  exit 1
fi
SITE=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
cp "$WORK/btk-build/bin/btk.py" "$WORK/btk-build/bin/"_btk*.so "$SITE/"
for library in "$WORK/btk-build/bin/"libBTK*.so* "$WORK/btk-build/bin/"libBTK*.dylib; do
  if [ -e "$library" ]; then cp "$library" "$SITE/"; fi  # if CMake switched to shared libraries
done

echo "== 4. pyCGM2 $PYCGM2_COMMIT, with its Data folder next to the package"
"$PY" -m pip install --disable-pip-version-check -q --no-deps --force-reinstall "$WORK/pyCGM2"
mkdir -p "$SITE/Data"
cp -R "$WORK/pyCGM2/Data/normativeData" "$WORK/pyCGM2/Data/intellEventModels" "$SITE/Data/"

echo "== 5. Check"
"$PY" -I -c "import btk, ezc3d, pyCGM2; print('BTK at', btk.__file__); print('pyCGM2', pyCGM2.__version__)" 2>&1 \
  | grep -v "\[ERROR\]"
echo "Ready: use $PY with the scripts in $HERE (README.md)."

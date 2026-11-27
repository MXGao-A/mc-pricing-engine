#!/usr/bin/env bash
# Build the mcengine Python extension in-place (requires g++ >= 9, pybind11, OpenMP).
set -euo pipefail
cd "$(dirname "$0")"
EXT=$(python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
mkdir -p build python
g++ -O3 -march=native -ffast-math -std=c++17 -fPIC -c src/vecmath.cpp -o build/vecmath.o
g++ -O3 -march=native -std=c++17 -fopenmp -fPIC -Wall -Wextra $(python3 -m pybind11 --includes) -Iinclude -c src/bindings.cpp -o build/bindings.o
g++ -shared -fopenmp build/bindings.o build/vecmath.o -o "python/mcengine${EXT}"
echo "built python/mcengine${EXT}"

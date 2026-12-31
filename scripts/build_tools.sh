#!/usr/bin/env bash
# Build the pinned zstd (library + CLI) and our compiled tools into build/.
#
#   scripts/build_tools.sh
#
# Downloads the zstd release tarball, checks it against the SHA-256 recorded here
# (copied from the release's .sha256 file), and builds:
#   build/zstd-1.5.7/lib/libzstd.a   static library (single-threaded)
#   build/bin/zstd                   CLI of the same version
#   build/bin/dtrain                 tools/dtrain.c: COVER/FastCOVER trainer
#   build/bin/dedit                  tools/dedit.c: dictionary content extraction / finalization
#   build/bin/zbench                 tools/zbench.c: per-record speed and memory, preloaded dictionaries
# The Python bindings (zstandard 0.25.0) bundle the same libzstd 1.5.7.
set -euo pipefail

ZSTD_VERSION=1.5.7
ZSTD_SHA256=eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3
URL="https://github.com/facebook/zstd/releases/download/v${ZSTD_VERSION}/zstd-${ZSTD_VERSION}.tar.gz"

cd "$(dirname "$0")/.."
mkdir -p build/bin
tarball="build/zstd-${ZSTD_VERSION}.tar.gz"
if [ ! -f "$tarball" ]; then
    curl -sSfL -o "$tarball.part" "$URL"
    mv "$tarball.part" "$tarball"
fi
echo "${ZSTD_SHA256}  ${tarball}" | sha256sum -c -
src="build/zstd-${ZSTD_VERSION}"
if [ ! -d "$src" ]; then
    tar -xzf "$tarball" -C build
fi
jobs=$(nproc)
make -s -C "$src/lib" -j"$jobs" libzstd.a
make -s -C "$src/programs" -j"$jobs" zstd
cp "$src/programs/zstd" build/bin/zstd
cc -O2 -Wall -Wextra -o build/bin/dtrain tools/dtrain.c \
    -I"$src/lib" -I"$src/lib/dictBuilder" "$src/lib/libzstd.a"
cc -O2 -Wall -Wextra -o build/bin/dedit tools/dedit.c \
    -I"$src/lib" -I"$src/lib/common" -I"$src/lib/compress" -I"$src/lib/dictBuilder" "$src/lib/libzstd.a"
cc -O2 -Wall -Wextra -o build/bin/zbench tools/zbench.c -I"$src/lib" "$src/lib/libzstd.a"
build/bin/zstd --version
echo "built build/bin/dtrain against zstd ${ZSTD_VERSION}"

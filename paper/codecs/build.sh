#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
fsst=build/fsst/fsst-e638d4cf8c26129d73c242a4127b42b975de5b63
pbc=build/pbc/pbc-bac1f86d29624cb585bb4475235d22a28e60ffea
g++ -std=c++17 -O3 -DNONOPT_FSST -I"$fsst" paper/codecs/measure.cpp "$fsst/libfsst.cpp" -o build/bin/measure-fsst
cmake -S "$pbc" -B build/pbc-obj -DCMAKE_BUILD_TYPE=Release -DENABLE_WERROR=OFF \
    -DCMAKE_CXX_FLAGS="-I$PWD/build/pbc-deps/usr/include -I$PWD/build/zstd-1.5.7/lib"
cmake --build build/pbc-obj --target pbc_lib -j2
g++ -std=c++17 -O3 -DUSE_PBC -D_GLIBCXX_USE_CXX11_ABI=0 -I"$pbc/src" -Ibuild/pbc-deps/usr/include paper/codecs/measure.cpp \
    build/pbc-obj/src/libpbc.a build/pbc-obj/src/deps/fse/libpbc_fse.a \
    build/pbc-obj/src/deps/fsst/libpbc_fsst.a build/zstd-1.5.7/lib/libzstd.a \
    build/pbc-deps/usr/lib/x86_64-linux-gnu/libhs.a -lpthread -o build/bin/measure-pbc

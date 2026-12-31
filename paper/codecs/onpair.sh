#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source_dir=build/onpair_cpp/onpair_cpp-f8ecc64fa7786cfa6fc46d46564135ee99a8ba49
dest=build/onpair-compat
mkdir -p "$dest" build/bin
cp -R "$source_dir/include" "$source_dir/src" "$dest/"
# The local C++17 compiler lacks std::countr_zero and Boost 1.81.
# The encoder uses the maps for lookup and insertion, never for iteration.
sed -i -e 's@#include <boost/unordered/unordered_flat_map.hpp>@#include <unordered_map>@' \
    -e 's/boost::unordered_flat_map/std::unordered_map/g' \
    -e 's@#include <bit>@inline int onpair_ctz(unsigned long long x) { return x ? __builtin_ctzll(x) : 64; }@' \
    -e 's/std::countr_zero/onpair_ctz/g' \
    "$dest/include/onpair/encoding/lpm.h" "$dest/src/onpair/encoding/training/trainer.cpp"
g++ -std=c++17 -O3 -I"$dest/include" paper/codecs/onpair.cpp \
    "$dest/src/onpair/encoding/training/trainer.cpp" "$dest/src/onpair/encoding/parsing/parser.cpp" \
    "$dest/src/onpair/core/dictionary_view.cpp" -o build/bin/measure-onpair

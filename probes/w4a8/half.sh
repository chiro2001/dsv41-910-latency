#!/bin/bash
set -eu
cd "$(dirname "$0")"
d=pair_build
mkdir -p "$d"
cp ../../moe/a3_stream{.asc,_binding.cpp,_build.sh} "$d/"
sed -i 's/(m == 15 || m == 36)/(1 <= m \&\& m <= 36)/' "$d/a3_stream_binding.cpp"
bash "$d/a3_stream_build.sh"

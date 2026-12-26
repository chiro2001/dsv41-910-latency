#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 prepare.py
python3 epbuild.py
bash epbuild/a3_build.sh
bash epbuild/a3_build.sh --candidate
bash epbuild/a3_stream_build.sh
bash build/a3_stream_build.sh

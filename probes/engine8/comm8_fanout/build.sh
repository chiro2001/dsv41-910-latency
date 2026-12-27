set -eo pipefail
cd "$(dirname "$0")"
source env.sh
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I. exchange.asc -o tiles.so -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime

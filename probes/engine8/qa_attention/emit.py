"""Expose the same inlined Cube and Vector code as the one-pair attention probe."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention6.emit import emit


def make(work):
    emit(work, 1)
    src = (work / "shortkv.asc").read_text()
    header = (work / "paged_prefix.h").read_text()
    start = src.index("using namespace AscendC;")
    end = src.index("#if defined(LX_PREFIX)")
    body = src[start:end] + header[header.index("namespace {"):header.index(
        "template<int Ratio,int Rotate>\n__global__")]
    # The producer must complete both query halves and update all SWA slots.
    line = "    read(q,gm<B>(query)[t*Heads*H],Heads,H,M);"
    i = body.index(line, body.index("void prefix_cube"))
    (work / "attention_body.h").write_text(body[:i] + "    CrossCoreWaitFlag(10);\n" + body[i:])


if __name__ == "__main__":
    make(Path(sys.argv[1]))

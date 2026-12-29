"""Expose the same inlined Cube and Vector code as the one-pair attention probe."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention6.emit import change, emit


def history(body):
    """Keep the full NZ pitch when two page fragments arrive at different times."""
    start = body.index("void read_pages(")
    end = body.index("template<int Parts,int Page", start)
    copy = change(body[start:end], "int pageStride){", "int pageStride,int pitch=0){")
    copy = change(copy, "width(n)", "(pitch ? pitch : width(n))", 4)
    body = body[:start] + copy + body[end:]
    # The six T6 stores occupy [total - 6,total). Skip a recycled physical
    # page or a three-page live range even when this query only spans two.
    fence = "    CrossCoreWaitFlag(10);"
    body = change(body, fence, """    int early=0;
    const int last=end+4-t;
    if(rows==128 && (end-rows)/128+1==last/128){
        const int page0=gm<int32_t>(ot).GetValue((end-rows)/128);
        const int page1=gm<int32_t>(ot).GetValue(last/128);
        if(page0>=0 && page1>=0 && page0<pages && page1<pages && page0!=page1)early=112;
    }
    if(early)read_pages<128>(win,swa,ot,end-rows,early,pages,windowStride,128);
""" + fence)
    return change(body, "read_pages<128>(win,swa,ot,end-rows,rows,pages,windowStride);",
                  "read_pages<128>(win[early*16],swa,ot,end-rows+early,rows-early,pages,windowStride,width(rows));")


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
    joined = body[:i] + "    CrossCoreWaitFlag(10);\n" + body[i:]
    (work / "attention_body.h").write_text(joined)
    (work / "attention_history.h").write_text(history(joined))


if __name__ == "__main__":
    make(Path(sys.argv[1]))

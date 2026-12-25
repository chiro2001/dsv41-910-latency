"""Prepare a separate probe build, leaving the serving kernels unchanged."""
from pathlib import Path
import shutil

src = Path(__file__).resolve().parents[2] / "moe"
dst = Path("build")
dst.mkdir(exist_ok=True)
for name in ("a3_build.sh", "a3_stream_build.sh", "a3_vector.asc", "a3_nibbles.h", "a3_cube.asc"):
    shutil.copy(src / name, dst / name)

for kind in ("sparse", "stream"):
    name = f"a3_{kind}_binding.cpp"
    data = (src / name).read_text()
    assert "(m == 15 || m == 36)" in data
    data = data.replace("(m == 15 || m == 36)", "(1 <= m && m <= 36)")
    if kind == "sparse":
        data = data.replace("t = m == 15 ? 5 : 6", "t = 1")
    else:
        data = data.replace("k == 5120 && n == 2304", "k == 5120 && n == 4608")
        data = data.replace("k == 1152 && n == 5120", "k == 2304 && n == 5120")
    (dst / name).write_text(data)

text = (src / "a3_stream.asc").read_text()
assert text.count("STREAM_LAUNCH(5120,2304,") == 6
assert text.count("STREAM_LAUNCH(1152,5120,") == 4
text = text.replace("n==2304", "n==4608").replace("k==1152", "k==2304")
text = text.replace("STREAM_LAUNCH(5120,2304,", "STREAM_LAUNCH(5120,4608,")
text = text.replace("STREAM_LAUNCH(1152,5120,", "STREAM_LAUNCH(2304,5120,")
(dst / "a3_stream.asc").write_text(text)

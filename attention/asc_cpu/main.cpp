// CPU validation of the actual cube source using CANN's CPU debugger.
#include <cstdio>
#include <cstdlib>
#include "../woa910.asc"

int main(int argc, char **argv)
{
    if (argc != 5) return 2;
    uint32_t t = std::atoi(argv[1]);
    if (t < 4 || t > 6) return 3;
    auto read = [](const char *name, size_t bytes) {
        auto f = std::fopen(name, "rb");
        auto p = static_cast<uint8_t *>(AscendC::GmAlloc(bytes));
        if (!p || !f || std::fread(p, 1, bytes, f) != bytes) std::exit(4);
        std::fclose(f);
        return p;
    };
    auto x = read(argv[2], t * G * K * 2);
    auto w = read(argv[3], G * K * N * 2);
    auto y = static_cast<uint8_t *>(AscendC::GmAlloc(t * G * N * 2));
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    ICPU_RUN_KF(lx_woa910, 24, x, w, y, t);
    auto f = std::fopen(argv[4], "wb");
    size_t bytes = t * G * N * 2;
    if (!f || std::fwrite(y, 1, bytes, f) != bytes) return 5;
    std::fclose(f);
    AscendC::GmFree(x);
    AscendC::GmFree(w);
    AscendC::GmFree(y);
    return 0;
}

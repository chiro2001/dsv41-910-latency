// Keep custom CANN launches in the same task queue as adjacent torch ops.
#include <string>
#include <cstdint>
#include <exception>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

using WoaLaunch = void (*)(void *, void *, void *, void *, uint32_t);
extern "C" const char *lx_woa_queue(WoaLaunch launch, void *x, void *w, void *y, uint32_t rows)
{
    try {
        auto stream = c10_npu::getCurrentNPUStreamNoWait();
        at_npu::native::OpCommand::RunOpApiV2("lx_woa910", [=]() {
            launch(stream, x, w, y, rows);
            return 0;
        });
        return nullptr;
    } catch (const std::exception &e) {
        static thread_local std::string err;
        err = e.what();
        return err.c_str();
    } catch (...) {
        return "lx_woa_queue unknown exception";
    }
}

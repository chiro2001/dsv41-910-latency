"""Profile 7 representative EP8 R50 launches of the existing graph."""
from pathlib import Path
src=Path("stack.py").read_text()
src=src[:src.index('        invalid=set()')]
src=src[:src.index('        modes=')]+'        modes=[4]\n'+src[src.index('        if layouts:'):]
src+="""
        import torch_npu.profiler as prof
        update(3,'r50')
        for _ in range(5):graphs[4][0].replay()
        stream.synchronize()
        with prof.profile(activities=[prof.ProfilerActivity.NPU],
                          on_trace_ready=prof.tensorboard_trace_handler('eptrace'),
                          experimental_config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level0)):
            for j in range(7):
                update(j,'r50')
                graphs[4][0].replay()
            stream.synchronize()
main(8,0,7,2479,1)
"""
exec(compile(src,'prof_ep.py','exec'))

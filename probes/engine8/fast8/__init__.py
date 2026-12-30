"""Opt-in eight-DIE dummy engine experiment. Install after bitmap910."""
import os


def install():
    from vllm.config import get_current_vllm_config
    from . import route, peer, attention

    cfg = get_current_vllm_config()
    if (not __debug__ or os.getenv('DSV41_FAST8') not in ('on', 'check')
            or os.getenv('DSV41_EP_BITMAP') != 'on' or os.getenv('LX_KERNEL_CORES') != '24'
            or os.getenv('LX_A3_EP_ALLGATHER') != '1' or os.getenv('LX_EP_OVERLAP') != '1'
            or os.getenv('LX_SHARD8') or cfg.load_config.load_format != 'dummy'):
        raise RuntimeError('fast8 requires A3 dummy, eight ranks, overlap and active bitmap')
    route.install()
    peer.install()
    attention.install()
    if os.getenv('DSV41_FAST8_SCHEDULE') in ('index', 'both','grouped','pipeline','gather'):
        from . import fastix
        fastix.install()

    if os.environ.get('DSV41_FAST8_SCHEDULE') in ('pipeline','gather'):
        from . import pipeline
        pipeline.install()

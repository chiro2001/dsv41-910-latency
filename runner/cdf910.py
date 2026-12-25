"""Tune CANN's existing categorical sampler tiles. Same distribution, seed and
noise mapping. FP32 prefix boundaries can move for different block sizes.
"""
import importlib
import os


def install():
    categorical=importlib.import_module('vllm_ascend.ops.triton.sample.categorical_sample')
    resample=importlib.import_module('vllm_ascend.ops.triton.spec_decode.resample')
    total=int(os.getenv('LX_CDF_COARSE','4096'))
    fine=int(os.getenv('LX_CDF_FINE','64'))
    final=int(os.getenv('LX_CDF_FINAL','512'))
    assert total in (2048,4096,8192)
    assert fine in (32,64,128,256,512,1024) and total%fine==0
    assert final in (256,512,1024)
    assert categorical._COARSE_BLOCK_SIZE==8192 and resample._RESAMPLE_BLOCK_SIZE==1024
    categorical._COARSE_BLOCK_SIZE=total
    categorical._FINE_BLOCK_SIZE=fine
    categorical._NUM_FINE_BLOCKS=total//fine
    resample._RESAMPLE_BLOCK_SIZE=final
    print('LX_CDF',total,fine,final,flush=True)

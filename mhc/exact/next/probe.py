"""Identical eager, graph and recurrent bit tests for the new schedule."""
from .. import probe as suite
from . import initialize,launch,fused_mhc

if __name__=='__main__':
    suite.initialize=initialize
    suite.launch=launch
    suite.fused_mhc=fused_mhc
    suite.main()

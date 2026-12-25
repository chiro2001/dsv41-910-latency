"""Run the same bitwise tests against the static kernel."""
from .. import probe as suite
from . import initialize,launch,fused_mhc

if __name__=='__main__':
    suite.initialize=initialize
    suite.launch=launch
    suite.fused_mhc=fused_mhc
    suite.main()

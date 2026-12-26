"""Read 910 A2/A3 product names from host and torch_npu."""
import re
import subprocess


def classify(text):
    a3=re.search(r'(?i)(?:Ascend\s*)?910[_-]?93\d+|(?:NPU|Chip)\s+Name\s*:\s*93\d+|\b(?:Ascend)?910C\w*',text)
    a2=re.search(r'(?i)(?:Ascend\s*)?910[_-]?B\w*|(?:NPU|Chip)\s+Name\s*:\s*B[1-9]',text)
    if a2 and a3:raise ValueError('Mixed card generations. Specify --soc and --devices explicitly.')
    if a3:return 'a3'
    if a2:return 'a2'
    return None


def detect(read=None):
    if read is None:
        def read(cmd):
            return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
    def smi(*args):
        try:return read(['npu-smi','info',*args])
        except (OSError,subprocess.CalledProcessError):return ''
    listing=smi('-l')
    ids=re.findall(r'NPU ID\s*:\s*(\d+)',listing)
    text=smi()+'\n'+smi('-m')
    if not classify(text):
        for i in ids or ['0']:
            text+='\n'+smi('-t','board','-i',i,'-c','0')
    soc=classify(text)
    if not soc:raise ValueError('Cannot distinguish A2/A3. Use --soc a2 or --soc a3 after checking the board.')
    return soc

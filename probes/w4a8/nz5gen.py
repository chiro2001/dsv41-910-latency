"""Specialize the NZ kernels for 5 draft tokens, 3 slots, and 128 experts."""
from pathlib import Path
import re

here = Path(__file__).resolve().parent
dest = here / 'tpbuild'


def edit(s, pairs):
    for needle, replacement in pairs:
        if needle not in s:
            raise ValueError(f'Missing NZ source fragment {needle!r}')
        s = s.replace(needle, replacement)
    return s


def read(key):
    return (dest / f'nz8_{key}.asc').read_text().replace('nz8_', 'nz5_')


def emit(key, s):
    (dest / f'nz5_{key}.asc').write_text(s)


def specialize():
    emit('quant', edit(read('quant'), [
        ('GetBlockIdx()%6', 'GetBlockIdx()%5'), ('GetBlockIdx()/6', 'GetBlockIdx()/5'),
        ('<<<6,', '<<<5,'), ('<<<12,', '<<<10,'), ('<<<24,', '<<<20,')]))
    emit('up', edit(read('up'), [
        ('task<36*cols', 'task<15*cols'), ('>=384', '>=128'), ('(slot/6)', '(slot/3)')]))
    emit('act', edit(read('act'), [
        ('row/6', 'row/3'), ('<<<36,', '<<<15,'), ('out,sm,384)', 'out,sm,128)')]))
    emit('sum', edit(read('sum'), [
        ('H=5120,K=6', 'H=5120,K=3'), ('>=384', '>=128'), ('id%6', 'id%5'), ('id/6', 'id/5'),
        ('{1,24,0,0,0}', '{1,12,0,0,0}'), ('{true,0,2,0}', '{true,0,5,0}'), ('<<<24,', '<<<20,')]))
    for key in ('down', 'pad'):
        if key == 'down':
            s = read('down')
        else:
            s = (here / 'token_down.asc').read_text().replace('tokdown', 'nz5_pad')
            s = s[:s.index('    if(mode/4==4)')] + '}\n'
        # Four AICs per token, each one handles its three top-k slots.
        s = edit(s, [('pid%6', 'pid%5'), ('pid/6', 'pid/5'), ('>=384', '>=128'),
                     ('<<<24,', '<<<20,')])
        body, launch = s.split('#define RUN(')
        body = re.sub(r'\b6\b', '3', body)
        emit(key, body + '#define RUN(' + launch)


if __name__ == '__main__':
    specialize()

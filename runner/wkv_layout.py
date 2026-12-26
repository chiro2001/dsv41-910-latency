"""Plan a TP8 column permutation from observed BF16 reduction orders."""
from collections import defaultdict


def layout(reference, local, width=8):
    """Return pack[rank][local_block] and restore[full_block] in 16-column units."""
    slots = defaultdict(list)
    for i, tag in enumerate(local):
        slots[tag].append(i)
    by_key = defaultdict(list)
    for i, tag in enumerate(reference):
        by_key[tag].append(i)
    if any(len(slots[tag])*width < len(columns) for tag, columns in by_key.items()):
        return None
    # Select one contiguous run of columns from each order class per rank.
    # Unused slots receive block 0. They are never in the restoration table.
    pack = [[0]*len(local) for _ in range(width)]
    restore = [-1]*len(reference)
    start = 0
    for tag, columns in by_key.items():
        q,rem = divmod(len(columns),width)
        at = 0
        for r in range(width):
            rank=(start+r)%width
            for j in range(q+int(r<rem)):
                dest=slots[tag][j]
                source=columns[at]
                pack[rank][dest]=source
                restore[source]=rank*len(local)+dest
                at+=1
        start=(start+rem)%width
    if (min(restore)<0 or len(set(restore))!=len(reference)
            or any(pack[pos//len(local)][pos%len(local)]!=i or local[pos%len(local)]!=reference[i]
                   for i,pos in enumerate(restore))):
        raise RuntimeError('Invalid WKV tile permutation')
    return pack,restore


def stripe_shape(restore, local_blocks, ranks=8):
    """Detect an exact strided transpose, otherwise keep the full index map."""
    if not restore or len(restore)%ranks:
        return None
    per_rank = len(restore)//ranks
    size = next((i for i,k in enumerate(restore[:per_rank]) if k!=i),per_rank)
    if size==0 or per_rank%size:
        return None
    n = per_rank//size
    stride = restore[size*ranks] if n>1 else size
    if stride<size or stride*n>local_blocks:
        return None
    if any(restore[(j*ranks+r)*size+c]!=r*local_blocks+j*stride+c
           for j in range(n) for r in range(ranks) for c in range(size)):
        return None
    return n,stride*16,size*16

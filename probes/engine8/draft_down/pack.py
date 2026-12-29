"""Offline W2 tile packer. The source holds the *physical* signed NZ bytes."""
import torch


def pack_w2(weights):
    """[E, 80, 2304, 32] in NZ order to [E, 20, 36, 256, 32] in L0B order.

    Adjacent nibbles in a byte initially correspond to adjacent N channels.
    After the permutation they correspond to consecutive K positions.
    FP16 arithmetic is exact for the intermediate integers in [-128, 127].
    """
    if (weights.dtype != torch.int8 or not weights.is_contiguous()
            or weights.ndim != 4 or tuple(weights.shape[1:]) != (80, 2304, 32)):
        raise ValueError("Expected contiguous W2 NZ bytes [experts, 80, 2304, 32]")
    result = torch.empty((len(weights), 20, 36, 256, 32), dtype=torch.int8, device=weights.device)
    for i in range(0, len(weights), 4):
        block = weights[i:i+4]
        rows = block.transpose(1, 2).contiguous().view(len(block), 1152, 2, 2560)
        a, b = rows.half().unbind(2)
        ah, bh = (a * 0.0625).floor(), (b * 0.0625).floor()
        lo = a - ah * 16 + (b - ((b + 8) * 0.0625).floor() * 16) * 16
        hi = ah - (ah * 0.0625).floor() * 16 + bh * 16
        pairs = torch.stack((lo, hi), dim=-1).flatten(-2).to(torch.int8)
        cols = pairs.transpose(1, 2).contiguous().view(len(block), 20, 256, 36, 32)
        result[i:i+4].copy_(cols.transpose(2, 3))
    return result

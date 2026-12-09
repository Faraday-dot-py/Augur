"""2D reference simulation (sticking, shattering, gas, star, black hole) used as truth data."""
import torch


def neighbour_pairs(pos, h, alive):
    idx = alive.nonzero(as_tuple=True)[0]
    p = pos[idx]
    cell = torch.floor(p / h).long()
    # a wrapped or aliased key only adds candidates, which the distance test rejects
    key = (cell[:, 0] << 32) + cell[:, 1]
    key, order = torch.sort(key)
    idx, p = idx[order], p[order]
    step = torch.arange(-1, 2, device=pos.device)
    offset = ((step[:, None] << 32) + step[None, :]).flatten()
    query = (key[:, None] + offset).flatten()
    start = torch.searchsorted(key, query)
    count = torch.searchsorted(key, query, right=True) - start
    i = torch.arange(len(key), device=pos.device).repeat_interleave(len(offset)).repeat_interleave(count)
    first = (start - count.cumsum(0) + count).repeat_interleave(count)
    j = first + torch.arange(len(first), device=pos.device)
    keep = (i != j) & (((p[i] - p[j]) ** 2).sum(-1) < h * h)
    return idx[i[keep]], idx[j[keep]]

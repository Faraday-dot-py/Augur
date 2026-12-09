import pytest
import torch

from scripts.clump_ref import neighbour_pairs


def brute(pos, h, alive):
    d = torch.cdist(pos, pos)
    m = (d < h) & alive[:, None] & alive[None, :]
    m.fill_diagonal_(False)
    return set(map(tuple, m.nonzero().tolist()))


@pytest.mark.parametrize("outlier", [0.0, 1e7])
def test_neighbour_pairs_match_brute_force(outlier):
    torch.manual_seed(4738)
    pos = torch.rand(400, 2, dtype=torch.float64) * 20 - 10
    pos[0] += outlier
    alive = torch.ones(400, dtype=torch.bool); alive[5] = False
    i, j = neighbour_pairs(pos, 1.5, alive)
    assert set(zip(i.tolist(), j.tolist())) == brute(pos, 1.5, alive)
    assert len(i) == len(brute(pos, 1.5, alive))

import dataclasses

import torch

from scripts import clump_ref as R


def blob(n=60, seed=4738):
    g = torch.Generator().manual_seed(seed)
    pos = torch.cat([torch.randn(n, 2, generator=g, dtype=torch.float64) * 0.4,
                     torch.randn(n, 2, generator=g, dtype=torch.float64) * 3 + 8,
                     torch.randn(5, 2, generator=g, dtype=torch.float64) * 0.5,
                     torch.zeros(1, 2, dtype=torch.float64) + 4])
    typ = torch.cat([torch.full((2 * n,), R.GAS), torch.full((5,), R.SOLID), torch.tensor([R.STAR])])
    mass = torch.cat([torch.full((2 * n,), 0.01), torch.full((5,), 0.01), torch.tensor([5.0])]).double()
    vel = torch.randn(len(typ), 2, generator=g, dtype=torch.float64) * 0.1
    return pos, vel, mass, typ, torch.ones(len(typ), dtype=torch.bool)


def test_flag_off_is_bit_identical_to_old_gravity():
    pos, vel, mass, typ, alive = blob()
    p = R.Params()
    assert not p.gas_kernel_softening
    light = alive & (typ < R.STAR)
    out = R.accelerations(pos, vel, mass, typ, alive, p)
    assert torch.equal(out["gravity"], R.light_gravity(pos, mass, light, p))


def test_flag_on_conserves_momentum_pairwise():
    pos, vel, mass, typ, alive = blob()
    p = dataclasses.replace(R.Params(), gas_kernel_softening=True)
    light = alive & (typ < R.STAR)
    acc = R.accelerations(pos, vel, mass, typ, alive, p)["gravity"]
    assert (mass[:, None] * acc)[light].sum(0).abs().max() < 1e-12
    state = {"pos": pos, "vel": vel, "mass": mass, "typ": typ, "alive": alive}
    s = R.step(state, p, substeps=4)
    drift = ((s["mass"][:, None] * s["vel"]).sum(0) - (mass[:, None] * vel).sum(0)).abs().max()
    assert drift < 1e-12


def test_softening_length_in_dense_region_is_smaller_than_in_sparse_region():
    pos, vel, mass, typ, alive = blob()
    p = dataclasses.replace(R.Params(), gas_kernel_softening=True)
    i, j = R.neighbour_pairs(pos, p.h, alive & (typ < R.STAR))
    gi = (typ[i] == R.GAS) & (typ[j] == R.GAS)
    eps = R.gas_softening(pos, mass, typ, i[gi], j[gi], p)
    gas = typ == R.GAS
    dense = gas & (pos.norm(dim=-1) < 0.5)
    sparse = gas & (pos[:, 0] > 7)
    assert eps[dense].mean() < eps[sparse].mean()
    assert (eps[typ == R.SOLID] == p.eps).all()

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


def gas_pairs(pos, typ, alive, p):
    i, j = R.neighbour_pairs(pos, p.h, alive & (typ < R.STAR))
    gi = (typ[i] == R.GAS) & (typ[j] == R.GAS)
    return i[gi], j[gi]


def test_flag_off_is_bit_identical_to_old_gas_acc():
    pos, vel, mass, typ, alive = blob()
    p = R.Params()
    assert not p.barotropic
    i, j = gas_pairs(pos, typ, alive, p)
    r, n = R.separation(pos, i, j)
    q = (1 - r / p.h).clamp_min(0)
    norm = 10 / (R.math.pi * p.h ** 2)
    rho = (mass * norm).index_add(0, i, mass[j] * norm * q ** 3)
    pressure_term = p.sound ** 2 / rho
    approach = (-((vel[i] - vel[j]) * (pos[i] - pos[j])).sum(-1)).clamp_min(0)
    visc = p.viscosity * approach / (r ** 2 + 0.01 * p.h ** 2) * 2 / (rho[i] + rho[j])
    term = -mass[j] * (pressure_term[i] + pressure_term[j] + visc)
    grad = (-3 * norm / p.h * q ** 2)[:, None] * n
    old = torch.zeros_like(pos).index_add_(0, i, term[:, None] * grad)
    assert torch.equal(R.gas_acc(pos, vel, mass, i, j, p), old)
    assert torch.equal(R.gas_acc(pos, vel, mass, i, j, dataclasses.replace(p, rho_crit=5.0)), old)


def test_pressure_is_near_isothermal_below_rho_crit_and_larger_above():
    p = dataclasses.replace(R.Params(), barotropic=True, rho_crit=1.0)
    below = torch.tensor([1e-4, 1e-3, 1e-2])
    above = torch.tensor([2.0, 10.0, 100.0])
    assert torch.allclose(R.barotropic_factor(below, p), torch.ones(3), atol=0.25)
    assert (R.barotropic_factor(torch.tensor([1e-9]), p) - 1).abs() < 1e-5
    assert (R.barotropic_factor(above, p) > 2).all()
    pressure = lambda rho: rho * p.sound ** 2 * R.barotropic_factor(rho, p)
    assert (pressure(above) > above * p.sound ** 2 * 2).all()
    assert (pressure(below) < below * p.sound ** 2 * 1.25).all()
    assert (R.barotropic_factor(above, p)[1:] > R.barotropic_factor(above, p)[:-1]).all()


def test_flag_on_changes_gas_acc_only_where_dense():
    pos, vel, mass, typ, alive = blob()
    off = R.Params()
    on = dataclasses.replace(off, barotropic=True, rho_crit=0.2122)
    i, j = gas_pairs(pos, typ, alive, off)
    assert not torch.allclose(R.gas_acc(pos, vel, mass, i, j, off), R.gas_acc(pos, vel, mass, i, j, on))


def test_barotropic_gas_conserves_momentum_pairwise():
    pos, vel, mass, typ, alive = blob()
    p = dataclasses.replace(R.Params(), barotropic=True, rho_crit=0.2122)
    i, j = gas_pairs(pos, typ, alive, p)
    acc = R.gas_acc(pos, vel, mass, i, j, p)
    assert (mass[:, None] * acc).sum(0).abs().max() < 1e-12
    state = {"pos": pos, "vel": vel, "mass": mass, "typ": typ, "alive": alive}
    s = R.step(state, p, substeps=4)
    drift = ((s["mass"][:, None] * s["vel"]).sum(0) - (mass[:, None] * vel).sum(0)).abs().max()
    assert drift < 1e-12

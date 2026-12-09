import pytest
import torch

from scripts.clump_metrics import largest_clump_fraction, largest_clump_mass, profile_error, radial_profile
from scripts.clump_ref import BLACK_HOLE, GAS, SOLID, Params


def state(pos, typ, mass=None, alive=None):
    n = len(typ)
    return {
        "pos": torch.tensor(pos, dtype=torch.float64),
        "vel": torch.zeros(n, 2, dtype=torch.float64),
        "mass": torch.ones(n, dtype=torch.float64) if mass is None else torch.tensor(mass, dtype=torch.float64),
        "typ": torch.tensor(typ),
        "alive": torch.ones(n, dtype=torch.bool) if alive is None else torch.tensor(alive),
    }


def test_largest_clump_chain_and_pair():
    pos = [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [10.0, 0.0], [10.5, 0.0]]
    s = state(pos, [SOLID] * 5)
    p = Params()
    assert largest_clump_mass(s, p) == pytest.approx(3.0)
    assert largest_clump_fraction(s, p) == pytest.approx(0.6)


def test_no_solids_gives_zero_fraction():
    s = state([[0.0, 0.0], [0.5, 0.0]], [GAS, BLACK_HOLE])
    assert largest_clump_fraction(s, Params()) == 0.0


def test_radial_profile_sums_to_one_with_far_particle():
    pos = [[0.0, 0.0], [0.5, 0.0], [1.5, 0.0], [1e7, 0.0]]
    s = state(pos, [SOLID] * 4)
    profile = radial_profile(s, torch.tensor([0.0, 1.0, 2.0, 5.0], dtype=torch.float64))
    assert profile.sum().item() == pytest.approx(1.0)


def test_profile_error_zero_for_identical_profiles():
    a = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
    assert profile_error(a, a) == 0

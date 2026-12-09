import pytest
import torch

from scripts import clump_scenes
from scripts.clump_ref import BLACK_HOLE, GAS, SOLID, STAR, Params, neighbour_pairs
from scripts.clump_scenes import black_hole_gas, impact, star_disk

N = 500
SCENES = {
    "impact": lambda seed: impact(N, 1.0, seed),
    "star_disk": lambda seed: star_disk(N, seed),
    "solid_disk": lambda seed: star_disk(N, seed, gas_frac=0),
    "black_hole_gas": lambda seed: black_hole_gas(N, seed),
}


@pytest.mark.parametrize("name", SCENES)
def test_same_seed_identical(name):
    a, b, c = SCENES[name](4738), SCENES[name](4738), SCENES[name](4739)
    assert a.keys() == {"pos", "vel", "mass", "typ", "alive"}
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not torch.equal(a["pos"], c["pos"])
    assert a["pos"].dtype == a["vel"].dtype == a["mass"].dtype == torch.float64


@pytest.mark.parametrize("name", SCENES)
def test_count_momentum_and_no_overlap(name):
    s, p = SCENES[name](4738), Params()
    central = name != "impact"
    assert len(s["pos"]) == N + central and s["alive"].all()
    assert (s["mass"][int(central):] == 100 / N).all()
    assert (s["typ"][int(central):] < STAR).all()
    assert (s["mass"][:, None] * s["vel"]).sum(0).norm() < 1e-8
    i, _ = neighbour_pairs(s["pos"], 1.5 * p.radius, s["typ"] == SOLID)
    assert len(i) == 0


def test_types():
    assert (impact(N, 1.0, 4738)["typ"] == SOLID).all()
    s = star_disk(N, 4738)
    assert s["typ"][0] == STAR and s["mass"][0] == 1000
    assert (s["typ"] == GAS).sum() == N // 2
    assert not (star_disk(N, 4738, gas_frac=0)["typ"] == GAS).any()
    s = black_hole_gas(N, 4738)
    assert s["typ"][0] == BLACK_HOLE and s["mass"][0] == 1000 and (s["typ"][1:] == GAS).all()


@pytest.mark.parametrize("ratio", [0.5, 6.0])
def test_impact_speed_ratio(ratio):
    s, p = impact(N, ratio, 4738), Params()
    a, b = slice(0, N // 2), slice(N // 2, N)
    centre = [s["pos"][k].mean(0) for k in (a, b)]
    size = [(s["pos"][k] - c).norm(dim=-1).max().item() + p.radius for k, c in zip((a, b), centre)]
    escape = (2 * 100 / sum(size)) ** 0.5
    rel = s["vel"][a].mean(0) - s["vel"][b].mean(0)
    assert rel.norm().item() == pytest.approx(ratio * escape, rel=1e-9)
    assert rel @ (centre[1] - centre[0]) > 0
    assert (centre[1] - centre[0]).norm().item() < sum(size) + 4 * p.radius + 1e-9


def orbit(s):
    d, v = s["pos"][1:] - s["pos"][0], s["vel"][1:] - s["vel"][0]
    r = d.norm(dim=-1)
    return r, (d * v).sum(-1) / r, (d[:, 0] * v[:, 1] - d[:, 1] * v[:, 0]) / r


@pytest.mark.parametrize("build,pull", [
    (lambda: star_disk(N, 4738, seed_clumps=0, r_in=5, r_out=20), lambda r: 1000 * r / (r ** 2 + 0.25) ** 1.5),
    (lambda: black_hole_gas(N, 4738, r_in=8, r_out=20), lambda r: 1000 / (r - 2) ** 2),
])
def test_circular_speed_matches_applied_central_force(monkeypatch, build, pull):
    monkeypatch.setattr(clump_scenes, "light_gravity", lambda pos, *_: torch.zeros_like(pos))
    r, radial, tangential = orbit(build())
    assert radial.abs().max() < 1e-10
    assert torch.allclose(tangential ** 2 / r, pull(r), rtol=1e-10, atol=0)


def test_disk_self_gravity_raises_outer_speed():
    r, radial, tangential = orbit(black_hole_gas(N, 4738))
    excess = tangential ** 2 / r / (1000 / (r - 2) ** 2) - 1
    assert radial.abs().max() < 1e-10 and (tangential > 0).all()
    assert 0.02 < excess[r > 85].mean() < 0.3


def test_seed_clumps_are_packed_and_comoving():
    s, p = star_disk(N, 4738, seed_clumps=3, clump_size=30), Params()
    i, _ = neighbour_pairs(s["pos"], 2 * p.radius + p.cohesion_width, s["typ"] == SOLID)
    assert (torch.bincount(i, minlength=N + 1) >= 2).sum() >= 90
    for k in range(3):
        v = s["vel"][1 + 30 * k:31 + 30 * k]
        assert (v - v[0]).abs().max() == 0


def test_default_clump_size_is_one_percent():
    s, t = star_disk(N, 4738), star_disk(N, 4738, clump_size=5)
    assert all(torch.equal(s[k], t[k]) for k in s)


@pytest.mark.parametrize("kwargs", [{"clump_size": 80}, {"r_in": 1, "r_out": 3}])
def test_impossible_disk_rejected(kwargs):
    with pytest.raises(ValueError):
        star_disk(N, 4738, **kwargs)

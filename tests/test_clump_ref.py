import math

import pytest
import torch

from scripts.clump_ref import Params, accelerations, neighbour_pairs, step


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


KEYS = {"gravity", "central", "contact", "gas", "drag"}


def scene(pos, vel, typ, mass):
    return (torch.tensor(pos, dtype=torch.float64), torch.tensor(vel, dtype=torch.float64),
            torch.tensor(mass, dtype=torch.float64), torch.tensor(typ), torch.ones(len(typ), dtype=torch.bool))


def pair(r, typ, vel=((0.0, 0.0), (0.0, 0.0)), mass=(1.0, 1.0)):
    return scene([[0.0, 0.0], [r, 0.0]], [list(v) for v in vel], list(typ), list(mass))


def forces(s, p=None):
    return accelerations(*s, p or Params(eps=0.5))


def test_momentum_conserved():
    gen = torch.Generator().manual_seed(4738)
    n = 300
    pos = torch.rand(n, 2, generator=gen, dtype=torch.float64) * 8
    vel = torch.randn(n, 2, generator=gen, dtype=torch.float64)
    typ = torch.randint(0, 2, (n,), generator=gen)
    typ[:4] = torch.tensor([2, 3, 2, 3])
    mass = torch.where(typ >= 2, 1000.0, 100.0 / n).double()
    alive = torch.rand(n, generator=gen) > 0.1
    alive[:4] = True
    a = accelerations(pos, vel, mass, typ, alive, Params())
    assert set(a) == KEYS
    for key, acc in a.items():
        force = mass[:, None] * acc
        assert force.abs().sum() > 0, key
        assert force.sum(0).abs().max() <= 1e-8 * force.abs().sum(), key
        assert (acc[~alive] == 0).all(), key


def test_coincident_particles_finite():
    s = scene([[1.0, 1.0]] * 6, [[float(i), 0.0] for i in range(6)], [0, 0, 1, 1, 2, 3],
              [1.0, 1.0, 1.0, 1.0, 1000.0, 1000.0])
    for key, acc in forces(s).items():
        assert torch.isfinite(acc).all(), key


def test_cohesion_attracts_then_breaks():
    near = forces(pair(0.55, (0, 0)))["contact"]
    assert near[0, 0] > 0 and near[1, 0] < 0
    assert near[0, 0].item() == pytest.approx(20.0)
    assert forces(pair(0.65, (0, 0)))["contact"].abs().max() < 1e-9


def test_overlap_repels():
    a = forces(pair(0.4, (0, 0)))["contact"]
    assert a[0, 0].item() == pytest.approx(-200.0) and a[1, 0].item() == pytest.approx(200.0)


def test_central_separated():
    assert (forces(pair(1.0, (0, 1)))["central"] == 0).all()
    a = forces(pair(1.0, (2, 0), mass=(1000.0, 1.0)))
    assert (a["gravity"] == 0).all()
    assert a["central"][1, 0].item() == pytest.approx(-1000.0 / 1.25 ** 1.5)
    assert a["central"][0, 0].item() == pytest.approx(1.0 / 1.25 ** 1.5)


def test_black_hole_law():
    for r, denom in ((7.0, 5.0), (1.0, 2.0)):
        a = forces(pair(r, (3, 0), mass=(1000.0, 1.0)))["central"]
        assert a[1, 0].item() == pytest.approx(-1000.0 / denom ** 2)
        assert a[0, 0].item() == pytest.approx(1.0 / denom ** 2)


def test_gas_pushes_apart():
    a = forces(pair(0.5, (1, 1)))
    assert a["gas"][0, 0] < 0 and a["gas"][1, 0] > 0
    assert (a["contact"] == 0).all() and (a["drag"] == 0).all()


def test_drag_opposes_approach():
    a = forces(pair(0.75, (1, 0), vel=((2.0, 0.0), (0.0, 0.0)), mass=(0.5, 0.5)))["drag"]
    assert a[0].tolist() == pytest.approx([-0.25, 0.0])
    assert a[1].tolist() == pytest.approx([0.25, 0.0])


def test_light_gravity_unequal_masses():
    a = forces(pair(2.0, (0, 1), mass=(3.0, 5.0)))["gravity"]
    assert a[0, 0].item() == pytest.approx(5.0 * 2.0 / 4.25 ** 1.5)
    assert a[1, 0].item() == pytest.approx(-3.0 * 2.0 / 4.25 ** 1.5)


@pytest.mark.parametrize("r, speed, expected", [
    (0.4, 3.0, -200.0 - 30.0),
    (0.4, -3.0, -200.0 + 30.0),
    (0.55, 3.0, 20.0 - 30.0),
    (0.55, -3.0, 20.0 + 30.0),
])
def test_contact_damping(r, speed, expected):
    a = forces(pair(r, (0, 0), vel=((speed, 0.0), (0.0, 0.0))))["contact"]
    assert a[0, 0].item() == pytest.approx(expected)
    assert a[1, 0].item() == pytest.approx(-expected)


@pytest.mark.parametrize("speed", [0.0, 2.0, -2.0])
def test_gas_pressure_and_viscosity(speed):
    r, h, m, sound, viscosity = 0.5, 1.5, 0.4, 2.0, 3.0
    a = forces(pair(r, (1, 1), vel=((speed, 0.0), (0.0, 0.0)), mass=(m, m)),
               Params(sound=sound, viscosity=viscosity))["gas"]
    norm = 10 / (math.pi * h ** 2)
    rho = m * norm * (1 + (1 - r / h) ** 3)
    visc = viscosity * max(0.0, speed * r) / (r ** 2 + 0.01 * h ** 2) / rho
    slope = 3 * norm / h * (1 - r / h) ** 2
    expected = -m * (2 * sound ** 2 / rho + visc) * slope
    assert a[0, 0].item() == pytest.approx(expected)
    assert a[1, 0].item() == pytest.approx(-expected)


def test_central_central_counted_once():
    a = forces(pair(7.0, (2, 3), mass=(1000.0, 500.0)))["central"]
    assert a[0, 0].item() == pytest.approx(500.0 / 25.0)
    assert a[1, 0].item() == pytest.approx(-1000.0 / 25.0)


@pytest.mark.parametrize("kind", [0, 1, 2, 3])
def test_single_type_scene(kind):
    for acc in forces(pair(0.5, (kind, kind))).values():
        assert torch.isfinite(acc).all()


def test_nothing_alive():
    s = pair(0.5, (0, 1))
    s[4][:] = False
    for acc in forces(s).values():
        assert (acc == 0).all()


def state(s):
    return dict(zip(("pos", "vel", "mass", "typ", "alive"), s))


def momentum(s):
    return (s["mass"][:, None] * s["vel"]).sum(0)


def test_two_captures_same_step():
    s = state(scene([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]], [[0.0, 0.0], [1.0, 2.0], [-3.0, 0.5]], [3, 0, 1],
                    [100.0, 1.0, 1.0]))
    out = step(s, Params())
    assert out["mass"].tolist() == [102.0, 0.0, 0.0]
    assert out["alive"].tolist() == [True, False, False]
    assert (momentum(out) - momentum(s)).abs().max() < 1e-9
    assert s["alive"].all() and s["mass"].tolist() == [100.0, 1.0, 1.0]


def test_capture_moves_hole_to_centre_of_mass():
    s = state(scene([[0.0, 0.0], [3.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]], [3, 0], [3.0, 1.0]))
    out = step(s, Params(), dt=1e-6, substeps=1)
    assert out["pos"][0].tolist() == pytest.approx([0.75, 0.0])


def test_particle_between_two_holes_captured_once():
    s = state(scene([[0.0, 0.0], [8.0, 0.0], [3.0, 0.0]], [[0.0, 0.0]] * 3, [3, 3, 0], [100.0, 100.0, 1.0]))
    out = step(s, Params(), dt=1e-6, substeps=1)
    assert out["mass"].tolist() == [101.0, 100.0, 0.0]


def test_momentum_drift_without_central_body():
    gen = torch.Generator().manual_seed(4738)
    n = 200
    s = state((torch.rand(n, 2, generator=gen, dtype=torch.float64) * 8,
               torch.randn(n, 2, generator=gen, dtype=torch.float64),
               torch.full((n,), 100.0 / n, dtype=torch.float64), torch.zeros(n, dtype=torch.long),
               torch.ones(n, dtype=torch.bool)))
    start = momentum(s)
    scale = (s["mass"] * s["vel"].norm(dim=-1)).sum()
    for _ in range(100):
        s = step(s, Params())
    assert (momentum(s) - start).norm() < 1e-4 * scale


def test_kepler_orbit_closes():
    p = Params()
    r, m = 80.0, 1000.0
    omega = math.sqrt((m + 0.01) / (r ** 2 + p.eps ** 2) ** 1.5)
    s = state(scene([[0.0, 0.0], [r, 0.0]], [[0.0, -omega * r * 0.01 / m], [0.0, omega * r]], [2, 0], [m, 0.01]))
    for _ in range(round(2 * math.pi / omega / 0.1)):
        s = step(s, p)
        assert (s["pos"][1] - s["pos"][0]).norm().item() == pytest.approx(r, rel=0.01)
    rel = s["pos"][1] - s["pos"][0]
    assert abs(math.atan2(rel[1], rel[0])) < 0.01


GAS_SOLID = Params(gas_solid_contact=True)


def test_gas_solid_contact_is_off_by_default():
    assert not Params().gas_solid_contact
    assert (forces(pair(0.4, (1, 0)))["contact"] == 0).all()


@pytest.mark.parametrize("typ", [(1, 0), (0, 1)])
def test_gas_solid_overlap_repels_like_solids(typ):
    s = pair(0.4, typ, vel=((3.0, 0.0), (0.0, 0.0)))
    a = forces(s, GAS_SOLID)
    assert a["contact"][0, 0].item() == pytest.approx(-200.0 - 30.0)
    assert a["contact"][1, 0].item() == pytest.approx(200.0 + 30.0)
    off = forces(s)
    for key in ("gravity", "central", "gas", "drag"):
        assert torch.equal(a[key], off[key]), key


@pytest.mark.parametrize("speed", [0.0, 3.0, -3.0])
def test_gas_solid_has_no_cohesive_pull(speed):
    s = pair(0.55, (1, 0), vel=((speed, 0.0), (0.0, 0.0)))
    assert (forces(s, GAS_SOLID)["contact"] == 0).all()


def test_gas_gas_has_no_contact():
    assert (forces(pair(0.4, (1, 1)), GAS_SOLID)["contact"] == 0).all()


@pytest.mark.parametrize("on", [True, False])
def test_gas_solid_head_on(on):
    s = state(pair(1.0, (1, 0), vel=((2.0, 0.0), (-2.0, 0.0)), mass=(0.05, 0.05)))
    start = momentum(s)
    closest = 1.0
    for _ in range(100):
        s = step(s, Params(gas_solid_contact=on), dt=0.005, substeps=1)
        closest = min(closest, (s["pos"][1] - s["pos"][0])[0].item())
    assert (momentum(s) - start).abs().max() < 1e-12
    gap, closing = (s["pos"][1] - s["pos"][0])[0].item(), (s["vel"][0] - s["vel"][1])[0].item()
    if on:
        assert 0.2 < closest < 0.5 < gap and closing < 0
    else:
        assert gap < -0.5 and closing > 0


def test_gas_solid_contact_conserves_momentum():
    gen = torch.Generator().manual_seed(4738)
    n = 300
    s = state((torch.rand(n, 2, generator=gen, dtype=torch.float64) * 8,
               torch.randn(n, 2, generator=gen, dtype=torch.float64),
               torch.full((n,), 100.0 / n, dtype=torch.float64), torch.randint(0, 2, (n,), generator=gen),
               torch.ones(n, dtype=torch.bool)))
    a = accelerations(*s.values(), GAS_SOLID)["contact"]
    assert not torch.equal(a, accelerations(*s.values(), Params())["contact"])
    assert (a[s["typ"] == 1] != 0).any()
    assert a.sum(0).abs().max() <= 1e-8 * a.abs().sum()
    start = momentum(s)
    scale = (s["mass"] * s["vel"].norm(dim=-1)).sum()
    for _ in range(20):
        s = step(s, GAS_SOLID)
    assert all(torch.isfinite(s[key]).all() for key in ("pos", "vel"))
    assert (momentum(s) - start).norm() < 1e-10 * scale

"""2D reference simulation (sticking, shattering, gas, star, black hole) used as truth data."""
import math
from dataclasses import dataclass

import torch

from scripts import scatter_scaling_ops as ops

SOLID, GAS, STAR, BLACK_HOLE = 0, 1, 2, 3
GRAVITY_CHUNK_ELEMS = 2.0e7


@dataclass
class Params:
    radius: float = 0.25
    k: float = 2000.0
    gamma: float = 10.0
    cohesion: float = 20.0
    cohesion_width: float = 0.1
    h: float = 1.5
    sound: float = 1.0
    viscosity: float = 1.0
    drag: float = 1.0
    eps: float = 0.5
    r_s: float = 2.0
    capture: float = 6.0
    gas_kernel_softening: bool = False
    softening_eta: float = 1.2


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


def separation(pos, i, j):
    d = pos[i] - pos[j]
    r = d.norm(dim=-1)
    return r, d / r.clamp_min(1e-12)[:, None]


def light_gravity(pos, mass, light, p):
    out = torch.zeros_like(pos)
    if light.any():
        out[light] = ops.exact_acc(pos[light], p.eps, mass[light], elems=GRAVITY_CHUNK_ELEMS)
    return out


def gas_density(pos, mass, i, j, p):
    r, _ = separation(pos, i, j)
    q = (1 - r / p.h).clamp_min(0)
    norm = 10 / (math.pi * p.h ** 2)
    return (mass * norm).index_add(0, i, mass[j] * norm * q ** 3)


def gas_softening(pos, mass, typ, i, j, p):
    # the sim is 2D, so h = eta * (m / rho) ** (1 / 2); solids keep p.eps
    eps = torch.full_like(mass, p.eps)
    gas = typ == GAS
    rho = gas_density(pos, mass, i, j, p)
    eps[gas] = p.softening_eta * (mass[gas] / rho[gas]).sqrt()
    return eps


def pair_softened_gravity(pos, mass, light, eps, elems=GRAVITY_CHUNK_ELEMS):
    out = torch.zeros_like(pos)
    idx = light.nonzero(as_tuple=True)[0]
    p, m, e = pos[idx], mass[idx], eps[idx]
    n = len(idx)
    c = max(1, int(elems / max(n, 1)))
    for s in range(0, n, c):
        t = min(n, s + c)
        d = p[None, :, :] - p[s:t, None, :]
        r2 = (d ** 2).sum(-1) + (0.5 * (e[s:t, None] + e[None, :])) ** 2
        inv = r2 ** -1.5
        k = torch.arange(s, t, device=pos.device)
        inv[k - s, k] = 0.0
        out[idx[s:t]] = (d * (inv * m[None, :])[..., None]).sum(1)
    return out


def central_gravity(pos, mass, typ, alive, p):
    out = torch.zeros_like(pos)
    idx = alive.nonzero(as_tuple=True)[0]
    cen = idx[typ[idx] >= STAR]
    d = pos[cen][None, :, :] - pos[idx][:, None, :]
    r = d.norm(dim=-1)
    hole = (typ[idx][:, None] == BLACK_HOLE) | (typ[cen][None, :] == BLACK_HOLE)
    pull = torch.where(hole[..., None], d / r.clamp_min(1e-12)[..., None] / (r - p.r_s).clamp_min(p.r_s)[..., None] ** 2,
                       d * ((r ** 2 + p.eps ** 2) ** -1.5)[..., None])
    out[idx] = (pull * mass[cen][None, :, None]).sum(1)
    light_mass = mass[idx] * (typ[idx] < STAR)
    out[cen] -= (pull * light_mass[:, None, None]).sum(0)
    return out


def contact_acc(pos, vel, i, j, p):
    r, n = separation(pos, i, j)
    gap = r - 2 * p.radius
    u = gap / p.cohesion_width
    spring = torch.where(gap < 0, -p.k * gap, torch.where(gap > 0, -p.cohesion * 4 * u * (1 - u), 0.0))
    scalar = spring - p.gamma * ((vel[i] - vel[j]) * n).sum(-1)
    scalar = torch.where(gap < p.cohesion_width, scalar, 0.0)
    return torch.zeros_like(pos).index_add_(0, i, scalar[:, None] * n)


def gas_acc(pos, vel, mass, i, j, p):
    r, n = separation(pos, i, j)
    q = (1 - r / p.h).clamp_min(0)
    norm = 10 / (math.pi * p.h ** 2)
    rho = (mass * norm).index_add(0, i, mass[j] * norm * q ** 3)
    # a zero-mass entry gives inf here, but it never appears in a pair
    pressure_term = p.sound ** 2 / rho
    approach = (-((vel[i] - vel[j]) * (pos[i] - pos[j])).sum(-1)).clamp_min(0)
    visc = p.viscosity * approach / (r ** 2 + 0.01 * p.h ** 2) * 2 / (rho[i] + rho[j])
    grad = (-3 * norm / p.h * q ** 2)[:, None] * n
    term = -mass[j] * (pressure_term[i] + pressure_term[j] + visc)
    return torch.zeros_like(pos).index_add_(0, i, term[:, None] * grad)


def drag_acc(pos, vel, i, j, p):
    r, n = separation(pos, i, j)
    q = (1 - r / p.h).clamp_min(0)
    # an acceleration for timestep stability; momentum holds because gas and solids share one mass
    acc = (-p.drag * q ** 3 * ((vel[i] - vel[j]) * n).sum(-1))[:, None] * n
    return torch.zeros_like(pos).index_add_(0, i, acc)


@torch.no_grad()
def accelerations(pos, vel, mass, typ, alive, p: Params):
    light = alive & (typ < STAR)
    contact_range = 2 * p.radius + p.cohesion_width
    i, j = neighbour_pairs(pos, max(p.h, contact_range), light)
    r2 = ((pos[i] - pos[j]) ** 2).sum(-1)
    solid = (typ[i] == SOLID) & (typ[j] == SOLID) & (r2 < contact_range ** 2)
    gas = (typ[i] == GAS) & (typ[j] == GAS) & (r2 < p.h ** 2)
    mixed = (typ[i] != typ[j]) & (r2 < p.h ** 2)
    if p.gas_kernel_softening:
        gas_pairs = (typ[i] == GAS) & (typ[j] == GAS) & (r2 < p.h ** 2)
        eps = gas_softening(pos, mass, typ, i[gas_pairs], j[gas_pairs], p)
        gravity = pair_softened_gravity(pos, mass, light, eps)
    else:
        gravity = light_gravity(pos, mass, light, p)
    return {
        "gravity": gravity,
        "central": central_gravity(pos, mass, typ, alive, p),
        "contact": contact_acc(pos, vel, i[solid], j[solid], p),
        "gas": gas_acc(pos, vel, mass, i[gas], j[gas], p),
        "drag": drag_acc(pos, vel, i[mixed], j[mixed], p),
    }


def capture(pos, vel, mass, typ, alive, p):
    holes = (alive & (typ == BLACK_HOLE)).nonzero(as_tuple=True)[0]
    prey = (alive & (typ != BLACK_HOLE)).nonzero(as_tuple=True)[0]
    if not len(holes):
        return
    r, nearest = (pos[prey][:, None, :] - pos[holes][None, :, :]).norm(dim=-1).min(1)
    hit = r < p.capture
    prey, eater = prey[hit], holes[nearest[hit]]
    if not len(prey):
        return
    total = mass.index_add(0, eater, mass[prey])
    for x in (pos, vel):
        moment = (mass[:, None] * x).index_add_(0, eater, mass[prey, None] * x[prey])
        x[holes] = moment[holes] / total[holes, None]
    mass.copy_(total)
    mass[prey] = 0
    vel[prey] = 0
    alive[prey] = False


@torch.no_grad()
def step(state: dict, p: Params, dt: float = 0.1, substeps: int = 20) -> dict:
    pos, vel, mass, alive = (state[key].clone() for key in ("pos", "vel", "mass", "alive"))
    typ = state["typ"]
    h = dt / substeps
    acc = sum(accelerations(pos, vel, mass, typ, alive, p).values())
    for _ in range(substeps):
        vel += 0.5 * h * acc
        pos += h * vel
        capture(pos, vel, mass, typ, alive, p)
        acc = sum(accelerations(pos, vel, mass, typ, alive, p).values())
        vel += 0.5 * h * acc
    return {"pos": pos, "vel": vel, "mass": mass, "typ": typ, "alive": alive}

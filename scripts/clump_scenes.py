"""Starting states for the clumping reference: two-aggregate impact, star disk, black-hole gas disk."""
import math

import torch

from scripts.clump_ref import BLACK_HOLE, GAS, SOLID, STAR, Params, central_gravity, light_gravity

LIGHT_MASS = 100.0
IMPACT_GAP = 4 * Params.radius


def hex_lattice(extent, angle):
    spacing = 2 * Params.radius
    rows = math.ceil(extent / (spacing * math.sqrt(3) / 2)) + 1
    cols = math.ceil(extent / spacing) + rows
    row, col = torch.meshgrid(torch.arange(-rows, rows + 1, dtype=torch.float64),
                              torch.arange(-cols, cols + 1, dtype=torch.float64), indexing="ij")
    points = spacing * torch.stack((col + 0.5 * (row % 2), row * math.sqrt(3) / 2), -1).reshape(-1, 2)
    c, s = math.cos(angle), math.sin(angle)
    return points @ torch.tensor([[c, s], [-s, c]], dtype=torch.float64)


def aggregate(count, angle):
    points = hex_lattice(math.sqrt(count) * 2 * Params.radius, angle)
    points = points[torch.argsort(points.norm(dim=-1), stable=True)[:count]]
    points = points - points.mean(0)
    return points, points.norm(dim=-1).max().item() + Params.radius


def uniform(generator, count=1):
    return torch.rand(count, dtype=torch.float64, generator=generator)


def finish(pos, vel, mass, typ):
    vel = vel - (mass[:, None] * vel).sum(0) / mass.sum()
    return {"pos": pos, "vel": vel, "mass": mass, "typ": typ, "alive": torch.ones(len(typ), dtype=torch.bool)}


def impact(n, speed_ratio, seed):
    g = torch.Generator().manual_seed(seed)
    counts = (n // 2, n - n // 2)
    (a, ra), (b, rb) = (aggregate(c, 2 * math.pi * uniform(g).item()) for c in counts)
    shift = torch.tensor([ra + rb + IMPACT_GAP, 0.0], dtype=torch.float64)
    pos = torch.cat((a - shift * counts[1] / n, b + shift * counts[0] / n))
    speed = speed_ratio * math.sqrt(2 * LIGHT_MASS / (ra + rb))
    vel = torch.zeros_like(pos)
    vel[:counts[0], 0] = speed * counts[1] / n
    vel[counts[0]:, 0] = -speed * counts[0] / n
    return finish(pos, vel, torch.full((n,), LIGHT_MASS / n, dtype=torch.float64), torch.full((n,), SOLID))


def disk(n, g, central_type, central_mass, r_in, r_out, n_gas, clumps, clump_size):
    n_single = n - n_gas - clumps * clump_size
    if n_single < 0:
        raise ValueError("seed clumps need more solids than the disk has")
    members, centres = [], torch.zeros(0, 2, dtype=torch.float64)
    clump_radius = 0.0
    if clumps:
        shape, clump_radius = aggregate(clump_size, 2 * math.pi * uniform(g).item())
        if r_out - r_in < 2 * clump_radius:
            raise ValueError("annulus is narrower than a seed clump")
        radius = r_in + clump_radius + (r_out - r_in - 2 * clump_radius) * uniform(g, clumps)
        phase = 2 * math.pi * (uniform(g) + torch.arange(clumps) / clumps)
        centres = radius[:, None] * torch.stack((phase.cos(), phase.sin()), -1)
        if clumps > 1 and torch.pdist(centres).min() < 2 * clump_radius + 2 * Params.radius:
            raise ValueError("seed clumps overlap")
        members = [centre + shape for centre in centres]
    sites = hex_lattice(r_out, 2 * math.pi * uniform(g).item())
    r = sites.norm(dim=-1)
    sites = sites[(r >= r_in) & (r <= r_out)]
    for centre in centres:
        sites = sites[(sites - centre).norm(dim=-1) > clump_radius + Params.radius]
    if len(sites) < n_single + n_gas:
        raise ValueError("annulus too small to place the particles without overlap")
    sites = sites[torch.randperm(len(sites), generator=g)[:n_single + n_gas]]

    # order: central body, clump members, single solids, gas
    pos = torch.cat([torch.zeros(1, 2, dtype=torch.float64), *members, sites])
    mass = torch.full((n + 1,), LIGHT_MASS / n, dtype=torch.float64)
    mass[0] = central_mass
    typ = torch.full((n + 1,), SOLID)
    typ[0] = central_type
    typ[n + 1 - n_gas:] = GAS

    # a clump orbits as one body, so its members share the velocity of its centre
    orbit = torch.cat((centres.repeat_interleave(clump_size, 0), sites))
    radius = orbit.norm(dim=-1)
    outward = orbit / radius[:, None]
    p = Params()
    light = typ < STAR
    probe = torch.cat((pos[:1], orbit))
    central = central_gravity(probe, mass, typ, torch.ones_like(light), p)[1:]
    inward = -(central * outward).sum(-1)
    own = -(light_gravity(pos, mass, light, p)[1 + clumps * clump_size:] * sites).sum(-1) / sites.norm(dim=-1)
    # only the smooth radial trend of disk self-gravity: single-particle values are neighbour noise
    powers = lambda x: torch.stack([(x / r_out) ** k for k in range(4)], -1)
    if len(sites):
        # normal equations with plain sums: lstsq was not bit-reproducible between calls
        basis = powers(sites.norm(dim=-1))
        fit = torch.linalg.solve((basis[:, :, None] * basis[:, None, :]).sum(0), (basis * own[:, None]).sum(0))
        inward = inward + (powers(radius) * fit).sum(-1)
    speed = (radius * inward.clamp_min(0)).sqrt()
    vel = torch.zeros_like(pos)
    vel[1:] = speed[:, None] * torch.stack((-outward[:, 1], outward[:, 0]), -1)
    return finish(pos, vel, mass, typ)


def star_disk(n, seed, gas_frac=0.5, star_mass=1000.0, r_in=60, r_out=120, seed_clumps=5, clump_size=None):
    g = torch.Generator().manual_seed(seed)
    clump_size = n // 100 if clump_size is None else clump_size
    return disk(n, g, STAR, star_mass, r_in, r_out, round(gas_frac * n), seed_clumps, clump_size)


def black_hole_gas(n, seed, bh_mass=1000.0, r_in=30, r_out=100):
    g = torch.Generator().manual_seed(seed)
    return disk(n, g, BLACK_HOLE, bh_mass, r_in, r_out, n, 0, 0)

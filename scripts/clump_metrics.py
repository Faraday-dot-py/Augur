import torch

from scripts.clump_ref import SOLID, neighbour_pairs


def _components(pos, mask, reach):
    n = len(pos)
    i, j = neighbour_pairs(pos, reach, mask)
    labels = torch.arange(n, device=pos.device)
    while True:
        low = labels.clone().scatter_reduce_(0, i, labels[j], reduce="amin")
        low = torch.minimum(labels, low)
        low = low[low]
        if torch.equal(low, labels):
            return labels
        labels = low


def largest_clump_mass(state, p):
    solid = state["alive"] & (state["typ"] == SOLID)
    reach = 2 * p.radius + p.cohesion_width
    labels = _components(state["pos"], solid, reach)
    mass = torch.zeros_like(state["mass"]).index_add_(0, labels, state["mass"] * solid)
    return mass.max().item()


def largest_clump_fraction(state, p):
    solid = state["alive"] & (state["typ"] == SOLID)
    total = state["mass"][solid].sum().item()
    if total == 0:
        return 0.0
    return largest_clump_mass(state, p) / total


def radial_profile(state, edges):
    edges = torch.as_tensor(edges, dtype=state["pos"].dtype, device=state["pos"].device)
    others = state["alive"].clone()
    others[0] = False
    r = (state["pos"][others] - state["pos"][0]).norm(dim=-1)
    bins = (torch.bucketize(r, edges, right=True) - 1).clamp_min(0)
    mass = torch.zeros(len(edges), dtype=state["mass"].dtype, device=state["pos"].device)
    mass = mass.index_add(0, bins, state["mass"][others])
    return mass / mass.sum().clamp_min(1e-300)


def profile_error(a, b):
    return (a - b).abs().sum().item()

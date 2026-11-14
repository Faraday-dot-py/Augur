import torch
import torch.nn as nn

from model.token_graph import build_radius_graph, build_radius_graph_cells

VEL_SCALE = 10.0
ACC_SCALE = 100.0


def _mlp(in_dim, latent, layer_norm=True):
    layers = [nn.Linear(in_dim, latent), nn.ReLU(), nn.Linear(latent, latent), nn.ReLU(), nn.Linear(latent, latent)]
    if layer_norm:
        layers.append(nn.LayerNorm(latent))
    return nn.Sequential(*layers)


class GNSBaselineDynamics(nn.Module):
    """Encode-process-decode graph network after Sanchez-Gonzalez et al. 2020
    (design only). Node input: velocity and clipped wall distances; edge
    input: relative displacement and its norm over the radius-2r cell-list
    graph, rebuilt each tick. `message_layers` residual interaction blocks
    (edge update, sum aggregation at the destination, node update), then an
    MLP decoder to per-ball acceleration, integrated by semi-implicit Euler
    (v' = v + a*dt, p' = p + v'*dt) as in GNS. No learned gravity term, no
    substeps, no input noise, no hidden state (`hidden` passes through).
    Returns (dp, dv) relative to free flight like TokenFreeDynamics."""

    def __init__(self, n, latent=128, message_layers=3, radius=0.75, dt=0.15):
        super().__init__()
        self.n = n
        self.radius = radius
        self.dt = dt
        self.latent = latent
        self.hidden_dim = 1
        self.neighbor_radius = 2 * radius
        self.cell_graph = True
        self.node_encoder = _mlp(2 + 4, latent)
        self.edge_encoder = _mlp(3, latent)
        self.edge_blocks = nn.ModuleList(_mlp(3 * latent, latent) for _ in range(message_layers))
        self.node_blocks = nn.ModuleList(_mlp(2 * latent, latent) for _ in range(message_layers))
        self.decoder = nn.Sequential(nn.Linear(latent, latent), nn.ReLU(), nn.Linear(latent, latent), nn.ReLU(),
                                     nn.Linear(latent, 2))
        nn.init.zeros_(self.decoder[4].weight)
        nn.init.zeros_(self.decoder[4].bias)

    def wall_distances(self, positions):
        x, y = positions[:, 0], positions[:, 1]
        d = torch.stack([x, (self.n - 1) - x, y, (self.n - 1) - y], dim=1)
        return (d / self.neighbor_radius).clamp(-1.0, 1.0)

    def forward(self, positions, velocities, hidden):
        graph = build_radius_graph_cells if self.cell_graph else build_radius_graph
        edge_index = graph(positions, self.neighbor_radius)
        src, dst = edge_index[0], edge_index[1]
        node = self.node_encoder(torch.cat([velocities / VEL_SCALE, self.wall_distances(positions)], dim=-1))
        rel = (positions[dst] - positions[src]) / self.neighbor_radius
        dist = torch.sqrt((rel ** 2).sum(dim=-1, keepdim=True) + 1e-12)
        edge = self.edge_encoder(torch.cat([rel, dist], dim=-1))
        for edge_block, node_block in zip(self.edge_blocks, self.node_blocks):
            edge = edge + edge_block(torch.cat([edge, node[src], node[dst]], dim=-1))
            agg = torch.zeros_like(node).index_add(0, dst, edge)
            node = node + node_block(torch.cat([node, agg], dim=-1))
        acc = self.decoder(node) * ACC_SCALE
        dv = acc * self.dt
        dp = dv * self.dt
        return dp, dv, hidden


class GNSBaselineModel(nn.Module):
    """Same rollout interface as TokenModel(free_rollout=True): `dynamics`
    (n, cell_graph, hidden_dim) and step_free(pos, vel, hidden, render)."""

    def __init__(self, n, latent=128, message_layers=3, radius=0.75, dt=0.15):
        super().__init__()
        self.n = n
        self.radius = radius
        self.dt = dt
        self.dynamics = GNSBaselineDynamics(n, latent, message_layers, radius, dt)

    def step_free(self, positions, velocities, hidden, render=True):
        delta_pos, delta_vel, new_hidden = self.dynamics(positions, velocities, hidden)
        return positions + velocities * self.dt + delta_pos, velocities + delta_vel, new_hidden, None


def load_gns_baseline(ckpt, n, device):
    blob = torch.load(ckpt, map_location="cpu")
    flags = blob["flags"]
    model = GNSBaselineModel(n=n, latent=flags["latent"], message_layers=flags["message_layers"])
    model.load_state_dict(blob["model"])
    model.dynamics.cell_graph = False
    return model.to(device).eval()

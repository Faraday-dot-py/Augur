import torch

from model.gns_baseline import GNSBaselineModel


def _model(n=40, **kw):
    torch.manual_seed(4738)
    model = GNSBaselineModel(n=n, **kw)
    torch.nn.init.normal_(model.dynamics.decoder[4].weight, std=0.05)
    return model


def test_shapes_and_param_count():
    model = _model(n=20)
    dyn = model.dynamics
    pos = torch.rand(5, 2) * 10 + 5
    vel = torch.randn(5, 2)
    hidden = torch.zeros(5, dyn.hidden_dim)
    dp, dv, nh = dyn(pos, vel, hidden)
    assert dp.shape == (5, 2) and dv.shape == (5, 2) and nh.shape == hidden.shape
    assert 2e5 < sum(p.numel() for p in model.parameters()) < 1e6


def test_zero_init_is_free_flight():
    torch.manual_seed(4738)
    model = GNSBaselineModel(n=20)
    pos = torch.tensor([[5.0, 5.0], [5.8, 5.3], [12.0, 9.0]])
    vel = torch.randn(3, 2)
    new_pos, new_vel, _, _ = model.step_free(pos, vel, torch.zeros(3, 1), render=False)
    assert torch.allclose(new_pos, pos + vel * model.dt) and torch.equal(new_vel, vel)


def test_permutation_equivariance():
    model = _model()
    pos = torch.tensor([[15.0, 15.0], [15.9, 15.5], [17.0, 19.0], [16.2, 16.4]])
    vel = torch.randn(4, 2)
    hidden = torch.zeros(4, 1)
    perm = torch.tensor([2, 0, 3, 1])
    a = model.dynamics(pos, vel, hidden)
    b = model.dynamics(pos[perm], vel[perm], hidden[perm])
    assert torch.allclose(a[0][perm], b[0], atol=1e-5)
    assert torch.allclose(a[1][perm], b[1], atol=1e-5)


def test_interior_translation_invariance_and_wall_dependence():
    model = _model()
    pos = torch.tensor([[15.0, 15.0], [15.9, 15.5], [17.0, 19.0]])
    vel = torch.randn(3, 2)
    hidden = torch.zeros(3, 1)
    a = model.dynamics(pos, vel, hidden)
    b = model.dynamics(pos + torch.tensor([3.0, -2.0]), vel, hidden)
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-5)
    mid = model.dynamics(torch.tensor([[20.0, 20.0]]), torch.zeros(1, 2), torch.zeros(1, 1))[0]
    wall = model.dynamics(torch.tensor([[0.5, 20.0]]), torch.zeros(1, 2), torch.zeros(1, 1))[0]
    assert not torch.allclose(mid, wall)


def test_cell_and_dense_graph_agree():
    model = _model()
    pos = torch.rand(30, 2) * 12 + 10
    vel = torch.randn(30, 2)
    hidden = torch.zeros(30, 1)
    model.dynamics.cell_graph = True
    a = model.dynamics(pos, vel, hidden)
    model.dynamics.cell_graph = False
    b = model.dynamics(pos, vel, hidden)
    assert torch.allclose(a[1], b[1], atol=1e-5)


def test_zero_and_one_token_keep_grad_fn():
    dyn = GNSBaselineModel(n=20).dynamics
    for count in (0, 1):
        pos = torch.full((count, 2), 10.0)
        vel = torch.zeros(count, 2)
        dp, dv, nh = dyn(pos, vel, torch.zeros(count, 1))
        assert dp.shape == (count, 2)
        assert (dp.sum() + dv.sum()).requires_grad


def test_rollout_finite():
    model = _model(n=20).eval()
    pos = torch.tensor([[3.0, 3.0], [3.9, 3.4], [10.0, 10.0], [18.5, 2.0]])
    vel = torch.tensor([[5.0, 1.0], [-5.0, 0.0], [2.0, -3.0], [30.0, 4.0]])
    hidden = torch.zeros(4, 1)
    with torch.no_grad():
        for _ in range(100):
            pos, vel, hidden, _ = model.step_free(pos, vel, hidden, render=False)
    assert torch.isfinite(pos).all() and torch.isfinite(vel).all()

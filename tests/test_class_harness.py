import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.score_class_pass_kill import SCENARIO, score


def fake_scenes(cons_err, gns_err, cons_drift, gns_drift, seeds=(4738, 9000, 12000)):
    def scene(err10, drift):
        e_truth = [-100.0] * 101
        e_model = [-100.0] * 101
        e_model[100] = -100.0 * (1.0 + drift)
        return {"err": [0.0] * 10 + [err10] + [0.0] * 90, "E_model": e_model, "E_truth": e_truth}
    out = {}
    for name, errs, drifts in (("cons", cons_err, cons_drift), ("gns", gns_err, gns_drift)):
        out[name] = {SCENARIO: {str(s): [scene(errs[i], drifts[i]), scene(errs[i], drifts[i])] for i, s in enumerate(seeds)}}
    return out


def test_scorer_pass_when_cons_wins_everywhere():
    s = fake_scenes([1, 1, 1], [2, 2, 2], [0.1, 0.1, 0.1], [-0.3, -0.3, -0.3])
    assert score(s, "cons", "gns")["verdict"] == "PASS"


def test_scorer_kill_when_one_seed_set_loses_on_one_metric():
    s = fake_scenes([1, 1, 3], [2, 2, 2], [0.1, 0.1, 0.1], [0.3, 0.3, 0.3])
    r = score(s, "cons", "gns")
    assert r["verdict"] == "KILL" and r["rows"][2]["err@10"]["cons_wins"] is False


def test_scorer_tie_is_not_a_win():
    s = fake_scenes([2, 2, 2], [2, 2, 2], [0.1, 0.1, 0.1], [0.3, 0.3, 0.3])
    assert score(s, "cons", "gns")["verdict"] == "KILL"


def test_scorer_drift_is_absolute():
    s = fake_scenes([1, 1, 1], [2, 2, 2], [-0.5, -0.5, -0.5], [0.3, 0.3, 0.3])
    assert score(s, "cons", "gns")["verdict"] == "KILL"


def test_scorer_incomplete_without_gns():
    s = fake_scenes([1, 1, 1], [2, 2, 2], [0.1] * 3, [0.3] * 3)
    del s["gns"]
    assert score(s, "cons", "gns")["verdict"] == "INCOMPLETE"


torch = pytest.importorskip("torch")


def harness():
    import scripts.eval_class_harness as h
    return h


def test_constant_velocity_reflects_off_walls():
    h = harness()
    m = h.ConstantVelocity(20)
    pos = torch.tensor([[18.0, 5.0], [1.0, 5.0]])
    vel = torch.tensor([[10.0, 0.0], [-10.0, 0.0]])
    p, v, _, _ = m.step_free(pos, vel, None)
    assert torch.allclose(p[:, 0], torch.tensor([19.0 - 0.5, 0.5]), atol=1e-5)
    assert torch.allclose(v[:, 0], torch.tensor([-10.0, 10.0]))


def test_bootstrap_is_deterministic_and_brackets_mean():
    h = harness()
    vals = list(np.random.default_rng(0).normal(size=30))
    a, b = h.bootstrap(vals), h.bootstrap(vals)
    assert a == b and a["lo"] < a["mean"] < a["hi"] and a["n"] == 30


def test_scene_loop_resume_and_gns_stub(tmp_path, monkeypatch):
    h = harness()
    monkeypatch.setattr(h, "SCENARIOS", {"balls-4-box-20": (4, 20), "balls-100-box-100": (100, 100)})
    calls = {"n": 0}

    def stub_loader(ckpt, n, device):
        calls["n"] += 1
        return h.ConstantVelocity(n)
    monkeypatch.setattr(h, "load_gns", stub_loader)
    specs = {"constant-velocity": ("constant-velocity", None), "gns-style": ("gns", "stub.pt")}
    out_dir = str(tmp_path)
    first = h.scene_loop(specs, "cpu", [4738], 1, 100, out_dir)
    assert calls["n"] == 2
    assert set(first) == set(specs) and len(first["gns-style"]["balls-4-box-20"]["4738"]) == 1
    second = h.scene_loop(specs, "cpu", [4738], 1, 100, out_dir)
    assert calls["n"] == 2
    assert second == first
    agg = h.aggregate(first, 100)
    assert "abs_energy_drift@100" in agg["gns-style"]["balls-100-box-100"]["all"]
    assert "balls-100-box-100" in h.markdown(agg, None, None, {"scenes": 1, "seeds": [4738], "steps": 100})


@pytest.mark.skipif(not os.path.exists("results/cons_pure_100.pt"), reason="checkpoint not present")
def test_conservative_checkpoint_runs_and_is_finite(tmp_path):
    h = harness()
    specs = {"cons-pure-100": ("cons", "results/cons_pure_100.pt")}
    res = h.scene_loop(specs, "cpu", [4738], 1, 100, str(tmp_path))
    sc = res["cons-pure-100"]["balls-4-box-20"]["4738"][0]
    assert sc["first_nonfinite"] is None and sc["err"][0] == 0.0 and sc["err"][1] < 1.0

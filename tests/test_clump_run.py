import json
import os
import shutil
import signal

import numpy as np
import pytest
import torch

from scripts import clump_run

ARRAYS = ("P", "V", "M", "alive", "A_gravity", "A_central", "A_contact", "A_gas", "A_drag")


def args(out, scene="impact", n=100, ticks=20, extra=()):
    return ["--scene", scene, "--n", str(n), "--ticks", str(ticks), "--seed", "4738",
            "--save-every", "4", "--out", str(out), *extra]


def interrupt_after(monkeypatch, calls, action):
    real, count = clump_run.step, [0]

    def step(*a, **k):
        out = real(*a, **k)
        count[0] += 1
        if count[0] == calls:
            action()
        return out

    monkeypatch.setattr(clump_run, "step", step)


def crash():
    raise RuntimeError("killed")


def final_pos(out):
    return torch.load(out / "ckpt.pt", weights_only=False)["state"]["pos"]


def assert_same_run(a, b):
    assert final_pos(a).dtype == torch.float64
    assert (final_pos(a) - final_pos(b)).abs().max().item() < 1e-9
    x, y = np.load(a / "traj.npz"), np.load(b / "traj.npz")
    assert x["P"].shape == (6, 100, 2) and x["P"].dtype == np.float32
    for key in ARRAYS + ("typ", "tick"):
        np.testing.assert_array_equal(x[key], y[key])


@pytest.mark.parametrize("sig", ["sigterm", "crash"])
def test_resume_matches_uninterrupted(tmp_path, monkeypatch, sig):
    straight, resumed = tmp_path / "a", tmp_path / "b"
    extra = ("--speed-ratio", "4", "--ckpt-every", "5")
    assert clump_run.main(args(straight, extra=extra)) == 0
    with monkeypatch.context() as m:
        if sig == "sigterm":
            interrupt_after(m, 10, lambda: os.kill(os.getpid(), signal.SIGTERM))
            assert clump_run.main(args(resumed, extra=extra)) == 143
        else:
            interrupt_after(m, 12, crash)
            assert clump_run.main(args(resumed, extra=extra)) == 1
    assert not (resumed / "result.json").exists()
    assert torch.load(resumed / "ckpt.pt", weights_only=False)["tick"] == 10
    assert clump_run.main(args(resumed, extra=extra + ("--resume",))) == 0
    assert_same_run(straight, resumed)


def test_result_contents_and_finished_run_is_skipped(tmp_path, monkeypatch):
    assert clump_run.main(args(tmp_path, scene="star_disk")) == 0
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["momentum_drift"] < 1e-4
    assert result["largest_clump_mass"]["start"] > 0
    assert len(result["force_median_by_density"]["gas"]) == 8
    assert len(result["density_bin_edges"]) == 9
    for key in ("within_h", "within_contact"):
        assert set(result["neighbours"][key]) == {"p99", "p99_worst_frame", "max"}
    assert result["neighbours"]["mean_gas_gas_within_h"] >= 0
    assert result["density_contrast"]["start"] >= 1
    assert sum(result["radial_profile"]["end"]) == pytest.approx(1)
    if shutil.which("ffmpeg"):
        assert (tmp_path / "video.mp4").stat().st_size > 0
    monkeypatch.setattr(clump_run, "step", lambda *a, **k: crash())
    assert clump_run.main(args(tmp_path, scene="star_disk", extra=("--resume",))) == 0


def test_foreign_result_rejected(tmp_path):
    assert clump_run.main(args(tmp_path)) == 0
    before = (tmp_path / "result.json").read_text()
    assert clump_run.main(args(tmp_path, ticks=24, extra=("--resume",))) == 3
    assert (tmp_path / "result.json").read_text() == before


def test_foreign_checkpoint_rejected(tmp_path, monkeypatch):
    with monkeypatch.context() as m:
        interrupt_after(m, 7, crash)
        assert clump_run.main(args(tmp_path, extra=("--ckpt-every", "5"))) == 1
    assert clump_run.main(args(tmp_path, n=80, extra=("--resume",))) == 3


def test_non_finite_state_fails(tmp_path, monkeypatch):
    real = clump_run.step

    def step(*a, **k):
        out = real(*a, **k)
        out["pos"][3] = float("nan")
        return out

    monkeypatch.setattr(clump_run, "step", step)
    assert clump_run.main(args(tmp_path)) == 1
    assert not (tmp_path / "result.json").exists()


def test_everything_captured_gives_null_profile(tmp_path, monkeypatch):
    real = clump_run.step

    def step(*a, **k):
        out = real(*a, **k)
        out["alive"][1:] = False
        out["mass"][1:] = 0
        return out

    monkeypatch.setattr(clump_run, "step", step)
    assert clump_run.main(args(tmp_path, scene="black_hole_gas")) == 0
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["radial_profile"]["end"] is None
    assert result["alive_light"] == {"start": 100, "end": 0}
    assert result["density_contrast"]["end"] is None


def test_missing_ffmpeg_is_reported_and_rendered_on_rerun(tmp_path, monkeypatch, capsys):
    with monkeypatch.context() as m:
        m.setattr(clump_run.shutil, "which", lambda name: None)
        assert clump_run.main(args(tmp_path)) == 0
    assert "no ffmpeg" in capsys.readouterr().out
    assert not (tmp_path / "video.mp4").exists()
    if shutil.which("ffmpeg"):
        assert clump_run.main(args(tmp_path)) == 0
        assert (tmp_path / "video.mp4").stat().st_size > 0


def test_substeps_reach_the_integrator_and_the_signature(tmp_path):
    assert clump_run.main(args(tmp_path / "a", extra=("--substeps", "5"))) == 0
    assert json.loads((tmp_path / "a" / "result.json").read_text())["args"]["substeps"] == 5
    assert clump_run.main(args(tmp_path / "a", extra=("--resume",))) == 3
    assert clump_run.main(args(tmp_path / "b")) == 0
    assert (final_pos(tmp_path / "a") - final_pos(tmp_path / "b")).abs().max().item() > 1e-9


def test_gas_solid_contact_reaches_the_integrator_and_the_signature(tmp_path, monkeypatch):
    real = clump_run.build_scene

    def overlapping(a):
        state = real(a)
        state["pos"][-1] = state["pos"][1] + torch.tensor([0.3, 0.0], dtype=torch.float64)
        return state

    monkeypatch.setattr(clump_run, "build_scene", overlapping)
    on, off = tmp_path / "a", tmp_path / "b"
    assert clump_run.main(args(on, scene="star_disk", extra=("--gas-solid-contact",))) == 0
    assert clump_run.main(args(off, scene="star_disk")) == 0
    assert json.loads((on / "result.json").read_text())["args"]["params"]["gas_solid_contact"] is True
    assert clump_run.main(args(on, scene="star_disk", extra=("--resume",))) == 3
    assert (final_pos(on) - final_pos(off)).abs().max().item() > 1e-3

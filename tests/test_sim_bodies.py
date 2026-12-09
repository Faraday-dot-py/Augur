import json
import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial import cKDTree

from scripts import sim_bodies as sb
from scripts import sim_music as sm


def blob(n, centre, spacing=0.2):
    side = int(np.ceil(np.sqrt(n))) + 2
    g = (np.stack(np.meshgrid(np.arange(side), np.arange(side)), -1).reshape(-1, 2) - side / 2) * spacing
    g = g[np.argsort((g ** 2).sum(1), kind="stable")][:n]
    return g + np.asarray(centre, float)


def planted_run(frames=20, seed=0, windows=None, drift=0.0):
    rng = np.random.default_rng(seed)
    spec = windows or [(400, (0, 0), 0, frames), (200, (60, 0), 0, frames), (100, (0, 60), 0, frames)]
    n = sum(s[0] for s in spec)
    P = np.empty((frames, n, 2))
    start = 0
    for size, centre, f0, f1 in spec:
        shape = blob(size, centre)
        for f in range(frames):
            if f0 <= f < f1:
                P[f, start:start + size] = shape + drift * f
            else:
                P[f, start:start + size] = rng.uniform(-900, 900, (size, 2))
        start += size
    typ = np.full(n, sm.SOLID)
    return P, np.ones((frames, n), bool), typ


def test_planted_bodies_get_right_ranks_and_sizes():
    P, alive, typ = planted_run()
    analysis = sb.analyse(P, alive, typ)
    assert (analysis["rank_sizes"][:, :3] == [400, 200, 100]).all()
    assert (analysis["rank_sizes"][:, 3:] == 0).all() and (analysis["rank_ids"][:, 3:] == -1).all()
    assert (analysis["bodies_per_frame"] == 3).all()
    assert analysis["rank_series"][0, sb.METRICS.index("size")].tolist() == [400.0] * 20


def test_identity_persists_while_bodies_move():
    P, alive, typ = planted_run(drift=0.3)
    ids, _, ends = sb.track_bodies(P, alive, typ)
    for lo, hi in ((0, 400), (400, 600), (600, 700)):
        assert len(set(ids[:, lo:hi].ravel())) == 1 and ids[0, lo] >= 0
    assert ends == {}


def test_merge_keeps_larger_identity():
    P, alive, typ = planted_run(frames=10, windows=[(400, (0, 0), 0, 10), (200, (30, 0), 0, 10)])
    P[5:, 400:] = blob(200, (3.0, 0))
    ids, _, ends = sb.track_bodies(P, alive, typ)
    assert ids[0, 0] != ids[0, 400]
    assert (ids[:5, 0] == ids[0, 0]).all() and (ids[5:, 0] == ids[0, 0]).all()
    assert (ids[5:, 400] == ids[0, 0]).all()
    assert ends[int(ids[0, 400])] == (5, "merged")


def test_rank_one_lifetime_equals_planted_value():
    windows = [(300, (0, 0), 0, 20), (500, (80, 0), 5, 15)]
    P, alive, typ = planted_run(frames=20, windows=windows)
    analysis = sb.analyse(P, alive, typ)
    spells = analysis["lifetimes"][1]["spells"]
    assert [s["frames"] for s in spells] == [5, 10, 5]
    assert [s["start"] for s in spells] == [0, 5, 15]
    assert spells[1]["reason"] == "dissolved" and spells[0]["reason"] == "overtaken" and spells[2]["reason"] == "censored"
    middle = sb.lifetime_stats([10])
    assert middle["seconds"]["mean"] == pytest.approx(1.25) and middle["ticks"]["mean"] == 300
    assert analysis["lifetimes"][1]["censored_at_end"] == 1
    assert analysis["lifetimes"][1]["uncensored"]["frames"]["mean"] == pytest.approx(7.5)


def test_lifetime_stats_conversion():
    out = sb.lifetime_stats([8, 16])
    assert out["frames"]["mean"] == 12 and out["ticks"]["mean"] == 360 and out["seconds"]["mean"] == pytest.approx(1.5)
    assert out["count"] == 2 and out["frames"]["median"] == 12 and out["seconds"]["max"] == pytest.approx(2.0)
    assert sb.lifetime_stats([]) is None


def test_metrics_match_hand_computation():
    pos = np.array([[0.0, 0], [2, 0], [0, 2], [2, 2]])
    omega = 0.1
    centre = np.array([1.0, 1.0])
    rel = pos - centre
    disp = np.array([[0.5, 0.0]]) + omega * np.stack([-rel[:, 1], rel[:, 0]], 1)
    m = sb.body_metrics(pos, disp, np.ones(4, bool), np.array([4.0, 5.0]))
    assert m["size"] == 4
    assert m["compactness"] == pytest.approx(1 / np.sqrt(2))
    assert m["speed"] == pytest.approx((np.sqrt(0.37) + np.sqrt(0.17)) / 2)
    assert m["spin"] == pytest.approx(0.2)
    assert m["distance"] == pytest.approx(5.0)
    cw = sb.body_metrics(pos, -omega * np.stack([-rel[:, 1], rel[:, 0]], 1), np.ones(4, bool), np.zeros(2))
    assert cw["spin"] == pytest.approx(-0.2) and cw["speed"] == pytest.approx(0.1 * np.sqrt(2))
    masked = sb.body_metrics(pos, disp, np.array([True, True, True, False]), np.zeros(2))
    assert masked["size"] == 4 and masked["speed"] == pytest.approx(np.linalg.norm(disp[:3], axis=1).mean())
    point = sb.body_metrics(np.zeros((5, 2)), np.zeros((5, 2)), np.ones(5, bool), np.zeros(2))
    assert point["compactness"] == pytest.approx(1 / sb.RMS_FLOOR)


def test_series_metrics_use_saved_displacements():
    P, alive, typ = planted_run(frames=6, windows=[(100, (0, 0), 0, 6), (300, (50, 0), 0, 6)], drift=0.5)
    analysis = sb.analyse(P, alive, typ)
    series = analysis["rank_series"][1]
    speed = series[sb.METRICS.index("speed")]
    assert speed == pytest.approx([0.5 * np.sqrt(2)] * 6)
    assert series[sb.METRICS.index("spin")] == pytest.approx([0.0] * 6, abs=1e-9)
    expected = np.linalg.norm(P[3][:100].mean(axis=0) - P[3].mean(axis=0))
    assert series[sb.METRICS.index("distance"), 3] == pytest.approx(expected)


def test_output_shape_is_35_series():
    P, alive, typ = planted_run()
    analysis = sb.analyse(P, alive, typ)
    assert analysis["rank_series"].shape == (7, 5, 20) and analysis["voice_series"].shape == (7, 5, 20)
    assert np.isnan(analysis["rank_series"][3:]).all() and not np.isnan(analysis["rank_series"][:3]).any()
    assert not np.isnan(analysis["voice_series"][:3]).any()


def test_voice_entry_rule_and_identity_follows_rank():
    rows = [[0, 1, 2, 3, 4, 5]] * 3 + [[0, 1, 2, 3, 4, 5, 6]] * 3 + [[0, 1, 2, 3, 4, 5, 7]] * 4
    rng = np.random.default_rng(1)
    rank_ids = np.full((10, 7), -1)
    for f, row in enumerate(rows):
        rank_ids[f, :len(row)] = rng.permutation(row)
    slot_body, spans = sb.assign_voices(rank_ids)
    assert [(b, f0, f1) for _, b, f0, f1 in spans if b >= 6] == [(6, 3, 6), (7, 6, 10)]
    assert {s for s, b, _, _ in spans if b >= 6} == {6}
    assert (slot_body[6, :3] == -1).all() and (slot_body[6, 3:6] == 6).all() and (slot_body[6, 6:] == 7).all()
    for body in range(6):
        slots = {s for s, b, _, _ in spans if b == body}
        assert len(slots) == 1


def test_rank_ids_rank_by_size_then_identity():
    sizes = [{5: 30, 2: 30, 9: 50}]
    ids, rs = sb.rank_table(sizes)
    assert ids[0, :3].tolist() == [9, 2, 5] and rs[0, :3].tolist() == [50, 30, 30]


def test_find_bodies_does_not_merge_far_blobs_and_ignores_sparse():
    pos = np.concatenate([blob(300, (0, 0)), blob(150, (40, 0)), np.random.default_rng(2).uniform(-300, 300, (100, 2))])
    labels = sb.find_bodies(pos)
    assert len(set(labels[:300])) == 1 and len(set(labels[300:450])) == 1 and labels[0] != labels[300]
    assert (labels[450:] == -1).sum() > 90
    assert set(sb.find_bodies(blob(10, (0, 0)))) == {-1}


def test_phrase_bars_and_flags():
    assert sb.phrase_bars(4.9) == 2 and sb.phrase_bars(0.2) == 1 and sb.phrase_bars(9.1) == 3
    assert sb.duration_flags(0.5, 80)
    assert sb.duration_flags(30, 80)
    assert not sb.duration_flags(4.9, 80)


def test_voice_events_deterministic_and_mapped():
    P, alive, typ = planted_run(frames=40, drift=0.1)
    analysis = sb.analyse(P, alive, typ)
    a = sb.voice_events(analysis, 8.0, 2, seed=4738)
    assert a and a == sb.voice_events(analysis, 8.0, 2, seed=4738)
    assert a != sb.voice_events(analysis, 8.0, 2, seed=1)
    assert all(e[4] == "body" and -1 <= e[5] <= 1 and 0 <= e[6] <= 1 and 0 <= e[8] <= 1 for e in a)
    bar = 4 * 60.0 / sm.BPM
    assert min(e[0] for e in a) >= 0 and max(e[0] for e in a) < 40 / 8.0 + sb.FADE_S + bar


def test_short_segments_stay_silent_and_entry_fades_in():
    P, alive, typ = planted_run(frames=40, windows=[(300, (0, 0), 0, 40), (200, (60, 0), 0, 40), (120, (0, 60), 20, 22)])
    analysis = sb.analyse(P, alive, typ)
    assert any(f1 - f0 < sb.MIN_VOICE_FRAMES for _, _, f0, f1 in analysis["spans"])
    events = sb.voice_events(analysis, 8.0, 1)
    assert {e[4] for e in events} == {"body"}
    first = min(events)
    assert first[3] < max(e[3] for e in events)


def test_render_voices_finite_and_stereo():
    P, alive, typ = planted_run(frames=40, drift=0.1)
    analysis = sb.analyse(P, alive, typ)
    audio, events, bars = sb.body_audio(analysis, 40, 5, 8000, 40 * 5 / 8.0 - 4 / 8.0)
    assert audio.shape[1] == 2 and np.isfinite(audio).all() and np.abs(audio).max() > 0 and bars >= 1
    again, _, _ = sb.body_audio(analysis, 40, 5, 8000, 40 * 5 / 8.0 - 4 / 8.0)
    assert np.array_equal(audio, again)


def test_cli_bodies_layer_adds_voices_and_default_unchanged(tmp_path):
    P, alive, typ = planted_run(frames=30, drift=0.1)
    typ = np.concatenate([typ, [sm.GAS]])
    P = np.concatenate([P, np.zeros((30, 1, 2))], axis=1)
    alive = np.ones(P.shape[:2], bool)
    np.savez(tmp_path / "run_30.npz", P=P, alive=alive, typ=typ)
    base = [sys.executable, "scripts/sim_music.py", "--src", str(tmp_path / "run_30.npz"), "--interp", "2"]
    subprocess.run(base + ["--wav", str(tmp_path / "plain.wav")], check=True, capture_output=True)
    done = subprocess.run(base + ["--wav", str(tmp_path / "bodies.wav"), "--bodies", "--bodies-json", str(tmp_path / "b.json")],
                          check=True, capture_output=True, text=True)
    assert "FINISHED" in done.stdout and (tmp_path / "bodies.wav").stat().st_size == (tmp_path / "plain.wav").stat().st_size
    info = json.loads((tmp_path / "b.json").read_text())["summary"]
    assert info["fraction_frames_with_at_least_7"] == 0.0 and info["lifetimes"]["1"]["all"]["count"] >= 1
    assert (tmp_path / "bodies.wav").read_bytes() != (tmp_path / "plain.wav").read_bytes()


def test_neighbour_threshold_boundary_min_body_and_attach(monkeypatch):
    tight = lambda n: np.random.default_rng(3).uniform(0, 0.1, (n, 2))
    assert (sb.find_bodies(tight(32)) >= 0).all()
    assert (sb.find_bodies(tight(31)) == -1).all()
    monkeypatch.setattr(sb, "MIN_BODY", 40)
    assert (sb.find_bodies(tight(32)) == -1).all()
    monkeypatch.undo()
    line = np.stack([np.arange(40) * 0.05, np.zeros(40)], 1)
    count = cKDTree(line).query_ball_point(line, sb.LINK, return_length=True) - 1
    assert (count <= sb.MIN_NEIGHBOURS).any() and (count > sb.MIN_NEIGHBOURS).any()
    assert (sb.find_bodies(line) >= 0).all()
    far = np.concatenate([tight(32), [[2.6, 0.0]]])
    assert sb.find_bodies(far)[-1] == -1


def test_slot_is_reused_when_body_returns():
    rank_ids = np.full((3, 7), -1)
    rank_ids[0, :3] = [0, 1, 2]
    rank_ids[1, :1] = [2]
    rank_ids[2, :3] = [1, 0, 2]
    slot_body, _ = sb.assign_voices(rank_ids)
    assert slot_body[:3, 0].tolist() == [0, 1, 2]
    assert slot_body[:3, 2].tolist() == [0, 1, 2]


def test_system_centre_ignores_dead_particles():
    P, alive, typ = planted_run(frames=4)
    extra = np.full((4, 50, 2), 5000.0)
    P2 = np.concatenate([P, extra], axis=1)
    alive2 = np.concatenate([alive, np.zeros((4, 50), bool)], axis=1)
    typ2 = np.concatenate([typ, np.full(50, sm.SOLID)])
    analysis = sb.analyse(P2, alive2, typ2)
    expected = np.linalg.norm(P[2][:400].mean(axis=0) - P[2].mean(axis=0))
    assert analysis["rank_series"][0, sb.METRICS.index("distance"), 2] == pytest.approx(expected)
    assert (analysis["rank_sizes"][:, :3] == [400, 200, 100]).all()


def test_summary_survives_a_run_with_no_bodies():
    P = np.random.default_rng(4).uniform(-500, 500, (6, 80, 2))
    analysis = sb.analyse(P, np.ones((6, 80), bool), np.full(80, sm.SOLID))
    info = sb.summary(analysis, 8.0, 0.75)
    assert info["fraction_frames_with_at_least_7"] == 0.0 and info["lifetimes"][1]["all"] is None

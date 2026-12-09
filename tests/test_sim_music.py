import shutil
import subprocess
import wave

import numpy as np
import pytest

from scripts import sim_music as sm


def synthetic_run(frames=80, n=120, seed=0):
    rng = np.random.default_rng(seed)
    start = rng.uniform(-20, 20, (n, 2))
    centres = np.repeat(rng.uniform(-6, 6, (4, 2)), n // 4, axis=0)
    end = centres + rng.normal(0, 0.1, (n, 2))
    gas0 = rng.uniform(-5, 5, (n, 2))
    gas1 = rng.uniform(-20, 20, (n, 2))
    P = np.empty((frames, 2 * n, 2))
    for f in range(frames):
        u = (f / (frames - 1)) ** 2 * (3 - 2 * f / (frames - 1))
        P[f, :n] = start + u * (end - start)
        P[f, n:] = gas0 + u * (gas1 - gas0)
    typ = np.array([sm.SOLID] * n + [sm.GAS] * n)
    return P, np.ones((frames, 2 * n), bool), typ


@pytest.fixture(scope="module")
def run_axes():
    return sm.axes_from_run(*synthetic_run())


def test_solid_contact_fraction():
    assert sm.solid_contact_fraction(np.array([[0.0, 0.0], [0.5, 0.0], [50.0, 0.0]])) == pytest.approx(2 / 3)
    assert sm.solid_contact_fraction(np.array([[0.0, 0.0]])) == 0.0


def test_interpolate_index():
    out = sm.interpolate_index(np.array([0.0, 1.0, 0.0]), 5)
    assert len(out) == 11 and out[5] == 1.0 and out[1] == pytest.approx(0.2)


def test_axes_cover_full_range(run_axes):
    axes, frozen = run_axes
    assert frozen == []
    for k in sm.AXES:
        assert axes[k].min() < 0.05 and axes[k].max() > 0.9


def test_rank_normalise_does_not_saturate_and_guards_constants():
    x = np.cumsum(np.random.default_rng(1).normal(size=500)) ** 3
    out, frozen = sm.rank_normalise(x)
    occupancy = np.bincount(np.minimum((out * 5).astype(int), 4), minlength=5) / len(out)
    assert not frozen and occupancy.min() > 0.15 and occupancy.max() < 0.25
    out, frozen = sm.rank_normalise(np.full(100, 3.0))
    assert frozen and np.all(out == 0.5)


def test_hysteresis_prevents_flicker():
    wobble = 0.4 + 0.02 * np.tile([1, -1], 50)
    assert len(set(sm.hysteresis(wobble, 5))) == 1
    plain = np.minimum((wobble * 5).astype(int), 4)
    assert np.abs(np.diff(plain)).sum() > 10
    assert list(sm.hysteresis([0.5, 0.5, 0.9, 0.0, 0.9, 0.0, 0.5], 5, hold=2)) == [2] * 7
    ramp = sm.hysteresis(np.linspace(0, 1, 200), 5)
    assert list(ramp) == sorted(ramp) and ramp[0] == 0 and ramp[-1] == 4


def test_quantisation_stays_in_mode():
    for mode in range(5):
        notes = sm.quantise_degree(np.arange(-7, 17), mode)
        assert all((int(m) - sm.ROOT_MIDI) % 12 in sm.MODES[mode] for m in notes)


def test_fragment_bank_deterministic():
    assert sm.fragment_bank(4738) == sm.fragment_bank(4738)
    assert sm.fragment_bank(4738) != sm.fragment_bank(1)


def test_events_deterministic_and_layers_follow_layer_axis(run_axes):
    axes = {k: sm.interpolate_index(v, 5) for k, v in run_axes[0].items()}
    a = sm.note_events(axes, 40)
    assert a == sm.note_events(axes, 40) and a != sm.note_events(axes, 40, seed=1)
    flat = {k: np.full(1600, 0.5) for k in sm.AXES}
    low, high = dict(flat, layers=np.zeros(1600)), dict(flat, layers=np.ones(1600))
    assert len(sm.note_events(low, 40)) < len(sm.note_events(high, 40))
    ramp = np.linspace(0, 1, 40)
    caps = sm.hysteresis(ramp, 5) + 1
    assert list(caps) == sorted(caps)


def test_render_stereo_loudness_varies_and_wav_length(run_axes, tmp_path):
    axes = {k: sm.interpolate_index(v, 5) for k, v in run_axes[0].items()}
    fps, sr = 40, 8000
    duration = len(axes["harmony"]) / fps
    events = sm.note_events(axes, fps)
    audio = sm.render(events, sr, duration)
    assert audio.shape == (round(duration * sr), 2)
    assert np.abs(audio).max() <= 0.95 + 1e-9
    assert not np.allclose(audio[:, 0], audio[:, 1])
    assert sm.loudness_range_db(audio, sr) > 3
    assert np.array_equal(audio, sm.render(events, sr, duration))
    path = tmp_path / "a.wav"
    sm.write_wav(path, audio, sr)
    with wave.open(str(path)) as w:
        assert w.getnframes() == len(audio) and w.getnchannels() == 2


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg")
def test_mux(tmp_path):
    video = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=40:d=1",
                    "-pix_fmt", "yuv420p", str(video)], check=True)
    wav = tmp_path / "a.wav"
    sm.write_wav(wav, np.zeros((8000, 2)), 8000)
    out = tmp_path / "o.mp4"
    sm.mux(video, wav, out)
    assert abs(sm.media_duration(out) - 1.0) < 0.05


def test_core_count_and_marker_fire():
    rng = np.random.default_rng(0)
    dense = rng.normal(0, 0.2, (400, 2))
    sparse = rng.uniform(-50, 50, (400, 2))
    P = np.stack([sparse, dense])
    typ = np.full(400, sm.GAS)
    count = sm.core_count_series(P, np.ones((2, 400), bool), typ)
    assert count[0] == 0 and count[1] > 100
    fps = 10
    series = np.concatenate([np.zeros(20), np.full(300, 150.0)])
    assert sm.marker_times(series, fps) == [2.0]


def test_marker_rearm_and_gap():
    fps = 10
    series = np.concatenate([np.full(10, 150.0), np.full(10, 70.0), np.full(10, 150.0),
                             np.full(10, 20.0), np.full(10, 150.0), np.zeros(200), np.full(10, 150.0)])
    assert sm.marker_times(series, fps) == [0.0, 25.0]


def test_marker_events_added(run_axes):
    axes = {k: sm.interpolate_index(v, 5) for k, v in run_axes[0].items()}
    core = np.zeros(len(axes["harmony"]))
    core[100:] = 200
    kinds = {e[4] for e in sm.note_events(axes, 40, core=core)}
    assert {"swell", "marker_bell"} <= kinds
    assert not {"swell", "marker_bell"} & {e[4] for e in sm.note_events(axes, 40)}


def test_load_run_cumulative_and_concatenated(tmp_path):
    P, alive, typ = synthetic_run(frames=20)
    np.savez(tmp_path / "video_frames_100.npz", P=P[:10], alive=alive[:10], typ=typ)
    np.savez(tmp_path / "video_frames_200.npz", P=P, alive=alive, typ=typ)
    paths = sm.expand_sources([str(tmp_path / "video_frames_*.npz")])
    out = sm.load_run(paths)
    assert len(out[0]) == 20 and "cumulative" in out[3]
    np.savez(tmp_path / "video_frames_300.npz", P=P + 1, alive=alive, typ=typ)
    out = sm.load_run(sm.expand_sources([str(tmp_path / "video_frames_*0.npz")]))
    assert len(out[0]) == 40 and out[3] == "concatenated"


def flat_axes(n=1600, **kw):
    axes = {k: np.full(n, 0.5) for k in sm.AXES}
    axes.update(kw)
    return axes


def test_detect_events_known_spike_and_burst():
    saved_fps = 8.0
    core = np.zeros(400)
    core[150:] = 500
    ejection = np.full(400, 0.5) + 0.01 * np.sin(np.arange(400))
    ejection[300:303] += 8
    events = sm.detect_events(core, ejection, saved_fps)
    got = {kind: t * saved_fps for t, kind, _ in events}
    assert abs(got["density-spike"] - 150) <= 1 and abs(got["ejection-burst"] - 300) <= 1
    assert all(0 <= s_ <= 1 for _, _, s_ in events)
    assert len(events) == 2


def test_detect_events_none_on_smooth_run():
    x = np.arange(400.0)
    assert sm.detect_events(x * 2, 0.5 + 0.001 * x, 8.0) == []
    assert sm.detect_events(np.zeros(400), np.zeros(400), 8.0) == []


def test_ejection_series_sees_escaping_particles():
    P, alive, typ = synthetic_run(frames=6)
    quiet = sm.ejection_series(P, alive, typ)
    P2 = P.copy()
    P2[4:, :5, 0] += 200.0
    burst = sm.ejection_series(P2, alive, typ)
    assert burst[4] > quiet[4] + 1


def test_riser_starts_lookahead_before_event_and_dip():
    axes = flat_axes()
    cues = [(30.0, "density-spike", 1.0), (20.0, "ejection-burst", 1.0)]
    events = sm.note_events(axes, 40, cues=cues, lookahead=2.0)
    risers = sorted(e for e in events if e[4] == "riser")
    assert [round(e[0], 6) for e in risers] == [18.0, 28.0]
    assert any(e[4] == "impact_density" and e[0] == 30.0 for e in events)
    assert any(e[4] == "impact_ejection" and e[0] == 20.0 for e in events)
    assert not [e for e in events if e[4] in sm.LAYERS and 30.0 - sm.DIP_S <= e[0] < 30.0]
    assert events == sm.note_events(axes, 40, cues=cues, lookahead=2.0)


def test_marker_is_louder_than_typical_notes_and_timed():
    axes = flat_axes()
    core = np.zeros(1600)
    core[800:] = 200
    events = sm.note_events(axes, 40, core=core)
    swell = [e for e in events if e[4] == "swell"][0]
    assert swell[0] == 20.0
    others = [e[3] for e in events if e[4] in sm.LAYERS]
    assert swell[3] > np.median(others)


def test_airiness_inversion_dark_when_compact():
    dark = sm.note_events(flat_axes(airiness=np.zeros(1600)), 40)
    airy = sm.note_events(flat_axes(airiness=np.ones(1600)), 40)
    mean_pitch = lambda ev: np.mean([e[2] for e in ev if e[4] in ("pulse", "arpeggio", "bell")])
    assert mean_pitch(dark) < mean_pitch(airy)
    assert {e[6] for e in dark} == {0.0} and {e[6] for e in airy} == {1.0}
    bass = lambda ev: np.mean([e[3] for e in ev if e[4] == "bass"])
    assert bass(dark) > bass(airy)


def strength_table(n=400, **peaks):
    out = {k: np.zeros(n) for k in sm.KINDS}
    for kind, (lo, hi, level) in peaks.items():
        out[kind.replace("_", "-")][lo:hi] = level
    return out


def test_scene_selector_strength_wins_and_blends():
    weak = sm.select_scene(sm.scene_strengths(strength_table(ejection_burst=(100, 200, 0.5))))
    strong = sm.select_scene(sm.scene_strengths(strength_table(ejection_burst=(100, 200, 0.95))))
    assert sm.SCENES[strong[0][150]] == "ejection-scatter" and sm.SCENES[weak[0][150]] == "ejection-scatter"
    n = 1600
    ejection = sm.SCENES.index("ejection-scatter")
    half = sm.note_events(flat_axes(n), 40, scenes=(np.full(n, ejection), np.full(n, 0.5)))
    assert all(e[6] == pytest.approx(0.7) for e in half)
    assert weak[1][150] == pytest.approx(0.5) and strong[1][150] == pytest.approx(0.95)
    clash = sm.select_scene(sm.scene_strengths(strength_table(ejection_burst=(100, 200, 0.4),
                                                              core_collapse_onset=(100, 200, 0.9))))
    assert sm.SCENES[clash[0][150]] == "collapse"
    assert sm.SCENES[strong[0][10]] == "calm-drift"


def test_scene_selector_hysteresis_and_range():
    n = 400
    wobble = strength_table(n)
    wobble["ejection-burst"] = 0.5 + 0.04 * np.tile([1, -1], n // 2)
    wobble["core-collapse-onset"] = 0.5 - 0.04 * np.tile([1, -1], n // 2)
    scores = sm.scene_strengths(wobble)
    assert (np.argmax(scores, axis=0)[1:] != np.argmax(scores, axis=0)[:-1]).sum() > 100
    scene, _ = sm.select_scene(scores)
    assert (scene[1:] != scene[:-1]).sum() == 1 and scene[-1] != sm.SCENES.index("neutral")
    with pytest.raises(ValueError):
        sm.select_scene(np.full((len(sm.SCENES), 10), 1.5))
    bad = strength_table()
    bad["clump-merger"][5] = -0.2
    with pytest.raises(ValueError):
        sm.check_strengths(bad)
    with pytest.raises(ValueError):
        sm.check_scene_length(strength_table(10), 20)


def test_blend_pulls_airiness_toward_preset_and_neutral_is_identity():
    axes = flat_axes(activity=np.ones(1600))
    n = 1600
    ejection = sm.SCENES.index("ejection-scatter")
    full = sm.note_events(axes, 40, scenes=(np.full(n, ejection), np.full(n, 1.0)))
    off = sm.note_events(axes, 40, scenes=(np.full(n, ejection), np.zeros(n)))
    assert {e[6] for e in full} == {0.9} and {e[6] for e in off} == {0.5}
    bars = lambda ev: sorted({round(e[0], 6) for e in ev if e[4] == "drone"})
    scened = sm.note_events(axes, 40, scenes=(np.full(n, sm.SCENES.index("neutral")), np.zeros(n)))
    assert scened == sm.note_events(axes, 40)
    assert max(e[0] for e in scened) < n / 40


def test_tempo_factor_clamp_and_no_scene():
    assert sm.tempo_factor(0.0) == pytest.approx(0.9) and sm.tempo_factor(1.0) == pytest.approx(1.1)
    assert sm.tempo_factor(0.5) == pytest.approx(1.0)
    fast = dict(tempo=1.05)
    assert sm.tempo_factor(1.0, fast, 1.0) == 1.1 and sm.tempo_factor(0.0, dict(tempo=0.8), 1.0) == 0.9
    assert sm.tempo_factor(0.5, fast, 1.0) == pytest.approx(1.05)


def test_later_dip_keeps_marker_and_earlier_impact():
    axes = flat_axes()
    core = np.zeros(1600)
    core[800:] = 200
    cues = [(19.9, "ejection-burst", 1.0), (20.1, "density-spike", 1.0)]
    kinds = [e[4] for e in sm.note_events(axes, 40, core=core, cues=cues, lookahead=2.0)]
    assert "swell" in kinds and "marker_bell" in kinds and "impact_ejection" in kinds and "impact_density" in kinds
    events = sm.note_events(axes, 40, core=core, cues=cues, lookahead=2.0)
    assert any(e[4] == "swell" and e[0] == 20.0 for e in events)
    assert any(e[4] == "impact_ejection" and e[0] == 19.9 for e in events)


def test_lookahead_validation_and_cue_beyond_duration():
    with pytest.raises(ValueError):
        sm.note_events(flat_axes(), 40, cues=[(10.0, "density-spike", 1.0)], lookahead=0.0)
    events = sm.note_events(flat_axes(), 40, cues=[(500.0, "density-spike", 1.0)], lookahead=2.0)
    audio = sm.render(events, 8000, 40.0)
    assert np.isfinite(audio).all()
    for look in (0.0, -1.0, sm.DIP_S):
        with pytest.raises(ValueError):
            sm.note_events(flat_axes(), 40, cues=[(10.0, "density-spike", 1.0)], lookahead=look)
    short = sm.note_events(flat_axes(), 40, cues=[(1.0, "density-spike", 1.0)], lookahead=2.0)
    assert np.isfinite(sm.render(short, 8000, 40.0)).all()


def test_scene_changes_events_and_load_events_roundtrip(tmp_path):
    axes = flat_axes()
    n = len(axes["harmony"])
    none = sm.note_events(axes, 40)
    collapse = (np.full(n, sm.SCENES.index("collapse")), np.full(n, 1.0))
    scened = sm.note_events(axes, 40, scenes=collapse)
    phrygian = lambda ev: all((e[2] - sm.ROOT_MIDI) % 12 in sm.MODES[0] for e in ev if e[4] in sm.LAYERS)
    assert phrygian(scened) and not phrygian(none)
    assert scened == sm.note_events(axes, 40, scenes=collapse)
    (tmp_path / "e.json").write_text('[{"frame": 80, "kind": "density-spike", "strength": 0.8}]')
    np.savez(tmp_path / "s.npz", **{"density-spike": np.linspace(0, 1, 100)})
    events, strengths = sm.load_events(tmp_path / "e.json", tmp_path / "s.npz", 8.0)
    assert events == [(10.0, "density-spike", 0.8)] and set(strengths) == set(sm.KINDS)
    with pytest.raises(ValueError, match="length"):
        sm.load_events(tmp_path / "e.json", tmp_path / "s.npz", 8.0, n_frames=50)
    (tmp_path / "k.json").write_text('[{"frame": 8, "kind": "bogus", "strength": 0.5}]')
    with pytest.raises(ValueError, match="kinds"):
        sm.load_events(tmp_path / "k.json", tmp_path / "s.npz", 8.0)
    np.savez(tmp_path / "bad.npz", **{"density-spike": np.full(100, 2.0)})
    with pytest.raises(ValueError):
        sm.load_events(tmp_path / "e.json", tmp_path / "bad.npz", 8.0)


def test_scene_margin_blocks_marginal_candidates():
    marginal = strength_table(ejection_burst=(0, 400, 0.25 + 0.02))
    scene, _ = sm.select_scene(sm.scene_strengths(marginal))
    assert set(scene) == {sm.SCENES.index("neutral")}
    clear = strength_table(ejection_burst=(0, 400, 0.45))
    scene, _ = sm.select_scene(sm.scene_strengths(clear))
    assert scene[-1] == sm.SCENES.index("ejection-scatter")

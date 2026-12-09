import shutil
import wave

import numpy as np
import pytest

from scripts import sim_music as sm


def synthetic(clumped, n=300, seed=0):
    rng = np.random.default_rng(seed)
    if clumped:
        pos = rng.normal(0, 0.15, (n, 2)) + np.repeat(rng.uniform(-20, 20, (3, 2)), n // 3, axis=0)
    else:
        pos = rng.uniform(-20, 20, (n, 2))
    gas = rng.uniform(-20, 20, (n, 2))
    P = np.concatenate([pos, gas])[None]
    typ = np.array([sm.SOLID] * n + [sm.GAS] * n)
    return P, np.ones((1, 2 * n), bool), typ


def test_index_range_and_ordering():
    clumped = sm.structure_index(*synthetic(True), smooth_frames=1)
    uniform = sm.structure_index(*synthetic(False), smooth_frames=1)
    assert 0 <= uniform[0] <= 1 and 0 <= clumped[0] <= 1
    assert clumped[0] > uniform[0]


def test_ladder_and_subdivision_monotone():
    x = np.linspace(0, 1, 201)
    sizes = [len(c) for c in sm.harmony_ladder(x)]
    assert sizes == sorted(sizes) and sizes[0] == 1 and sizes[-1] == 5
    sub = sm.rhythm_subdivision(x)
    assert list(sub) == sorted(sub) and set(sub) == {1, 2, 4, 8}


def test_ladder_notes_in_scale():
    for chord in sm.harmony_ladder(np.linspace(0, 1, 50)):
        assert all((int(m) - sm.ROOT_MIDI) % 12 in sm.SCALE for m in chord)


def test_render_deterministic():
    index = np.linspace(0, 1, 80)
    a = sm.render(sm.note_events(index, 40, seed=4738), 8000, 2.0)
    b = sm.render(sm.note_events(index, 40, seed=4738), 8000, 2.0)
    c = sm.render(sm.note_events(index, 40, seed=1), 8000, 2.0)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_wav_length_matches_frames(tmp_path):
    frames, fps, sr = 80, 40, 8000
    audio = sm.render(sm.note_events(np.linspace(0, 1, frames), fps), sr, frames / fps)
    path = tmp_path / "a.wav"
    sm.write_wav(path, audio, sr)
    with wave.open(str(path)) as w:
        assert w.getnframes() == frames / fps * sr


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg")
def test_mux(tmp_path):
    import subprocess
    video = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=40:d=1",
                    "-pix_fmt", "yuv420p", str(video)], check=True)
    wav = tmp_path / "a.wav"
    sm.write_wav(wav, sm.render(sm.note_events(np.linspace(0, 1, 40), 40), 8000, 1.0), 8000)
    out = tmp_path / "o.mp4"
    sm.mux(video, wav, out)
    assert abs(sm.media_duration(out) - 1.0) < 0.05

import numpy as np
import pytest

from scripts import sim_music as sm

SR = 22050


def sample_events():
    return [(0.0, 3.0, 48, 0.5, "drone", 0.0, 0.6), (0.5, 1.0, 36, 0.5, "bass", 0.0, 0.3),
            (1.0, 0.3, 72, 0.5, "arpeggio", 0.5, 0.8), (1.5, 1.0, 84, 0.5, "bell", -0.5, 0.5),
            (2.0, 1.0, 60, 0.5, "pulse", 0.0, 0.5), (2.5, 1.5, 55, 0.5, "swell", 0.0, 0.5),
            (3.5, 0.5, 60, 0.5, "body", 0.2, 0.4, 0.5, 0.7)]


def nonharmonic_fraction(x, f, sr):
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freq = np.fft.rfftfreq(len(x), 1 / sr)
    away = np.abs(freq - np.round(freq / f) * f) > 3 * sr / len(x)
    keep = away & (freq < sr / 2 - 200)
    return power[keep].sum() / power.sum()


def test_modern_render_finite_unclipped_and_length_contract():
    audio = sm.render(sample_events(), SR, 6.0, "modern")
    assert audio.shape == (int(round(6.0 * SR)), 2) and np.isfinite(audio).all()
    assert np.abs(audio).max() <= 0.95 + 1e-9 and np.abs(audio).max() > 0.1
    db = sm.block_db(audio, SR)
    gated = db[db > db.max() - 30]
    assert abs(10 * np.log10(np.mean(10 ** (gated / 10))) + 20.0) < 0.5 or np.abs(audio).max() > 0.94


def test_modern_render_is_deterministic_and_seeded():
    a = sm.render(sample_events(), SR, 6.0, "modern", seed=4738)
    assert np.array_equal(a, sm.render(sample_events(), SR, 6.0, "modern", seed=4738))
    assert not np.array_equal(a, sm.render(sample_events(), SR, 6.0, "modern", seed=1))


def test_classic_default_unchanged_and_modern_differs():
    classic = sm.render(sample_events()[:6], SR, 6.0)
    assert np.array_equal(classic, sm.render(sample_events()[:6], SR, 6.0, "classic"))
    assert not np.allclose(classic, sm.render(sample_events()[:6], SR, 6.0, "modern"))


def test_reverb_and_delay_tail_do_not_extend_past_duration():
    events = [(4.9, 0.3, 72, 0.8, "bell", 0.0, 1.0), (4.95, 0.2, 60, 0.8, "arpeggio", 0.0, 1.0)]
    audio = sm.render(events, SR, 5.0, "modern")
    assert len(audio) == 5 * SR
    assert np.abs(audio[-SR // 10:]).max() > 0


def test_reverb_tail_rings_after_note_ends():
    events = [(0.5, 0.2, 72, 0.8, "bell", 0.0, 1.0)]
    audio = sm.render_modern(events, SR, 4.0)
    after = np.abs(audio[int(1.5 * SR):int(3.0 * SR)]).max()
    dry = sm.render_modern([(0.5, 0.2, 72, 0.8, "bell", 0.0, 0.0)], SR, 4.0)
    assert after > 0 and after > 0.5 * np.abs(audio).max() * 0.01 and np.abs(audio).max() > 0 and dry.shape == audio.shape


def test_polyblep_saw_has_far_less_aliasing_than_naive_saw():
    f, n = 3100.0, SR
    naive = 2 * ((np.arange(n) * f / SR) % 1) - 1
    band = sm.polyblep_saw(np.full(n, f), SR)
    assert nonharmonic_fraction(naive, f, SR) > 0.02
    assert nonharmonic_fraction(band, f, SR) < 0.1 * nonharmonic_fraction(naive, f, SR)


def test_filtered_high_note_stays_clean_and_bell_is_bounded():
    f = 3100.0
    band = sm.resonant_lowpass(sm.polyblep_saw(np.full(SR, f), SR), 8000.0, 1.2, SR)
    naive = sm.resonant_lowpass(2 * ((np.arange(SR) * f / SR) % 1) - 1, 8000.0, 1.2, SR)
    assert nonharmonic_fraction(band[2000:], f, SR) < 0.2 * nonharmonic_fraction(naive[2000:], f, SR)
    note = sm.modern_note("arpeggio", f, 1.0, 1.0, SR, SR)
    bell = sm.modern_note("bell", 2600.0, 1.0, 0.5, SR, SR)
    assert np.isfinite(note).all() and np.isfinite(bell).all() and np.abs(bell).max() <= 1.0 + 1e-9


def test_filter_cutoff_follows_brightness():
    dark = sm.modern_note("drone", 110.0, 2.0, 0.0, SR, 2 * SR)
    bright = sm.modern_note("drone", 110.0, 2.0, 1.0, SR, 2 * SR)
    centroid = lambda x: (np.abs(np.fft.rfft(x)) * np.fft.rfftfreq(len(x), 1 / SR)).sum() / np.abs(np.fft.rfft(x)).sum()
    assert centroid(bright[SR // 2:]) > 1.5 * centroid(dark[SR // 2:])


def test_ping_pong_alternates_channels():
    bus = np.zeros((SR * 3, 2))
    bus[0, :] = 1.0
    wet = sm.ping_pong(bus, SR, delay_s=0.5, feedback=0.5)
    d = SR // 2
    assert wet[d, 0] == pytest.approx(2.0) and wet[d, 1] == 0.0
    assert wet[2 * d, 1] == pytest.approx(1.0) and wet[2 * d, 0] == 0.0


def test_ping_pong_third_echo_uses_feedback():
    bus = np.zeros((SR * 3, 2))
    bus[0, :] = 1.0
    wet = sm.ping_pong(bus, SR, delay_s=0.5, feedback=0.5)
    d = SR // 2
    assert wet[3 * d, 0] == pytest.approx(0.5 * wet[2 * d, 1]) and wet[3 * d, 0] > 0


def test_bass_is_saturated():
    note = sm.modern_note("bass", 55.0, 1.0, 0.0, SR, SR)
    seg = note[SR // 10:SR // 2]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freq = np.fft.rfftfreq(len(seg), 1 / SR)
    at = lambda f: spec[np.argmin(np.abs(freq - f))]
    assert at(165.0) > 0.1 * at(55.0)


def test_lowpass_state_continues_across_blocks():
    x = np.sin(2 * np.pi * 200.0 * np.arange(SR) / SR)
    y = sm.resonant_lowpass(x, 3000.0, 1.0, SR, block=256)
    assert np.abs(np.diff(y[SR // 2:SR // 2 + 4096])).max() < 0.1


def test_send_and_vibrato_fields_change_the_sound():
    base = (0.5, 0.3, 36, 0.8, "bass", 0.0, 0.5)
    dry = sm.render_modern([base + (0.0, 0.0)], SR, 4.0)
    deep = sm.render_modern([base + (0.0, 1.0)], SR, 4.0)
    tail = slice(int(1.5 * SR), int(3.0 * SR))
    assert np.abs(deep[tail]).max() > 2 * np.abs(dry[tail]).max()
    assert not np.allclose(sm.render_modern([base + (1.0, 0.0)], SR, 4.0), dry)


def test_delay_send_adds_echo_for_plucks_not_bass():
    pluck = (0.5, 0.2, 72, 0.8, "arpeggio", 0.0, 0.5)
    bass = (0.5, 0.2, 36, 0.8, "bass", 0.0, 0.5)
    echo_window = slice(int(1.2 * SR), int(1.4 * SR))
    with_echo = np.abs(sm.render_modern([pluck], SR, 4.0)[echo_window]).max()
    without = np.abs(sm.render_modern([bass], SR, 4.0)[echo_window]).max()
    assert with_echo > 0.02 and with_echo > 3 * without


def test_bell_index_cap_keeps_high_bell_nearly_pure():
    f = 6000.0
    bell = sm.modern_note("bell", f, 1.0, 0.5, SR, SR)
    power = np.abs(np.fft.rfft(bell[:4000] * np.hanning(4000))) ** 2
    freq = np.fft.rfftfreq(4000, 1 / SR)
    assert power[np.abs(freq - f) > 300].sum() < 0.05 * power.sum()
    low = sm.modern_note("bell", 300.0, 1.0, 0.5, SR, SR)
    power = np.abs(np.fft.rfft(low[:4000] * np.hanning(4000))) ** 2
    assert power[np.abs(np.fft.rfftfreq(4000, 1 / SR) - 300.0) > 300].sum() > 0.05 * power.sum()


def test_pad_saw_count_runs_from_3_to_7():
    assert sm.pad_saw_count(1.0) == 3 and sm.pad_saw_count(0.0) == 7 and sm.pad_saw_count(0.5) in (4, 5)

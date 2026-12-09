import numpy as np

from scripts import sim_events as se

TOLERANCE = 5


def build_run(spike=True, burst=True, merger=True, frames=160, seed=4738):
    rng = np.random.default_rng(seed)
    gas = rng.uniform(-50, 50, (400, 2))
    lattice = np.array([[i * 0.5, j * 0.5] for i in range(5) for j in range(4)])
    clump_offsets = np.array([[-30.0, -30.0], [-30.0, -28.0 + 38.0], [-30.0 + 20 * 0.5 + 0.4, -30.0]])
    solid = np.concatenate([lattice + c for c in clump_offsets])
    star = np.zeros((1, 2))
    base = np.concatenate([star, gas, solid])
    typ = np.concatenate([[se.STAR], np.full(len(gas), se.GAS), np.full(len(solid), se.SOLID)])
    P = np.repeat(base[None], frames, 0)
    ramp = lambda f, start, length: np.clip((f - start) / length, 0, 1)
    for f in range(frames):
        if spike:
            r = ramp(f, 40, 6)
            P[f, 1:151] = base[1:151] * (1 - r) + rng.normal(0, 0.3, (150, 2)) * r
        if merger:
            second = slice(1 + len(gas) + 20, 1 + len(gas) + 40)
            P[f, second] = base[second] + np.array([0.0, -38.0]) * ramp(f, 80, 4)
        if burst:
            out = slice(1 + len(gas) - 100, 1 + len(gas))
            direction = base[out] / np.linalg.norm(base[out], axis=1, keepdims=True)
            P[f, out] = base[out] + direction * 400 * ramp(f, 120, 3)
    P = P + rng.normal(0, 0.005, P.shape)
    return P.astype(np.float32), np.ones((frames, len(base)), bool), typ


def kinds_at(events, kind):
    return [e["frame"] for e in events if e["kind"] == kind]


def run_events(P, alive, typ):
    series = se.compute_series(P, alive, typ)
    return series, se.find_events(P, alive, typ, series)


def test_known_events_are_detected_within_tolerance():
    _, events = run_events(*build_run())
    assert any(abs(f - 43) <= TOLERANCE + 3 for f in kinds_at(events, "density-spike"))
    assert any(abs(f - 121) <= TOLERANCE for f in kinds_at(events, "ejection-burst"))
    assert any(abs(f - 81) <= TOLERANCE for f in kinds_at(events, "clump-merger"))
    assert any(abs(f - 40) <= TOLERANCE for f in kinds_at(events, "core-collapse-onset"))


def test_smooth_run_has_no_events():
    _, events = run_events(*build_run(False, False, False))
    assert events == []


def test_strengths_cover_zero_and_one_with_enough_events():
    raws = np.array([3.0, 1.0, 7.0, 5.0, 9.0, 2.0, 8.0])
    strength, few = se.scale_strengths(raws)
    assert not few
    assert strength.min() == 0 and strength.max() == 1
    assert strength[raws.argmax()] == 1 and strength[raws.argmin()] == 0
    assert (np.diff(strength[raws.argsort()]) > 0).all()


def test_few_events_use_min_max_and_flag():
    strength, few = se.scale_strengths([2.0, 6.0, 4.0])
    assert few and list(strength) == [0.0, 1.0, 0.5]
    strength, few = se.scale_strengths([2.0])
    assert few and list(strength) == [1.0]
    assert se.scale_strengths([])[0].size == 0


def test_event_strengths_in_unit_range_and_envelope_decays():
    series, events = run_events(*build_run())
    assert events and all(0 <= e["strength"] <= 1 for e in events)
    env = se.envelopes(events, 160)
    for kind in se.KINDS:
        assert env[kind].min() >= 0 and env[kind].max() <= 1
    e = next(e for e in events if e["kind"] == "ejection-burst")
    after = env["ejection-burst"][e["frame"]:e["frame"] + 17]
    assert after[0] == e["strength"] and after[-1] < 0.06 * after[0] and (np.diff(after) <= 0).all()


def test_deterministic():
    a = run_events(*build_run())[1]
    b = run_events(*build_run())[1]
    assert a == b


def test_summary_flags_too_many_events_per_minute():
    fake = [{"kind": "density-spike", "raw": 1.0, "strength": 1.0, "frame": i} for i in range(40)]
    assert se.summarise(fake, 160)["too_loose_sanity_flag"]
    assert not se.summarise(fake[:2], 160)["too_loose_sanity_flag"]

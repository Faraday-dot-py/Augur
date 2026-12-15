# Code-music platforms survey for sim-driven sonification

Curiosity research note, 2026-12-09. No pre-registered prediction, no verdict. Research only: no code changed, nothing installed, no Polaris/GPU use.

Verification key: [V] = read from a fetched page/API this session; [S] = from a web-search snippet only; [U] = unverified (my background knowledge, not checked). Release dates are "latest release on that page on 2026-12-09".

## What exists in the sim outputs (checked in /home/awebb/Research/Augur-clumping/scripts)

- clump_run.py:66-75 and :210-212: traj.npz holds per-saved-frame stacks of P (frames x particles x 2; positions are 2D, not 3D), V, M, density, A_* force arrays, n_h/n_contact/n_gas neighbour counts, alive (frames x particles), tick; typ is stored once per particle (not per frame), values STAR/SOLID/GAS. [V]
- result.json (clump_run.py:122-130): largest_clump_fraction, largest_clump_mass, density_contrast, alive_light are only {start, end} pairs, not time series. momentum_drift is a single max momentum drift, not an energy drift. [V]
- Consequence: any per-frame music needs per-frame metrics recomputed from traj.npz (kinetic energy from V and M is trivial numpy; per-frame clump fraction needs clump_metrics.largest_clump_fraction, which is torch-based and takes a state dict, clump_metrics.py:19-32). Energy drift per frame is not stored. [V]
- Local environment: ffmpeg present; numpy and scipy importable; mido, pretty_midi, pyo, soundfile not installed; fluidsynth and sox not found on PATH. [V, checked with which/import]

## Pilot answers applied (2026-12-09)

1. Offline render into mp4, not live. Batch/headless ranked first; Tone.js/Strudel demoted to optional.
2. Music must evolve: sparse and simple early, richer harmony, rhythm and density as structure forms. Three design options in section (3b).
3. First source: the clumping star disk. Checked locally (python/numpy, read-only, 2026-12-09):
   - /home/awebb/polaris-mcp-files/clump_disk/video_frames_20000.npz: P (667, 10001, 2), alive (667, 10001), typ (10001,). No V, M or density. 667 frames over 20000 ticks.
   - /home/awebb/polaris-mcp-files/clump/star_disk/traj.npz (3000 ticks, args n=10000, seed 4738): P, V, M, density, n_h, n_contact, n_gas, alive; 301 frames.
   - typ counts: 5000 of type 0, 5000 of type 1, 1 of type 2. Constants SOLID=0, GAS=1, STAR=2 (scripts/clump_ref.py:9, clump_render_wide_slow.py:12): 5000 solids, 5000 gas, 1 central star. [V]
   - Clump reach in clump_metrics.py:21 is 2*radius + cohesion_width = 0.6 for the star_disk args (radius 0.25, width 0.1); the clump_disk run's params were not checked [U].
   - Per-frame quantities computable from the video_frames file alone (P, alive, typ): clump count and size distribution (scipy cKDTree pairs at reach, connected components on the 5000 solids), largest-clump fraction, mean speed (frame-to-frame displacement of P over tick gap, a proxy not true velocity), radial spread of gas (std of distance from the star), gas density spread (spread of per-particle neighbour counts from cKDTree), nearest-neighbour distance stats, alive count. KE needs V and M: only in traj.npz, not video_frames.
   - Not inspected: that the files contain meaningful clumping by frame (no analysis run, per scope).

## (1) Comparison table

| Platform | What / language | Runs | Sound production | Offline render to wav | Licence | Maintenance (latest release seen) | Learning cost for us |
|---|---|---|---|---|---|---|---|
| Strudel | Tidal port, JavaScript patterns | Browser (REPL); Node use not documented officially | Web Audio synths + samples | Browser "export" tab renders and downloads audio [V faq]; chunked faster wav export merged (PR 2093) [S]; community CLI/Node renderers exist (rustel, strudel-music skill) [S, unverified quality] | AGPL-3.0 [V] | Very active: commit 2026-12-09, 1.3.0 mentioned 2026-12-06 [V codeberg.org/uzu/strudel] | Low for patterns; high friction to feed numpy data (must serialise to JSON/JS, no headless story) |
| TidalCycles | Haskell pattern DSL | Desktop; needs SuperCollider/SuperDirt | SuperDirt samples/synths | None built in; record SuperDirt output [U] | GPL-3.0 [V] | Moved to codeberg.org/uzu/tidal; 1.10.x on Hackage [S] | High (Haskell + SC install), poor fit |
| Sonic Pi | Ruby-like DSL | Desktop GUI; headless "never officially supported" [S] | scsynth synths + samples | GUI record button; OSC/sonic-pi-tool `record` exist but unconfirmed on v5 [S] | AGPL-3.0 [V repo page] | v5.0.0 2026-08-07 [V] | Low to start; awkward to drive from Python/batch |
| SuperCollider | sclang + scsynth | Desktop, headless | Synthesis (UGens), samples | Yes: Non-Realtime mode, Score.recordNRT writes a wav from a score [V doc.sccode.org] | GPL-3 [U] | 3.14.1 2025-11-24 [V] | High (own language, install size) but most powerful |
| Faust | Functional DSP language | Compile to C++/WASM/plugins; faust2* wrappers | DSP you write | Compile to a command-line file processor [U: faust2sndfile, not verified] | GPL compiler, permissive output exceptions [U] | 2.95.5 2026-11-28 [V] | Medium-high; DSP not note-event oriented |
| Tone.js | JS framework over Web Audio | Browser (Node needs a Web Audio polyfill [U]) | Web Audio synths/samplers | Tone.Offline renders to AudioBuffer [U: docs page 404'd on fetch, from memory]; wav encode is DIY | MIT [V] | 15.1.22 2026-07-12 [V] | Low-medium; best for the live-in-browser option |
| Web Audio API directly | Browser JS | Browser | Oscillators/gain nodes | OfflineAudioContext renders faster than real time [U] | W3C standard | n/a | Medium; more boilerplate than Tone.js |
| ChucK | Strongly timed language | Desktop CLI; WebChucK in browser | Synth (UGens) | `chuck --silent` with WvOut writes a wav without real-time audio [V options page, S forum]; must close file explicitly [S] | GPL-2+ or MIT dual since 1.5.4.0 [S] | 1.5.5.7 on site, changelog shows 1.5.5.8 Apr 2026 [S] | Medium |
| Csound | Orchestra/score language | Desktop CLI, libs | Synthesis, samples | Yes: `csound -o out.wav -W file.csd` is the native mode [V flags page] | LGPL-2.1 [U] | 7.0.0 2026-10-21 [V] | Medium; score files are plain text so easy to generate from Python |
| Pure Data | Visual patching | Desktop; libpd | Synthesis | `-batch` exists; render via [writesf~] has timing pitfalls; pd-offline wrapper exists [S] | BSD-style [U] | Release date not fetched [U] | Medium; visual, poor for scripted generation |
| Orca | Esoteric grid sequencer | Desktop/browser app | Emits MIDI/OSC only, no sound | None (needs external synth) | MIT [U] | Last commit 2025-11-16 [V] | Low, wrong tool (no data ingestion) |
| pretty_midi | Python, MIDI note-event objects | Headless | MIDI; `.synthesize()` makes sine-wave audio, `.fluidsynth()` needs FluidSynth + pyfluidsynth [V readme] | Yes: synthesize() returns numpy audio, write with scipy [V readme] | MIT [V] | 0.2.11.post0, 2026-07-28 [V] | Very low |
| mido | Python MIDI messages/files | Headless | MIDI only | No (writes .mid) | MIT [V] | 1.3.3, 2024-10-25 (stable, slow) [V] | Very low |
| pyo | Python DSP module (C core) | Desktop/headless | Synthesis, realtime or offline server | Offline server renders to file [U, unverified detail] | LGPL-3.0-or-later [V] | 1.1.0 on PyPI, requires Python >=3.11 [V]; wheel availability [U] | Medium; install friction |
| FluidSynth | C synth for SoundFonts | CLI, library | SoundFont samples | `fluidsynth -ni font.sf2 in.mid -F out.wav` [U: flag from memory, page fetch did not cover it] | LGPL-2.1 [V] | v2.6.3 2026-11-22 [V] | Low; needs a .sf2 file |
| pyfluidsynth | Python binding to FluidSynth | Headless | SoundFont | Yes via FluidSynth | MIT per metadata vs LGPL per README: conflict [V], check LICENSE | 1.4.0, 2026-05-30 [V] | Low |
| sox | CLI audio tool | Headless | Can synthesise tones, mix/convert [U] | Yes (synth/concat) | GPL [U] | Upstream long dormant; a fork "sox_ng" appears in Debian man pages [S] | Low, but ffmpeg + numpy already cover its role |
| numpy + scipy.io.wavfile (plus ffmpeg) | Python, no music library | Headless | Additive sine/saw you write | Yes, trivially; zero new dependencies | BSD | Already installed [V] | Lowest for the "super basic" version |

## (2) Top 3 recommendations (offline, batch, headless first)

1. numpy additive synth + scipy.io.wavfile + ffmpeg mux. Zero install, deterministic, headless, notes are plain arrays. Notes become summed sine/triangle voices with envelopes; ffmpeg adds the track to a copy of the existing mp4 (`-c:v copy -c:a aac`). Weakness: thin timbre, you write the envelope/voice code.
2. Csound (batch `csound -o out.wav -W score.csd`, native offline) driven by a generated plain-text score. Real synthesis and richer timbre than raw numpy; score is text so Python writes it; LGPL [U]; 7.0.0 2026-10-21 [V]. Cost: install (not done), a new language. Alternative of equal rank for samples: pretty_midi writing a .mid then FluidSynth + a SoundFont (`fluidsynth -F`, flag [U]); MIT/LGPL; both need installs.
3. SuperCollider Non-Realtime (Score.recordNRT) or ChucK `--silent` + WvOut for richer synthesis in a batch run. Powerful, both headless and offline [V doc pages], but heavy to learn and install; choose only if option 1 or 2 sounds too thin.

Not recommended for this brief: Strudel, Tone.js, Sonic Pi, Tidal, Orca, Pd (live/browser/GUI-centric or no data ingestion). Tone.js remains the pick if a live browser view is later wanted.

## (3) Super-basic sonification mappings (single-quantity, for reference)

All use per-frame values computed from traj.npz, alive-masked. Quantise pitch to one scale (e.g. A minor pentatonic) so any value sounds consonant.

1. Clump fraction to pitch. Inputs: per-frame largest_clump_fraction (recomputed via clump_metrics from P, typ, alive; result.json only has start/end). Map 0 to 1 onto two octaves of pentatonic, one sustained voice. Sounds like a single tone rising as solids merge into one clump; flat and low while the disk is dispersed.
2. Mean kinetic energy to tempo. Inputs: V, M, alive per frame, KE = 0.5 sum(M V^2) (recomputed, not stored). Map to 60-180 BPM for a steady percussive tick (short noise burst or low sine). Sounds like a pulse that speeds up during violent phases and relaxes as the system settles.
3. Alive-particle density to chord density. Inputs: per-frame alive count, or the stored density array (median of alive light particles). Number of simultaneous scale notes (1 to 5) grows with density; chord root held fixed. Sounds like a thin drone thickening into a stacked chord as matter gathers.
4. Gas-vs-solid fraction to timbre or register. Inputs: typ (static) with alive per frame; fraction of surviving particles that are GAS vs SOLID. Gas share sets a second voice's brightness (triangle to saw, or octave up); sounds airy when gas dominates, buzzy and low when solids dominate. Needs only typ and alive.
5. Close-encounter events to note onsets (optional). Inputs: n_contact per frame, or frame-to-frame change in contact count; each rise above a threshold triggers one pluck whose pitch is the quantised local density of that event. Sounds like sparse plucks during collisions and silence in quiet phases.

Note: energy drift is not a per-frame stored quantity (only momentum_drift as a single max); a drift-driven mapping needs the energy computed in post-processing and is only meaningful with the potential term, which the saved arrays do not include. Not recommended for mapping 2.

## (3b) Three "evolving complexity" design options (star disk)

Complexity index C(t) used by all three, from video_frames_20000.npz only: C is the 0-1 normalised (min/max over the run) value of the quantity named in each option. Time: frame index maps to audio time at the video fps; fps for the clump_disk render not checked (clump_run.py render_video default is 20) [U].

A. Layered voices from clump count (additive texture).
- State to music: number of solid clumps above a size threshold (components at reach 0.6) sets voice count, 1 to 8. Largest-clump fraction sets how low the bass note goes. Each voice is one long scale tone; new voices enter when new clumps pass the threshold. Harmony fixed (pentatonic), rhythm absent.
- Sounds like: a single quiet drone at the start (smooth disk), then voices entering one at a time as clumps form, a slowly thickening chord cluster, with the bass dropping as one clump dominates. Simplest to build; least rhythmic.

B. Harmony ladder plus rhythm subdivision from a structure index.
- State to music: C = 0.5 * largest-clump fraction + 0.5 * normalised gas density spread. C steps through fixed stages: open fifth (C below 0.2), triad (0.2-0.4), seventh chord (0.4-0.6), ninth/added-colour chord (0.6-0.8), with a bass note on every beat after 0.4. Rhythm subdivision doubles with each stage (whole notes, halves, quarters, eighths, sixteenths); tempo from mean speed (displacement proxy).
- Sounds like: a bare held fifth that becomes a plain triad, then jazzier chords with an arpeggio that speeds into running notes as the disk structures; closest to ordinary "music" and the clearest build-up. Needs a rule for chord stage hysteresis so it does not flicker.

C. Per-clump melody voices with polyrhythm (clump = instrument).
- State to music: each of the largest K=6 clumps becomes a voice; its pitch comes from its mean distance to the star (inner = lower, scale-quantised), its note rate from its particle count (bigger = slower, deeper pulse), its loudness from its size. Gas gives a sustained pad whose number of notes follows gas density spread. When clumps merge the weaker voice fades out and the survivor gets slower.
- Sounds like: a few sparse notes early, then a growing polyrhythmic ensemble of independent pulses, thinning into a few deep slow notes as clumps merge. Most expressive and most tied to the physics; hardest (needs clump tracking across frames by centroid matching).

Recommended starting point: B (clearest evolution, one scalar index, no tracking), with A as the zero-risk fallback. Pilot choice needed.

## (4) Minimal architecture sketch

1. Data: traj.npz (P, V, M, alive, typ, density, n_contact, tick) plus result.json, loaded with numpy, no torch for KE and counts (clump fraction needs the torch metric or a numpy re-port).
2. Metrics: one function returns a dict of per-frame series (clump_fraction, mean_ke, alive_density, gas_fraction), each normalised to 0-1 by min/max over the run so scale differences between runs do not matter.
3. Mapping: pure functions series to note events, quantised to a chosen scale. Output is a list of (start_s, duration_s, midi_pitch, velocity, voice). Frame time to audio time via the video fps (fps=20 in clump_run.py render_video) so audio length equals video length.
4. Render: events to audio. Default numpy additive synth to wav; optional pretty_midi to .mid then .synthesize/.fluidsynth; optional JSON dump for Tone.js live.
5. Mux: ffmpeg copies the existing mp4 video stream and adds the audio, writes a new file in videos/ (never overwrite the original). Verify duration match with ffprobe.

## Open questions (not guessed)

- Which of options A, B, C (or a mix) to build first?
- Sound palette: abstract tones, a recognisable instrument (needs a SoundFont and FluidSynth install), or percussion?
- Fps and duration of the target mp4s (one audio second per video second, or compressed)? Which existing mp4 is the first to receive audio (clump_disk render vs the star_disk video.mp4)?
- Scale and mood (minor pentatonic assumed only as an example)?
- Is installing Csound/FluidSynth/pretty_midi acceptable, or must the first version stay numpy-only?
- Which run's clump reach (the clump_disk params) to use for clump counting?
- Do we want the mapping as a reusable module in the repo for the open-source release (licence: keep AGPL tools out)?

## Sources

- https://codeberg.org/uzu/strudel (fetched 2026-12-09)
- https://strudel.cc/learn/faq/ (export tab quote)
- https://codeberg.org/uzu/strudel/pulls/2093 and issues/1414 (search snippets only)
- https://doc.sccode.org/Guides/Non-Realtime-Synthesis.html
- https://chuck.stanford.edu/doc/program/options.html ; https://chuck.stanford.edu/release/ (search snippets for licence/version)
- https://csound.com/docs/manual/CommandFlags.html
- https://github.com/craffel/pretty-midi ; https://pypi.org/pypi/pretty_midi/json ; https://pypi.org/pypi/mido/json ; https://pypi.org/pypi/pyo/json ; https://pypi.org/pypi/pyfluidsynth/json
- GitHub release APIs for sonic-pi-net/sonic-pi, Tonejs/Tone.js, supercollider/supercollider, FluidSynth/fluidsynth, grame-cncm/faust, csound/csound; Orca commit API (hundredrabbits/Orca)
- https://github.com/sonic-pi-net/sonic-pi ; https://github.com/Tonejs/Tone.js ; https://github.com/FluidSynth/fluidsynth ; https://github.com/tidalcycles/Tidal (archived, moved to codeberg.org/uzu/tidal)
- Pd batch: https://sourceforge.net/p/pure-data/bugs/565 ; https://github.com/mgsx-dev/pd-offline (snippets)
- Sonic Pi recording: https://in-thread.sonic-pi.net/t/generate-code-externally-then-use-sonic-pi-at-command-line-to-render-to-audio-in-bulk/1599 ; https://github.com/lpil/sonic-pi-tool (snippets)
- Tidal: https://hackage.haskell.org/package/tidal (snippets)

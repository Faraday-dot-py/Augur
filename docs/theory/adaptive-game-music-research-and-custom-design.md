# Adaptive game music: research and a small custom design for Augur

Date written: 2026-12-09. Status: theory/design notes, nothing implemented, nothing run.
Prototype reviewed (read only): `/home/awebb/Research/Augur-sim-music`, branch `procedural-music-from-sim-data-prototype`, `scripts/sim_music.py`.

Verification legend used throughout:
- FETCHED = I read the page this session (via a fetch tool that summarises pages; quotes below are the tool's extraction, not checked against the raw HTML).
- SNIPPET = seen only in a web-search result summary; the page itself was not read.
- UNVERIFIED = from my background knowledge or inferred; no source seen.

## 1. What is documented about No Man's Sky (NMS)

| Claim | Status | Source |
|---|---|---|
| The music engine is called Pulse, described by Weir as "a glorified random file player with the ability to control sets of sounds based on gameplay mechanics". | FETCHED | A Sound Effect, Q&A with Paul Weir, 2017-03-28: https://www.asoundeffect.com/no-mans-sky-sound-procedural-audio/ (same Q&A is on Audiokinetic's blog, which returned HTTP 403 to me) |
| Pulse uses "instruments" (an arbitrary collection of sounds, usually variations of one type of sound), placed in a "canvas" with playback rules: how often a sound can play, its pitch, pan, volume. | FETCHED | same |
| Playback logic depends on four soundscape types (planet, space, wanted, map); 24 sets of soundscapes "so that's 60 basic soundscapes"; special cases for map, space stations, photo mode. | FETCHED | same |
| Context examples: in space, higher-interest instruments play when facing a planet or warping; on the map, music depends on whether and which way the player moves. | FETCHED | same |
| Pulse writes the Wwise XML itself when wavs are dragged in; Wwise is the playback back end. | FETCHED | same |
| "90% of what the 65'ers make goes straight into the game." | FETCHED | same |
| Band built a logic system in Ableton Live / Max for Live plus custom tools for Unity and FMOD; early version "a glorified random audio file player". | FETCHED | Engadget, 2016-08-11: https://www.engadget.com/2016-08-11-no-mans-sky-soundtrack-65daysofstatic-interview.html |
| Sounds "trigger randomly to layer up no more than 16 at a time between three and seven seconds" (Wolinski, as intended behaviour; no off-the-shelf plugin did this). | FETCHED | MusicRadar, 2016-08-09: https://musicradar.com/news/guitars/how-65daysofstatic-built-the-soundtrack-to-no-mans-skys-infinite-universe-641184 |
| Band wrote full songs, then split them into "melodies and textures and sonic palette"; also wrote extra melodies, rhythms, chord progressions outside any song; the game may play "a few stems of the finished tracks". Designers choose which moments (new planet, space station) trigger which rule set. | FETCHED | The Spinoff, 2016-08-18: https://thespinoff.co.nz/culture/18-08-2016/the-music-of-no-mans-sky-talking-politics-while-making-loads-of-noise |
| Audio is pre-recorded, not synthesised at runtime (CPU budget); rules are procedural, sounds are fixed. | FETCHED | Game Informer, 2016-05-30: https://gameinformer.com/b/features/archive/2016/05/30/65daysofstatic-on-creating-no-man-39-s-sky-generative-soundtrack |
| Weir: wants phrases "separated" so they recombine; picks sounds from "buckets" at rates depending on game state (his earlier Ghostmaster work); says he has "never taken" the genetic-algorithm / Markov-chain academic route; made "a generative version of that album" by "identifying the parts I thought would work". | FETCHED | VICE/THUMP, 2016-10-05: https://www.vice.com/en/article/paul-weir-no-mans-sky-audio-generative-music-interview/ |
| Wolinski: team wanted to avoid plain ambience ("a get-out clause"); "fuzzy thresholds" to see how far songs can be pushed into the ambient state of the game. | FETCHED | MusicRadar (above) |
| GDC 2017 talk "The Sound of 'No Man's Sky'" (Weir, Earcom) exists; abstract mentions a vocal-modelling plugin and a custom generative music system. | SNIPPET (abstract only) | https://gdcvault.com/play/1024067/The-Sound-of-No-Man> |
| Weir also has a Develop session "A Decade of Audio for an Infinite Universe" (year not shown). | SNIPPET | https://www.developconference.com/speakers/paul-weir |

Not found in any source I could read: any statement about silence or rest periods as a designed feature; per-fragment probability weights; the actual contents of the GDC talk (only the abstract was seen; no video found). The Audiokinetic Q&A and Laced Records interview (https://www.lacedrecords.com/blogs/blog/interview-hello-games-audio-director-on-the-sound-and-music-of-no-man-s-sky) were not readable (403 and 429); worth retrying by hand.

### Folklore or unsupported (do not rely on)
- "NMS music is stem-based vertical layering driven by a mix of game variables": the only stem remark is Wolinski's "maybe a few stems" (Spinoff). The documented core is closer to random one-shot/phrase triggering from pools under per-soundscape rules, with context choosing which pool. UNVERIFIED beyond that.
- "NMS uses Markov chains or AI composition": Weir explicitly says no (VICE).
- Any stated probability numbers or silence percentages: none seen.
- "Silence is a key part of NMS": plausible given play-rate limits per instrument, but never stated in what I read. UNVERIFIED.

## 2. Vertical layering vs horizontal re-sequencing, and Wwise/FMOD

- Vertical layering: stems of one piece play in sync; a game parameter fades layers in and out. Horizontal re-sequencing: short segments are chained, and game state picks the next segment at a transition point. Pulse-style (NMS) is a third thing: randomly triggered fragments from pools with rate rules, not synchronised stems or a segment graph.
- This taxonomy is standard industry vocabulary. I could not read Audiokinetic's design-classification article (https://www.audiokinetic.com/en/about-dynamic-music-design-part-1-design-classification/ returned 403) and the Wwise documentation was not read. Search snippets only showed Wwise has Music Switch Containers (switch/state driven), Playlist Containers (sequence or random), transitions between segments/playlists, and RTPC (game parameters) that can drive switches. SNIPPET level: https://www.audiokinetic.com/qa/2739/interactive-music-hierarchy-approach-songs-multi-progressive
- FMOD specifics: UNVERIFIED here (only that the NMS band built tools for FMOD per Engadget).

## 3. Comparable systems

- Spore (Kent Jolly, Aaron McLeran, GDC 2008, "Procedural Music in SPORE"): EA-customised Pure Data ("EAPd"); demo was a conga loop where drum samples are chosen at random one per beat by a metronome, looping every 8 beats. FETCHED: https://beyondsims.com/2008/02/the-beat-goes-on-dynamic-music-in-spore/ (2008-02-22). Scale/mode mapping and "composing in probabilities" are SNIPPET from a GameSpy write-up I did not open; archive entry: https://archive.org/details/GDC2008Jolly. Brian Eno's involvement: one blog credited him as lead, SNIPPET only, treat as unverified (Eno had a public Spore link via Will Wright, but I did not confirm his role).
- Rez (Mizuguchi): quoted as being about "how the layering of music with visuals changes the world" (SNIPPET, https://www.mcvuk.com/development-news/tetsuya-mizuguchi-synaesthesia/). Beat-quantised triggering of player-action sounds is widely stated but I did not see a source: UNVERIFIED.
- Proteus (Ed Key, David Kanaga): each visual element has its own sonic motif, music shifts with landscape, season, time of day (SNIPPET, https://www.gamedeveloper.com/audio/the-sound-and-music-of-proteus-an-academic-case-study).
- Elite Dangerous: only credits seen (composer Erasmus Talbot, head of audio Jim Croft, "dynamic music system that allows the score to breathe", from a fan wiki, SNIPPET). The mechanism is not documented in anything I read.
- Eno, generative music: Music for Airports (1978) built from tape loops of different lengths played out of sync so combinations drift; Generative Music 1 (SSEYO Koan, floppy disk, 1996) (SNIPPET only, e.g. https://en.wikipedia.org/wiki/Generative_music, not opened). The tape-loop mechanism is the cleanest known model of "silence and spacing from incommensurate loop lengths", but treat details as UNVERIFIED until a primary source is read.

## 4. Transferable principles (documented versus my inference)

1. Pools of fixed fragments plus rules that decide when and how often each plays (documented, NMS and Spore).
2. Game state selects which pools are eligible and raises or lowers play rates (documented, NMS).
3. A cap on simultaneous layers (documented intent: 16 at a time).
4. Rate limits per instrument, which in effect create spacing (documented as "how often a sound can play"; the silence effect is my inference).
5. Fragments are written so any combination is consonant (implied by "fit together in lots of different ways"; Spore maps notes to scales).

## 5. Diagnosis of the current Augur prototype (from reading the code)

From `scripts/sim_music.py` (verified by reading; the saturation and flat loudness were reported by the Pilot, and I did not run it):
- One scalar `structure_index` (0.5 x solid contact fraction + 0.5 x gas density spread, smoothed, clipped to 0..1) drives both `ladder_level` (floor(index x 5)) and `rhythm_subdivision` (2^floor(index x 4)). Both quantise the same number, so they move together and top out together when the index plateaus.
- The index is used in absolute units with no per-run normalisation, so if the sim reaches the top of its range early, both ladders sit at the maximum.
- Loudness: note velocities are constant (0.18 to 0.26 times a small random factor), there is no gain or voice-count dependence on any sim quantity, and the render does one global peak normalisation to 0.8. That makes loudness flat by construction.
- Rhythm is a fixed grid (80 BPM), notes are emitted every beat with no probability, so no silence exists.

## 6. Proposed custom system: "four-axis fragment mixer"

Goal: small (a few hundred lines of numpy), deterministic given seed 4738, offline, no samples. Each axis comes from a different sim quantity, and each is normalised so it spans its full range across the run.

### 6.1 Axes, sim quantities, mapping

All quantities are per saved frame from `P` (positions, per frame), `alive`, `typ` (solid 0, gas 1, star 2). Velocity is not stored in the arrays the prototype loads; "speed" below is the displacement between consecutive saved frames of persistent particles (alive in both frames), divided by frame spacing. If energy per frame is saved elsewhere, it can replace speed (see open questions).

| Axis | Sim quantity | Musical parameter | Notes |
|---|---|---|---|
| A. Harmony | solid contact fraction (reuse `solid_contact_fraction`) | mode, moving stepwise from dark to bright: Phrygian, Aeolian, Dorian, Mixolydian, Ionian (5 states, hysteresis) | Slow axis; clumping is the "structure" story |
| B. Activity | mean particle speed (frame-to-frame displacement), all alive | note-start rate (events per bar) and fragment length; tempo fixed or +-10% | Distinct from A: a hot gas cloud can be unstructured but fast |
| C. Brightness | compactness: 1 / RMS radius of alive particles about their centre of mass | low-pass cutoff and number of upper harmonics per voice | Collapse brightens, dispersal darkens (or invert, Pilot choice) |
| D. Layers and silence | number of distinct solid clumps (connected components at contact range, via `cKDTree`), log-scaled; gas-star mix optional | max simultaneous layers (1 to 5) and the per-bar probability that a layer is silent | Drives sparsity as well as density |
| E. Stereo width (optional, cheap) | RMS spread of x (or the projected axis used in the video) relative to the box | pan spread of voices, mid/side ratio | Skip in version 1 if time is tight |

Register and loudness are not independent axes here, on purpose: register follows A with a small offset (brighter mode, voices placed an octave higher), and loudness is a derived gain (below) so it cannot go flat.

### 6.2 Normalisation over the whole run

For each axis compute the raw series over all saved frames first (two-pass; the music is offline), smooth with a window of about 5% of the run, then map through the empirical CDF (percentile rank over this run) to 0..1. A reference snippet:

```python
r = scipy.stats.rankdata(x_smooth) / len(x_smooth)
```

Why: percentile rank uses the full 0..1 range by construction, so no axis can saturate early; the cost is that absolute magnitude is lost, and a run that is nearly constant on an axis gets stretched noise. Guard: if the 5th to 95th percentile spread of the raw series is below a tolerance (set after looking at real runs), freeze that axis at 0.5 and log it. A plain min-max on the 2nd to 98th percentiles is the alternative; pick one and record it.

Discrete mappings (mode, layer cap) use hysteresis: change only after the value stays beyond the boundary +-0.05 for a minimum number of bars, to prevent flicker.

Acceptance checks before any listening (a pass/kill line to register at launch): each axis spends at least 10% of run time in each of its bins (mode bins: at least 5% each); pairwise Spearman correlation between axes below 0.8 (if A and D are above that, replace D's quantity); short-term loudness range at least 6 dB between the quietest and loudest decile of the run.

### 6.3 Fragment bank (generated by code, no samples)

Seeded from 4738. Fragments are stored as sequences of scale degrees and step lengths, never as absolute pitches, so the mode from axis A re-pitches them at play time and every combination stays in one key.

- Drone fragments (about 6): 1 to 3 held degrees (root, fifth, optional ninth), 2 to 4 bars long, slow attack.
- Pulse fragments (about 8): 8 or 16 steps, 2 to 4 steps active, root and fifth only.
- Arpeggio fragments (about 10): 4 to 8 notes, contour chosen from rising, falling, arch, with a scale-degree step of 1 or 2.
- Bell fragments (about 12): 1 to 3 isolated notes in the upper register, long decay.
- Bass fragments (about 4): single root notes, 1 to 2 bars.

Synthesis stays additive/FM numpy as in the prototype; brightness C sets the harmonic roll-off and a one-pole low-pass.

### 6.4 Triggering (probabilistic phrases)

A bar grid (about 4 s at 60 BPM) is the scheduling clock. At each bar boundary, for each layer type in priority order (drone, bass, pulse, arpeggio, bell):

1. If the layer is currently playing a fragment, skip it.
2. If the number of active layers is at the cap set by D, skip it.
3. Otherwise roll against p_layer(axes). Example shape: drone p rises with D; pulse p = f(B); arpeggio p = f(B x A); bell p = f(1 - B) so bells fill calm passages.
4. On success pick a fragment with weights biased by axes (e.g. longer, simpler fragments when B is low, busy ones when B is high), play it, then impose a cooldown drawn from a range that also shrinks with B. The cooldown is the designed silence: at low B and low D the system should often produce bars with nothing playing.

This is a small version of the NMS Pulse idea (instruments, play-rate rules, a simultaneous layer cap). The cap and rate limits are documented in spirit; the specific probability curves are my design, unvalidated.

Loudness: gain = base plus a term from D (more layers, louder) plus a term from the short-term change of A and B (novelty, a few dB swell), applied before a final normalisation on integrated loudness rather than on peak, so the quiet start stays quiet relative to the end.

### 6.5 Start versus end (expected, not yet tested)

These depend on what the run does; assuming a clumping run (gas dispersed at start, solids and a star-disk forming later):
- Start: low contact fraction, low speed variance, many separate small clumps or none. Dark mode, a single drone, occasional bells, long silences, muted and low-passed, narrow stereo.
- Middle: mode moves toward Dorian or Mixolydian, bass and pulse enter, arpeggios appear as speed rises, layer cap about 3.
- End: structured and compact. Brighter mode, 4 to 5 layers possible, denser arpeggios, wider stereo, louder. If the real run instead calms down at the end, rank normalisation will still use the full range but the ending will sound like the start; that is a property of the data and should be reported, not fixed.

### 6.6 Review and logging requirements (project rules)

Whoever implements this should: render a per-axis plot and a bin-occupancy table; run the unbiased subagent description of the rendered output with a hypothesis-free prompt; get a fresh reviewer for the numbers; log the outcome in `docs/debugging/experiment-log.md`; label it "curiosity" unless a pass/kill line is registered (section 6.2 gives a candidate). Naming: descriptive kebab-case.

## 7. Open questions for the Pilot (not guessed)

1. Which run or snapshot sets is the music for (the clumping/star-disk run, or all runs)? The "start versus end" description depends on it.
2. Are per-frame velocities or energy saved anywhere, or only positions? If only positions, is frame-to-frame displacement acceptable as speed?
3. Should brightness rise or fall with compactness (collapse = bright, or collapse = dark and heavy)?
4. Is a fixed tempo acceptable, or should tempo itself move (the prototype is fixed at 80 BPM)?
5. Should the music be locked to video frame time exactly (as now, interpolated index) or may it lag, with a few seconds of smoothing?
6. Is stereo required (the prototype writes mono)?
7. Is a pure-synth timbre acceptable, or should it sound closer to the NMS/65daysofstatic style (which needs recorded samples, ruled out here)?
8. Is a per-axis rank normalisation acceptable even though it hides absolute magnitudes (a calm run will be stretched)? Alternative is fixed physical ranges set by hand per sim family.
9. Do you want a registered pass/kill line (section 6.2 proposal) or "curiosity" labelling?
10. Is the 5-minute-ish listening length one video, or should it support runs of many different lengths (affects smoothing window and bar length)?

## 8. Things I did not do
- No code was written or run, the prototype worktree was not touched, no Polaris or GPU use, no installs.
- No independent reviewer subagent was dispatched for this document (single research pass); the source table above is the audit trail, and the SNIPPET and UNVERIFIED rows above are the claims most in need of checking.

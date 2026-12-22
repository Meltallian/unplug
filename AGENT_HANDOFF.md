# unplug v2 — Architecture & Operations Handoff

## Overview
`unplug` turns YouTube links or directly uploaded audio files into clean guitarist **Lyrics + Chords** sheets (ChordPro + capo/transposition + chord diagrams + tap-to-edit + PDF export).

The legacy Verovio engraved Score view has been removed.

## Pipeline (v2)
1. **Acquire (`app/pipeline/download.py` & `POST /songs/upload`):**
   - YouTube links are downloaded via a standalone auto-updated `yt-dlp` binary mounted at `/data/bin/yt-dlp` (`resolve_ytdlp_bin` prefers `YTDLP_BIN`, then `<DATA_DIR>/bin/yt-dlp`, then `PATH`).
   - Invokes `yt-dlp` with `--js-runtimes deno` and a writable temporary copy of `/data/secrets/youtube-cookies.txt` (if present).
   - Direct audio upload accepts `.mp3`, `.m4a`, `.wav`, `.flac`, `.ogg`, `.opus`, `.webm` with streaming size limit (`MAX_UPLOAD_MB`), magic-byte validation, optional `ffprobe` audio-stream/duration verification, and non-executable storage outside the web root using synthetic `up_<hex>` IDs (no DB migration required).
2. **4-Stem Source Separation (`app/pipeline/stems.py`, `hdemucs-1`):**
   - Uses built-in `torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS` (baked at `/opt/models/hdemucs_high_trained.pt` with verified SHA-256) in 10s overlapping chunks (`1s` crossfade) for bounded CPU RAM.
   - Caches `harmonic.wav` (`bass+other`, 22.05 kHz), `bass.wav` (22.05 kHz), and `vocals.wav` (16 kHz) under `cache/stems/`. Worker runs `--concurrency=1` to avoid CPU/RAM contention.
3. **Decode & Chords (`app/pipeline/audio.py`, `rhythm.py`, `chords.py` `v3-stem-1`):**
   - Beat/downbeat tracking runs on the full mix (drums help pulses); `SWITCH_COST = 10.0` stabilizes meter.
   - `BTC` and tuning-corrected CQT chroma run on `harmonic.wav`; dedicated `C1–B3` bass-root pitch-class profile runs on `bass.wav`.
   - `resolve_power_chord_duals()` collapses out-of-key distorted overtone twins while preserving legitimate minor-key major V chords.
   - `normalize_meters()` fixes half-time/double-time octave errors for **every** meter section independently.
4. **Lyrics & Word Alignment (`app/pipeline/lyrics.py` `OFFSET_VERSION=7`, `words.py`):**
   - Whisper (`tiny`) listens to isolated `vocals.wav` when available for sharper word-to-lyric timing.
   - Reference YouTube searches reuse `download.search_youtube()`.
5. **Structure, Loop Folding & Cross-Occurrence Consensus (`app/pipeline/structure.py`, `chart.py`):**
   - Clusters repeated sections into families (`Chorus`, `Pre-Chorus`, `Post-Chorus`, `Bridge`, `Verse N`), splits only on explicit blank lines or real vocal pauses (`>= 4.5s`).
   - `harmonize_repeated_sections()` unifies repeated section families; `fold_section_loops()` stabilizes repeating 4-line loops inside long Verses/Choruses and trims 3+ chord pileups on short (`<= 3`-word) lines.
   - Renders instrumental sections as 4-bar grids (`| [Am] | [B] |`) and sung sections as clean inline ChordPro (`[Am]word`) without `|` bar slashes or `.` dots.
6. **Optional Claude Opus Post-Processing (`app/pipeline/refine.py`, `app/llm_bridge.py`):**
   - Offloads final chart polishing to a subscription-backed headless `claude -p --model opus --tools "" --restricted ...` CLI via a tiny host-only stdlib HTTP bridge (`app/llm_bridge.py`, bound strictly to a private/loopback IP such as `172.28.0.1:8011`, Bearer token authenticated).
   - Zero Anthropic API calls; validates strict JSON schema, chord tokens, tempo octave bounds, and lyric fidelity (`SequenceMatcher >= 0.90`).
   - Fails closed: if the bridge is unreachable, auth token expired, or output fails validation, the deterministic v2 chart is served and tagged `"Automatic chart (v2)"`.

## Host Timers & Services (Production VM)
- `unplug-ytdlp-update.timer` + `/usr/local/bin/update-unplug-ytdlp.sh`: daily atomic update of `<DATA_ROOT>/bin/yt-dlp` (no Docker rebuild required when YouTube changes formats).
- `unplug-llm-bridge.service`: runs `python3 -m app.llm_bridge` as the host user, reading `<DATA_ROOT>/secrets/claude.env` (`chmod 600`). Requires `LLM_BRIDGE_TOKEN` and (for live Claude Opus refinement) a long-lived `CLAUDE_CODE_OAUTH_TOKEN` generated via `claude setup-token`.
- Docker Compose (`web`, `worker`, `postgres`, `redis`) uses subnet `172.28.0.0/24` and mounts `<DATA_ROOT>/bin:/data/bin:ro`.

## CI/CD (GitHub Actions -> VM)
- `.github/workflows/ci-cd.yml` runs `uv run pytest -q` (with WeasyPrint system libs) on every PR and push to `main`.
- On push to `main`, after `test` passes, `deploy` connects via SSH using repository secrets (`VM_HOST`, `VM_USER`, `VM_SSH_KEY`, `VM_KNOWN_HOSTS`).
- On the VM, the deploy key is restricted in `~/.ssh/authorized_keys` (`command="/usr/local/bin/deploy-unplug.sh",restrict`) so it can only pull `origin/main`, run `docker compose up -d --build`, and verify `/healthz`.

## Security Rules
- Public repo: never commit `.env`, cookies, OAuth tokens, bridge tokens, passwords, server IPs, or personal emails.
- All tests in `pytest` must run strictly offline (mock subprocess/HTTP calls).
- Responses include strict security headers (CSP with `script-src 'self'`, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy`, `Permissions-Policy`) and same-origin checks on state-changing requests.

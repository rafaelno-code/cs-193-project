import numpy as np

# Sample rate of the synthetic hums
SR = 16000


# Convert a MIDI note number to its frequency in Hz
def midi_to_hz(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


# Render (MIDI pitch, length in beats) pairs as a messy, hum-like signal for testing
def synth_hum(
    notes: list[tuple[int, float]],
    bpm: float = 100.0,
    detune_cents: float = -30.0,
    vibrato_cents: float = 25.0,
    timing_jitter: float = 0.02,
    gap_beats: float = 0.12,
    noise_db: float = -35.0,
    lead_in: float = 0.4,
    seed: int = 0,
    sr: int = SR,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Length of one beat in seconds
    beat = 60.0 / bpm
    total = lead_in + sum(b for _, b in notes) * beat + 0.5
    out = np.zeros(int(total * sr), dtype=np.float64)

    # Running position in beats where the next note should start
    t_beats = 0.0
    for pitch, beats in notes:
        start = lead_in + t_beats * beat + rng.normal(0, timing_jitter)
        length = max(0.05, (beats - gap_beats) * beat + rng.normal(0, timing_jitter / 2))
        t_beats += beats

        n = int(length * sr)
        t = np.arange(n) / sr
        # Note starts about 60 cents flat and slides up into pitch
        scoop = -60 * np.exp(-t / 0.03)
        # 5.5 Hz pitch wobble that fades in over the first 150 ms
        vibrato = vibrato_cents * np.sin(2 * np.pi * 5.5 * t) * np.clip(t / 0.15, 0, 1)
        cents = detune_cents + scoop + vibrato
        freq = midi_to_hz(pitch) * 2 ** (cents / 1200)
        phase = 2 * np.pi * np.cumsum(freq) / sr

        # Fundamental plus 4 fading harmonics, roughly like a hummed tone
        tone = sum((0.6**k) * np.sin((k + 1) * phase) for k in range(5))
        # Short fade in and fade out so notes don't click
        envelope = np.minimum(1, np.minimum(t / 0.02, (length - t) / 0.03))
        i = int(start * sr)
        out[i : i + n] += tone[: len(out) - i] * envelope[: len(out) - i] * rng.uniform(0.7, 1.0)

    out /= np.max(np.abs(out))
    out += rng.normal(0, 10 ** (noise_db / 20), len(out))
    return (out / np.max(np.abs(out))).astype(np.float32)


# Opening phrase of "Twinkle Twinkle Little Star" in C major
TWINKLE = [(60, 1), (60, 1), (67, 1), (67, 1), (69, 1), (69, 1), (67, 2),
           (65, 1), (65, 1), (64, 1), (64, 1), (62, 1), (62, 1), (60, 2)]
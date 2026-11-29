import numpy as np

SR = 16000

def midi_to_hz(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)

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
    beat = 60.0 / bpm
    total = lead_in + sum(b for _, b in notes) * beat + 0.5
    out = np.zeros(int(total * sr), dtype=np.float64)

    t_beats = 0.0
    for pitch, beats in notes:
        start = lead_in + t_beats * beat + rng.normal(0, timing_jitter)
        length = max(0.05, (beats - gap_beats) * beat + rng.normal(0, timing_jitter / 2))
        t_beats += beats

        n = int(length * sr)
        t = np.arange(n) / sr
        scoop = -60 * np.exp(-t / 0.03) 
        vibrato = vibrato_cents * np.sin(2 * np.pi * 5.5 * t) * np.clip(t / 0.15, 0, 1)
        cents = detune_cents + scoop + vibrato
        freq = midi_to_hz(pitch) * 2 ** (cents / 1200)
        phase = 2 * np.pi * np.cumsum(freq) / sr

        tone = sum((0.6**k) * np.sin((k + 1) * phase) for k in range(5))  
        envelope = np.minimum(1, np.minimum(t / 0.02, (length - t) / 0.03))
        i = int(start * sr)
        out[i : i + n] += tone[: len(out) - i] * envelope[: len(out) - i] * rng.uniform(0.7, 1.0)

    out /= np.max(np.abs(out))
    out += rng.normal(0, 10 ** (noise_db / 20), len(out))
    return (out / np.max(np.abs(out))).astype(np.float32)


TWINKLE = [(60, 1), (60, 1), (67, 1), (67, 1), (69, 1), (69, 1), (67, 2),
           (65, 1), (65, 1), (64, 1), (64, 1), (62, 1), (62, 1), (60, 2)]

import numpy as np

SR = 16000


def midi_to_hz(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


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
    beat = 60.0 / bpm
    total = lead_in + sum(b for _, b in notes) * beat + 0.5
    out = np.zeros(int(total * sr), dtype=np.float64)

    t_beats = 0.0
    for pitch, beats in notes:
        start = lead_in + t_beats * beat + rng.normal(0, timing_jitter)
        length = max(0.05, (beats - gap_beats) * beat + rng.normal(0, timing_jitter / 2))
        t_beats += beats

        n = int(length * sr)
        t = np.arange(n) / sr
        scoop = -60 * np.exp(-t / 0.03)  
        vibrato = vibrato_cents * np.sin(2 * np.pi * 5.5 * t) * np.clip(t / 0.15, 0, 1)
        cents = detune_cents + scoop + vibrato
        freq = midi_to_hz(pitch) * 2 ** (cents / 1200)
        phase = 2 * np.pi * np.cumsum(freq) / sr

        tone = sum((0.6**k) * np.sin((k + 1) * phase) for k in range(5))
        envelope = np.minimum(1, np.minimum(t / 0.02, (length - t) / 0.03))
        i = int(start * sr)
        out[i : i + n] += tone[: len(out) - i] * envelope[: len(out) - i] * rng.uniform(0.7, 1.0)

    out /= np.max(np.abs(out))
    out += rng.normal(0, 10 ** (noise_db / 20), len(out))
    return (out / np.max(np.abs(out))).astype(np.float32)



TWINKLE = [(60, 1), (60, 1), (67, 1), (67, 1), (69, 1), (69, 1), (67, 2),
           (65, 1), (65, 1), (64, 1), (64, 1), (62, 1), (62, 1), (60, 2)]

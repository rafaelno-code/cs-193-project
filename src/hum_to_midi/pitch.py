from dataclasses import dataclass

import librosa
import numpy as np
import torch
import torchcrepe

from .audio import SAMPLE_RATE

# Time between pitch estimates (10 ms)
HOP_SECONDS = 0.01
# Lowest pitch to look for (~C2)
FMIN = 65.0
# Highest pitch to look for (~B6, covers whistling)
FMAX = 1975.0

# How far above the background noise a frame must be to count
NOISE_MARGIN_DB = 12.0
# Frames louder than this (dB below the peak) are never treated as noise
MAX_GATE_DB = -20.0


# Per-frame pitch tracking results passed to the note segmentation step
@dataclass
class PitchTrack:
    # Start time of each frame in seconds
    times: np.ndarray
    # Detected pitch of each frame in Hz
    frequency: np.ndarray
    # How sure CREPE is that each frame is pitched (0 to 1)
    confidence: np.ndarray
    # Volume of each frame in dB below the loudest frame
    loudness_db: np.ndarray
    hop_seconds: float
    # Estimated background noise level, on the same scale as loudness_db
    noise_floor_db: float = -80.0


# Run CREPE over the audio and return pitch, confidence and loudness for every frame
def track_pitch(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop_seconds: float = HOP_SECONDS,
    model: str = "tiny",
    device: str | None = None,
    noise_margin_db: float = NOISE_MARGIN_DB,
) -> PitchTrack:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    # Hop size converted from seconds to samples
    hop_length = int(round(sr * hop_seconds))

    frequency, confidence = torchcrepe.predict(
        torch.from_numpy(audio).unsqueeze(0),
        sr,
        hop_length,
        FMIN,
        FMAX,
        model=model,
        return_periodicity=True,
        batch_size=512,
        device=device,
        pad=True,
    )
    frequency = frequency.squeeze(0).cpu().numpy()
    confidence = confidence.squeeze(0).cpu().numpy()

    # Volume of each frame, used to tell silence apart from quiet humming
    rms = librosa.feature.rms(y=audio, frame_length=4 * hop_length, hop_length=hop_length)[0]
    loudness_db = librosa.amplitude_to_db(rms, ref=np.max)
    loudness_db = _match_length(loudness_db, len(frequency), fill=loudness_db.min())

    noise_floor_db = estimate_noise_floor(loudness_db)
    if noise_margin_db > 0:
        # True for frames too close to the background noise to trust
        gated = loudness_db < min(noise_floor_db + noise_margin_db, MAX_GATE_DB)
        frequency = np.where(gated, np.nan, frequency)
        confidence = np.where(gated, 0.0, confidence)

    times = np.arange(len(frequency)) * hop_seconds
    return PitchTrack(times, frequency, confidence, loudness_db, hop_seconds, noise_floor_db)


# Estimate the background noise level as the volume of the quietest 5% of frames
def estimate_noise_floor(loudness_db: np.ndarray, percentile: float = 5.0) -> float:
    return float(np.percentile(loudness_db, percentile))


# Trim or pad an array to exactly n values
def _match_length(x: np.ndarray, n: int, fill: float) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.full(n - len(x), fill)])
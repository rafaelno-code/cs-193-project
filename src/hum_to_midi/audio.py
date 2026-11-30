from pathlib import Path

import librosa
import numpy as np

# Sample rate CREPE expects; all audio gets resampled to this
SAMPLE_RATE = 16000


# Load an audio file as mono float32 at `sr`, scaled so the loudest point is 1.0
def load_audio(path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No audio file at {path}")

    audio, _ = librosa.load(path, sr=sr, mono=True)
    if audio.size == 0:
        raise ValueError(f"{path} contains no audio")

    # Loudest sample in the recording, used to normalize volume
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak
    return audio.astype(np.float32)
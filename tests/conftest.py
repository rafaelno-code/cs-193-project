import sys
from pathlib import Path

import numpy as np

# Repo root, used to make src/ and tests/ importable
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from hum_to_midi.pitch import PitchTrack  # noqa: E402

# Frame length in seconds for fake pitch tracks
HOP = 0.01


# Build a fake PitchTrack from (MIDI pitch or None for silence, seconds) pairs, without running CREPE
def make_track(segments: list[tuple[float | None, float]], loud_db: float = -6.0) -> PitchTrack:
    freq, conf, loud = [], [], []
    for midi, seconds in segments:
        n = int(round(seconds / HOP))
        if midi is None:
            freq += [np.nan] * n
            conf += [0.05] * n
            loud += [-60.0] * n
        else:
            freq += [440.0 * 2 ** ((midi - 69) / 12)] * n
            conf += [0.95] * n
            loud += [loud_db] * n
    freq, conf, loud = map(np.array, (freq, conf, loud))
    return PitchTrack(np.arange(len(freq)) * HOP, freq, conf, loud, HOP)
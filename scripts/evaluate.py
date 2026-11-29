import argparse
import itertools
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from hum_to_midi.audio import load_audio
from hum_to_midi.evaluate import parse_melody, score_pitches
from hum_to_midi.notes import SegmentSettings, segment_notes
from hum_to_midi.pitch import track_pitch

SWEEP = {
    "confidence_threshold": [0.4, 0.5, 0.6, 0.7],
    "rearticulation_db": [3.0, 4.0, 6.0],
    "max_gap_seconds": [0.02, 0.04],
    "min_note_seconds": [0.06, 0.08, 0.12],
}


def load_cases(args) -> list[tuple[Path, list[int]]]:
    if args.list:
        cases = []
        for line in args.list.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                name, melody = (part.strip() for part in line.split("|"))
                cases.append((args.list.parent / name, parse_melody(melody)))
        return cases
    if not (args.input and args.melody):
        sys.exit("Give a WAV file and a melody, or --list melodies.txt")
    return [(args.input, parse_melody(args.melody))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", nargs="?", type=Path, help="WAV file")
    parser.add_argument("melody", nargs="?", help='intended notes, e.g. "C4 D4 E4"')
    parser.add_argument("--list", type=Path, help="file of `wav | melody` lines")
    parser.add_argument("--sweep", action="store_true", help="search for better thresholds")
    parser.add_argument("--model", default="tiny", choices=["tiny", "full"])
    args = parser.parse_args()

    cases = load_cases(args)
    print(f"Running pitch detection on {len(cases)} recording(s)...")
    tracks = [(path, track_pitch(load_audio(path), model=args.model), melody) for path, melody in cases]

    default = SegmentSettings()
    for path, track, melody in tracks:
        print(f"  {path.name}: {score_pitches(segment_notes(track, default), melody)}")
    baseline = np.mean([score_pitches(segment_notes(t, default), m).accuracy for _, t, m in tracks])
    print(f"Default settings: {baseline:.1%} average accuracy")

    if not args.sweep:
        return

    results = []
    for values in itertools.product(*SWEEP.values()):
        settings = SegmentSettings(**{**asdict(default), **dict(zip(SWEEP, values))})
        acc = np.mean([score_pitches(segment_notes(t, settings), m).accuracy for _, t, m in tracks])
        changed = {k: v for k, v in asdict(settings).items() if v != getattr(default, k)}
        results.append((acc, changed))
    results.sort(key=lambda r: (-r[0], len(r[1])))

    print("\nBest settings for your recordings:")
    for acc, changed in results[:5]:
        print(f"  {acc:.1%}  {changed or '(defaults)'}")
    print("\nCopy the winning values into SegmentSettings in src/hum_to_midi/notes.py.")


if __name__ == "__main__":
    main()

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pretty_midi

from hum_to_midi.export import notes_to_midi
from hum_to_midi.pipeline import transcribe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path, help="WAV file of a hummed melody")
    parser.add_argument("-o", "--output", type=Path, help="MIDI file to write (default: output/<name>.mid)")
    parser.add_argument("--model", default="tiny", choices=["tiny", "full"])
    parser.add_argument("--bpm", type=float, help="tempo to quantize to (default: detect it)")
    parser.add_argument("--grid", type=int, default=4, help="grid steps per beat: 4 = 16ths, 2 = 8ths")
    parser.add_argument("--snap-key", action="store_true", help="move out-of-key notes into the detected key")
    parser.add_argument("--no-quantize", action="store_true", help="keep the raw, unquantized timing")
    args = parser.parse_args()

    result = transcribe(
        args.input,
        model=args.model,
        bpm=args.bpm,
        steps_per_beat=args.grid,
        quantize=not args.no_quantize,
        snap_key=args.snap_key,
    )
    if not result.notes:
        sys.exit("No notes detected. Try a louder or cleaner recording.")

    beat = 60.0 / result.bpm
    print(f"tempo {result.bpm:.1f} BPM, key {result.key}")
    print(f"{'note':>5}  {'beat':>6}  {'beats':>5}  {'vel':>3}")
    for n in result.notes:
        name = pretty_midi.note_number_to_name(n.pitch)
        print(f"{name:>5}  {n.start / beat:6.2f}  {n.duration / beat:5.2f}  {n.velocity:3d}")

    out = args.output or Path("output") / f"{args.input.stem}.mid"
    notes_to_midi(result.notes, out, bpm=result.bpm)
    print(f"{len(result.notes)} notes -> {out}")


if __name__ == "__main__":
    main()

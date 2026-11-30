from pathlib import Path

import pretty_midi

from .notes import Note


# Write notes to a single-track MIDI file and return its path
def notes_to_midi(
    notes: list[Note],
    path: str | Path,
    bpm: float = 120.0,
    program: int = 0,
    trim_leading_silence: bool = True,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Shift so the first note starts at time 0 (bar 1 in a DAW)
    offset = notes[0].start if (notes and trim_leading_silence) else 0.0

    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    # MIDI track holding the melody; program 0 is piano
    track = pretty_midi.Instrument(program=program, name="Hummed melody")
    for n in notes:
        track.notes.append(
            pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start - offset, end=n.end - offset)
        )
    midi.instruments.append(track)
    midi.write(str(path))
    return path
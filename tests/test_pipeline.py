"""End-to-end: synthetic hum -> CREPE -> notes -> quantize -> MIDI file."""

import pretty_midi
import pytest
import soundfile as sf

from hum_to_midi.evaluate import parse_melody, score_pitches
from hum_to_midi.export import notes_to_midi
from hum_to_midi.pipeline import transcribe
from synth import SR, TWINKLE, synth_hum


@pytest.fixture(scope="module")
def twinkle(tmp_path_factory):
    path = tmp_path_factory.mktemp("audio") / "twinkle.wav"
    sf.write(path, synth_hum(TWINKLE, bpm=100, seed=7), SR)
    return path, transcribe(path, model="tiny")


def test_gets_every_note_right(twinkle):
    _, result = twinkle
    score = score_pitches(result.notes, [p for p, _ in TWINKLE])
    assert score.accuracy == 1.0, str(score)


def test_finds_tempo_and_key(twinkle):
    _, result = twinkle
    assert result.bpm == pytest.approx(100, rel=0.03)
    assert str(result.key) == "C major"


def test_notes_land_on_the_intended_beats(twinkle):
    _, result = twinkle
    beat = 60 / result.bpm
    intended, t = [], 0.0
    for _, beats in TWINKLE:
        intended.append(t)
        t += beats
    assert [round(n.start / beat * 4) / 4 for n in result.notes] == intended


def test_writes_a_readable_midi_file(twinkle, tmp_path):
    _, result = twinkle
    out = notes_to_midi(result.notes, tmp_path / "twinkle.mid", bpm=result.bpm)
    midi = pretty_midi.PrettyMIDI(str(out))
    assert [n.pitch for n in midi.instruments[0].notes] == [p for p, _ in TWINKLE]
    assert midi.get_tempo_changes()[1][0] == pytest.approx(result.bpm)


def test_parse_melody():
    assert parse_melody("C4 C#4 Eb4 A4") == [60, 61, 63, 69]


def test_score_counts_missed_and_extra_notes():
    from hum_to_midi.notes import Note

    got = [Note(p, i, i + 1) for i, p in enumerate([60, 62, 62, 65])]
    score = score_pitches(got, [60, 62, 64, 65, 67])
    assert (score.correct, score.wrong_pitch, score.missed, score.extra) == (3, 1, 1, 0)
    assert score.accuracy == pytest.approx(3 / 5)

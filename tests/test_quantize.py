import pytest

from hum_to_midi.notes import Note
from hum_to_midi.quantize import detect_key, estimate_tempo, quantize_timing, snap_to_key


# At 120 BPM (16th = 0.125 s), humming that starts 1.3 s in snaps to a grid starting at 0
def test_timings_snap_to_grid_relative_to_first_note():
    notes = [Note(60, 1.30, 1.79), Note(62, 1.82, 2.27), Note(64, 2.31, 3.28)]
    q = quantize_timing(notes, bpm=120, steps_per_beat=4)
    assert [(n.start, n.end) for n in q] == [(0.0, 0.5), (0.5, 1.0), (1.0, 2.0)]


# A note that runs into the next one gets cut off where the next one starts
def test_quantized_notes_never_overlap():
    notes = [Note(60, 0.0, 0.62), Note(62, 0.5, 1.0)]
    q = quantize_timing(notes, bpm=120)
    assert q[0].end <= q[1].start


# When two notes land on the same grid step, the shorter one is dropped
def test_notes_on_same_grid_step_keep_the_longer_one():
    notes = [Note(60, 0.0, 0.5), Note(61, 0.51, 0.55), Note(62, 0.52, 1.0)]
    q = quantize_timing(notes, bpm=120)
    assert [n.pitch for n in q] == [60, 62]


# A very short note is stretched to one full grid step
def test_every_note_is_at_least_one_step_long():
    q = quantize_timing([Note(60, 0.0, 0.01)], bpm=120)
    assert q[0].duration == pytest.approx(0.125)


# Steady quarter notes give back the tempo they were played at, within 3%
@pytest.mark.parametrize("bpm", [75, 100, 140])
def test_tempo_from_steady_quarter_notes(bpm):
    beat = 60 / bpm
    notes = [Note(60, 0.5 + i * beat, 0.5 + (i + 0.8) * beat) for i in range(12)]
    assert estimate_tempo(notes) == pytest.approx(bpm, rel=0.03)


# A C major scale is detected as C major
def test_detects_c_major():
    scale = [60, 62, 64, 65, 67, 69, 71, 72, 67, 64, 60]
    key = detect_key([Note(p, i, i + 1) for i, p in enumerate(scale)])
    assert str(key) == "C major"


# A melody centered on A with a minor third is detected as A minor
def test_detects_a_minor():
    melody = [57, 60, 64, 57, 59, 60, 62, 64, 60, 57, 52, 57]
    key = detect_key([Note(p, i, i + 1) for i, p in enumerate(melody)])
    assert str(key) == "A minor"


# In C major, Eb moves to D or E while C and G stay put
def test_snap_to_key_moves_only_out_of_key_notes():
    key = detect_key([Note(p, i, i + 1) for i, p in enumerate([60, 64, 67, 72, 67, 64, 60])])
    snapped = snap_to_key([Note(60, 0, 1), Note(63, 1, 2), Note(67, 2, 3)], key)
    assert snapped[0].pitch == 60 and snapped[2].pitch == 67
    assert snapped[1].pitch in (62, 64)
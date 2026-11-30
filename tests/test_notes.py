import numpy as np
import pytest

from conftest import make_track
from hum_to_midi.notes import estimate_tuning_offset, median_smooth, segment_notes


# List just the pitches of a list of notes
def pitches(notes):
    return [n.pitch for n in notes]


# Steady pitches separated by silence come out as notes with the right times
def test_stable_notes_become_notes():
    track = make_track([(None, 0.2), (60, 0.4), (64, 0.4), (67, 0.4), (None, 0.2)])
    notes = segment_notes(track)
    assert pitches(notes) == [60, 64, 67]
    assert notes[0].start == pytest.approx(0.2, abs=0.05)
    assert notes[-1].end == pytest.approx(1.4, abs=0.05)


# A hum ~45 cents flat still rounds to C, D, E (61.45 would round to 61 without correction)
def test_consistently_flat_hum_still_rounds_to_intended_notes():
    track = make_track([(59.55, 0.4), (61.45, 0.4), (63.60, 0.4)])
    assert pitches(segment_notes(track)) == [60, 62, 64]


# A 30 ms slide into a note is merged into that note
def test_short_scoop_into_a_note_is_absorbed():
    track = make_track([(None, 0.1), (58, 0.03), (60, 0.4), (None, 0.1)])
    assert pitches(segment_notes(track)) == [60]


# Silence between two notes of the same pitch keeps them separate
def test_silence_splits_repeated_notes():
    track = make_track([(60, 0.3), (None, 0.1), (60, 0.3)])
    assert pitches(segment_notes(track)) == [60, 60]


# One frame where CREPE loses the pitch (volume unchanged) doesn't split the note
def test_brief_confidence_glitch_does_not_split_a_note():
    track = make_track([(60, 0.6)])
    track.confidence[30] = 0.1
    assert pitches(segment_notes(track)) == [60]


# A 40 ms volume dip with no silence ("mm-mm") splits one pitch into two notes
def test_loudness_dip_splits_repeated_notes():
    track = make_track([(60, 0.6)])
    track.loudness_db[28:32] = -18.0
    assert pitches(segment_notes(track)) == [60, 60]


# A 30 ms isolated blip is too short to be a note
def test_tiny_blip_is_dropped():
    track = make_track([(None, 0.2), (72, 0.03), (None, 0.2), (60, 0.4)])
    assert pitches(segment_notes(track)) == [60]


# Smoothing removes a one-frame spike and leaves silent frames as NaN
def test_median_smooth_ignores_silence():
    x = np.array([np.nan, 60, 60, 70, 60, 60, np.nan])
    out = median_smooth(x, 3)
    assert np.isnan(out[0]) and np.isnan(out[-1])
    assert out[3] == 60


# Tuning offset is measured correctly near the +-0.5 semitone wraparound
def test_tuning_offset_wraps_around_half_semitone():
    assert estimate_tuning_offset(np.array([59.55, 61.55, 63.55])) == pytest.approx(-0.45, abs=0.01)
    assert estimate_tuning_offset(np.array([60.2, 62.2])) == pytest.approx(0.2, abs=0.01)


# With background hiss at -50 dB and humming at -6 dB, the noise floor is -50 dB
def test_noise_floor_is_the_quiet_background_level():
    from hum_to_midi.pitch import estimate_noise_floor

    loudness = np.concatenate([np.full(20, -50.0), np.full(80, -6.0)])
    assert estimate_noise_floor(loudness) == pytest.approx(-50.0)
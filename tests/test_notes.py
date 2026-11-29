import numpy as np
import pytest

from conftest import make_track
from hum_to_midi.notes import estimate_tuning_offset, median_smooth, segment_notes


def pitches(notes):
    return [n.pitch for n in notes]


def test_stable_notes_become_notes():
    track = make_track([(None, 0.2), (60, 0.4), (64, 0.4), (67, 0.4), (None, 0.2)])
    notes = segment_notes(track)
    assert pitches(notes) == [60, 64, 67]
    assert notes[0].start == pytest.approx(0.2, abs=0.05)
    assert notes[-1].end == pytest.approx(1.4, abs=0.05)


def test_consistently_flat_hum_still_rounds_to_intended_notes():
    # ~45 cents flat throughout, with some wobble. Without the tuning correction
    # the middle note (61.45) would round down to 61.
    track = make_track([(59.55, 0.4), (61.45, 0.4), (63.60, 0.4)])
    assert pitches(segment_notes(track)) == [60, 62, 64]


def test_short_scoop_into_a_note_is_absorbed():
    track = make_track([(None, 0.1), (58, 0.03), (60, 0.4), (None, 0.1)])
    assert pitches(segment_notes(track)) == [60]


def test_silence_splits_repeated_notes():
    track = make_track([(60, 0.3), (None, 0.1), (60, 0.3)])
    assert pitches(segment_notes(track)) == [60, 60]


def test_brief_confidence_glitch_does_not_split_a_note():
    track = make_track([(60, 0.6)])
    track.confidence[30] = 0.1  # CREPE loses the pitch for one frame, volume unchanged
    assert pitches(segment_notes(track)) == [60]


def test_loudness_dip_splits_repeated_notes():
    track = make_track([(60, 0.6)])
    track.loudness_db[28:32] = -18.0  # "mm-mm": quieter for 40 ms, never silent
    assert pitches(segment_notes(track)) == [60, 60]


def test_tiny_blip_is_dropped():
    track = make_track([(None, 0.2), (72, 0.03), (None, 0.2), (60, 0.4)])
    assert pitches(segment_notes(track)) == [60]


def test_median_smooth_ignores_silence():
    x = np.array([np.nan, 60, 60, 70, 60, 60, np.nan])
    out = median_smooth(x, 3)
    assert np.isnan(out[0]) and np.isnan(out[-1])
    assert out[3] == 60


def test_tuning_offset_wraps_around_half_semitone():
    assert estimate_tuning_offset(np.array([59.55, 61.55, 63.55])) == pytest.approx(-0.45, abs=0.01)
    assert estimate_tuning_offset(np.array([60.2, 62.2])) == pytest.approx(0.2, abs=0.01)

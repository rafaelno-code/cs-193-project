from dataclasses import dataclass

import numpy as np
import pretty_midi

from .notes import Note


# Result of comparing detected notes against the intended melody
@dataclass
class Score:
    # Number of notes you meant to hum
    expected: int
    # Number of notes the pipeline found
    detected: int
    # Matched notes with the right pitch
    correct: int
    # Matched notes with the wrong pitch
    wrong_pitch: int
    # Intended notes that weren't found
    missed: int
    # Detected notes that weren't intended
    extra: int

    # Correct notes divided by the larger of expected/detected, so extra notes also lower it
    @property
    def accuracy(self) -> float:
        return self.correct / max(self.expected, self.detected, 1)

    # One-line summary, e.g. "93% (13/14 correct, ...)"
    def __str__(self) -> str:
        return (
            f"{self.accuracy:.0%} ({self.correct}/{self.expected} correct, "
            f"{self.wrong_pitch} wrong pitch, {self.missed} missed, {self.extra} extra)"
        )


# Turn a string like "C4 C#4 Eb4" into MIDI note numbers
def parse_melody(text: str) -> list[int]:
    return [pretty_midi.note_name_to_number(name) for name in text.split()]


# Line up detected and expected pitches with edit distance, then count matches and errors
def score_pitches(detected: list[Note], expected: list[int]) -> Score:
    got = [n.pitch for n in detected]
    n, m = len(expected), len(got)
    # cost[i, j] = fewest edits to turn the first i expected notes into the first j detected
    cost = np.zeros((n + 1, m + 1), dtype=int)
    cost[:, 0] = np.arange(n + 1)
    cost[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = cost[i - 1, j - 1] + (expected[i - 1] != got[j - 1])
            cost[i, j] = min(sub, cost[i - 1, j] + 1, cost[i, j - 1] + 1)

    # Walk back through the table to count each kind of match or error
    correct = wrong = missed = extra = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i, j] == cost[i - 1, j - 1] + (expected[i - 1] != got[j - 1]):
            if expected[i - 1] == got[j - 1]:
                correct += 1
            else:
                wrong += 1
            i, j = i - 1, j - 1
        elif i > 0 and cost[i, j] == cost[i - 1, j] + 1:
            missed += 1
            i -= 1
        else:
            extra += 1
            j -= 1
    return Score(n, m, correct, wrong, missed, extra)
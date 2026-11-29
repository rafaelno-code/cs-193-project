from dataclasses import dataclass

import numpy as np
import pretty_midi

from .notes import Note


@dataclass
class Score:
    expected: int 
    detected: int
    correct: int 
    wrong_pitch: int  
    missed: int 
    extra: int 

    @property
    def accuracy(self) -> float:
        """Correct notes over the larger of expected/detected, so extras also cost."""
        return self.correct / max(self.expected, self.detected, 1)

    def __str__(self) -> str:
        return (
            f"{self.accuracy:.0%} ({self.correct}/{self.expected} correct, "
            f"{self.wrong_pitch} wrong pitch, {self.missed} missed, {self.extra} extra)"
        )


def parse_melody(text: str) -> list[int]:
    """'C4 C4 G4 G4' -> [60, 60, 67, 67]. Accepts sharps (C#4) and flats (Eb4)."""
    return [pretty_midi.note_name_to_number(name) for name in text.split()]


def score_pitches(detected: list[Note], expected: list[int]) -> Score:
    """Align the two pitch sequences (edit distance) and count what matched."""
    got = [n.pitch for n in detected]
    n, m = len(expected), len(got)
    cost = np.zeros((n + 1, m + 1), dtype=int)
    cost[:, 0] = np.arange(n + 1)
    cost[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = cost[i - 1, j - 1] + (expected[i - 1] != got[j - 1])
            cost[i, j] = min(sub, cost[i - 1, j] + 1, cost[i, j - 1] + 1)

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
# Hum-to-MIDI

## Problem
Songwriters often come up with melodies away from their instruments, but recording a voice memo leaves them with audio that has to be transcribed by ear later.

## Solution
I'm building an app that listens to my hummed or whistled melodies and turns them into clean MIDI I can drop straight into my DAW. My tool tracks the pitch of my voice, splits it into individual notes, and snaps them to the right key and beat, so my ideas go from my head to my project in seconds instead of getting lost in old voice memos.

## Core Libraries
- **torchcrepe**: detects the pitch of the hummed melody frame by frame
- **librosa**: loads the audio and estimates tempo for the beat grid
- **NumPy**: smooths the pitch curve and splits it into individual notes
- **pretty_midi**: writes the quantized notes out as a MIDI file

## Setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage
Record a hum as a WAV file (phone voice memos work once exported to WAV), then:

```bash
python scripts/transcribe.py samples/my_hum.wav                 # -> output/my_hum.mid
python scripts/transcribe.py samples/my_hum.wav --bpm 90        # force the tempo
python scripts/transcribe.py samples/my_hum.wav --grid 2        # snap to 8ths instead of 16ths
python scripts/transcribe.py samples/my_hum.wav --snap-key      # pull stray notes into the key
python scripts/transcribe.py samples/my_hum.wav --model full    # slower on CPU, slightly more accurate
python scripts/plot_pitch.py samples/my_hum.wav                 # see the raw pitch curve
```

Recording tips: hum on "mm" or "da" with a clear restart between repeated notes, keep the mic close, and leave a moment of silence at the start.

## Tuning it to your voice
List a few recordings and the notes you meant in `samples/melodies.txt`:

```
twinkle.wav | C4 C4 G4 G4 A4 A4 G4
scale.wav   | C4 D4 E4 F4 G4 A4 B4 C5
```

Then score them, and search for thresholds that suit your voice:

```bash
python scripts/evaluate.py --list samples/melodies.txt --sweep
```

## Tests
```bash
python -m pytest tests
```
The tests use synthetic hums (`tests/synth.py`) with scoops, vibrato, detuning, timing wobble and noise, so they run without a microphone.

## Eisenhower Matrix

|                   | **Urgent** | **Not Urgent** |
|-------------------|------------|----------------|
| **Important**     | **Do first**<br>• Load WAV and run pitch detection<br>• Segment the pitch curve into notes<br>• Export notes to a MIDI file (first end-to-end result) | **Schedule**<br>• Estimate tempo and quantize timings to a beat grid<br>• Snap notes to a detected key<br>• Tune thresholds (confidence, minimum note length) against test hums<br>• Write tests for note segmentation and quantization |
| **Not Important** | **Do quickly / keep minimal**<br>• Set up virtual environment and dependencies<br>• Record a handful of sample hums to test with<br>• Basic repo setup (.gitignore, folders) | **Drop for now**<br>• Live mic recording<br>• Web or desktop UI<br>• In-app MIDI playback<br>• Comparing against basic-pitch<br>• Docker and deployment |

**Focus:** finish the top-left quadrant first. A rough WAV-to-MIDI result beats a polished setup with no output.

## Video Link:

[Rafa's Demo Vid](https://drive.google.com/file/d/1ltT4fddmSxqUhfeIF1lgd7oSO8U3JGHp/view?usp=drive_link)
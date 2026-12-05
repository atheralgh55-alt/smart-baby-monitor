# Audio dataset sources

These clips are real published recordings, except `other_sounds/silence_synthetic.wav`, which is three seconds of digital silence (all samples zero). That file is only a silence check. It is not a recording of a baby.

## ESC-50

- Source: https://github.com/karolpiczak/ESC-50
- Paper: Karol J. Piczak, "ESC: Dataset for Environmental Sound Classification", 2015
- License: Creative Commons Attribution-NonCommercial 4.0 (CC BY-NC 4.0)
- Format: 5-second, mono, 16-bit PCM WAV, 44.1 kHz
- The filename list in `esc50.csv` is the official metadata from that repository

Folder mapping:

| Folder | ESC-50 category | Baby-specific? |
| --- | --- | --- |
| `crying/` | crying baby | Yes, the dataset label is baby cry |
| `coughing/` | coughing | No. These are general cough recordings |
| `laughing/` | laughing | No. These are general laughter recordings |
| `other_sounds/1-100210-A-36.wav` | vacuum cleaner | No |
| `other_sounds/1-101336-A-30.wav` | door knock | No |
| `other_sounds/1-155858-A-25.wav` | footsteps | No |
| `other_sounds/1-17367-A-10.wav` | rain | No |

ESC-50 has no separate baby-cough or baby-laugh category. A correct cough or laugh prediction in this project means the sound matches that event, not that a baby produced it.

## Speech

- File: `other_sounds/speech_ljspeech_0002.wav`
- Dataset: LJ Speech, clip `LJ001-0002`
- Canonical page: https://keithito.com/LJ-Speech-Dataset/
- License: public domain (LibriVox recording, public-domain book text)
- Used as normal background speech, labeled OTHER SOUND

## Synthetic silence

- File: `other_sounds/silence_synthetic.wav`
- 16 kHz, 16-bit, mono, all samples zero
- Used only as a silence check
- Labeled SILENCE in the test report

## Adding your own recordings

Put a WAV file in the matching folder:

- `audio_dataset/crying/`
- `audio_dataset/coughing/`
- `audio_dataset/laughing/`
- `audio_dataset/other_sounds/`

Name a silence recording so the filename starts with `silence`. Then run:

```text
python audio_file_test.py
```

The report uses the folder as the actual category. Do not rename a clip into another folder to change a result.

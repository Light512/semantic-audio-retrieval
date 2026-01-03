import os
import random
import librosa
import soundfile as sf
import numpy as np
from audiomentations import (
    Compose,
    AddGaussianNoise,
    TimeStretch,
    PitchShift,
    Shift
)

# ---------------- CONFIG ----------------
ROOT_DIR = "dataset"      # change if needed
TARGET_SAMPLES = 20
SR = None                # keep original sample rate
# ---------------------------------------

augmenter = Compose([
    AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.01, p=0.5),
    TimeStretch(min_rate=0.9, max_rate=1.1, p=0.5),
    PitchShift(min_semitones=-2, max_semitones=2, p=0.5),
    Shift(min_shift=-0.1, max_shift=0.1, shift_unit="fraction", p=0.5),
])

def load_wav(path):
    audio, sr = librosa.load(path, sr=SR)
    return audio, sr

def save_wav(path, audio, sr):
    audio = np.clip(audio, -1.0, 1.0)  # avoid clipping
    sf.write(path, audio, sr)

for class_name in os.listdir(ROOT_DIR):
    class_dir = os.path.join(ROOT_DIR, class_name)

    if not os.path.isdir(class_dir):
        continue

    wav_files = [f for f in os.listdir(class_dir) if f.lower().endswith(".wav")]

    if len(wav_files) == 0:
        print(f"[SKIP] {class_name} has no wav files")
        continue

    count = len(wav_files)
    aug_idx = 0

    while count < TARGET_SAMPLES:
        src_file = random.choice(wav_files)
        src_path = os.path.join(class_dir, src_file)

        audio, sr = load_wav(src_path)
        aug_audio = augmenter(samples=audio, sample_rate=sr)

        out_name = f"aug_{aug_idx}.wav"
        out_path = os.path.join(class_dir, out_name)

        save_wav(out_path, aug_audio, sr)

        wav_files.append(out_name)
        count += 1
        aug_idx += 1

    print(f"[DONE] {class_name}: {count} samples")

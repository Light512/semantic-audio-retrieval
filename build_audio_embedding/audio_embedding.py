import librosa
import numpy as np

def extract_audio_embedding(audio_path, sr=16000, duration=5):
    y, _ = librosa.load(audio_path, sr=sr, duration=duration)

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    emb = mel_db.mean(axis=1)
    emb = emb / np.linalg.norm(emb)  # normalize for cosine
    return emb.astype("float32")

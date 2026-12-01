from io import BytesIO
import librosa

def load_audio_bytes(audio_bytes):
    audio, sample_rate = librosa.load(
        BytesIO(audio_bytes),
        sr=None,
        mono=True,
    )
    return audio, sample_rate


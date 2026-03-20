"""
core/tts.py
-----------
Wake word için Türkçe TTS (Text-to-Speech) ses örnekleri üretir.

gTTS kullanarak verilen kelimeyi farklı hız ve varyasyonlarda
sentezler. Her 1 kelime için ~50 yapay ses örneği üretir.

İnternet bağlantısı gerektirir.
"""

import os
import io
import time
import numpy as np
import soundfile as sf
import librosa
from gtts import gTTS


SAMPLE_RATE = 16000

# Türkçe için farklı hız çarpanları
# gTTS slow=True/False + librosa time_stretch kombinasyonu
SPEED_RATES = [0.75, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.20, 1.35]

# Perde kaydırma adımları (yarı ton)
PITCH_STEPS = [-3, -2, -1, 0, 1, 2, 3]


def _gtts_to_numpy(word: str, slow: bool = False) -> np.ndarray | None:
    """
    gTTS ile kelimeyi Türkçe sentezler, numpy dizisine çevirir.
    """
    try:
        tts = gTTS(text=word, lang='tr', slow=slow)
        mp3_buffer = io.BytesIO()
        tts.write_to_fp(mp3_buffer)
        mp3_buffer.seek(0)

        audio, _ = librosa.load(mp3_buffer, sr=SAMPLE_RATE, mono=True)
        return audio
    except Exception as e:
        print(f"[tts] gTTS hatası: {e}")
        return None


def synthesize(word: str, output_dir: str) -> dict:
    """
    Verilen kelime için TTS örnekleri üretir ve output_dir'e kaydeder.

    Döndürür:
        {
          'count': int,        # üretilen örnek sayısı
          'errors': list[str]  # varsa hatalar
        }
    """
    os.makedirs(output_dir, exist_ok=True)

    errors = []
    count = 0

    print(f"[tts] '{word}' için TTS örnekleri üretiliyor...")

    for slow in [False, True]:
        audio = _gtts_to_numpy(word, slow=slow)
        if audio is None:
            errors.append(f"slow={slow} için ses üretilemedi.")
            continue

        speed_label = "yavaş" if slow else "normal"

        for speed in SPEED_RATES:
            for pitch in PITCH_STEPS:
                try:
                    pitch_tag = f"p{'+' if pitch >= 0 else ''}{pitch}"
                    filename  = f"tts_{speed_label}_s{int(speed*100)}_{pitch_tag}.wav"
                    filepath  = os.path.join(output_dir, filename)

                    # Zaten varsa atla
                    if os.path.exists(filepath):
                        count += 1
                        continue

                    out = audio.copy()
                    if speed != 1.0:
                        out = librosa.effects.time_stretch(out, rate=speed)
                    if pitch != 0:
                        out = librosa.effects.pitch_shift(out, sr=SAMPLE_RATE, n_steps=pitch)

                    sf.write(filepath, out, SAMPLE_RATE)
                    count += 1

                except Exception as e:
                    errors.append(f"speed={speed} pitch={pitch}: {e}")

        # gTTS rate limit aşmamak için kısa bekleme
        time.sleep(0.5)

    print(f"[tts] Tamamlandı: {count} TTS örneği üretildi.")
    if errors:
        print(f"[tts] {len(errors)} hata:")
        for err in errors:
            print(f"  ! {err}")

    return {'count': count, 'errors': errors}


def run_tts(recordings_dir: str, wake_word: str) -> dict:
    """
    Ana fonksiyon: recordings_dir/wake_word/tts/ klasörüne TTS örnekleri üretir.
    """
    safe_name = ''.join(
        c if c.isalnum() or c in '-_' else '_' for c in wake_word
    ).lower()

    tts_dir = os.path.join(recordings_dir, safe_name, 'tts')

    return synthesize(wake_word, tts_dir)
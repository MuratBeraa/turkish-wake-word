"""
core/augment.py
---------------
.webm kayıtlarını .wav'a çevirir ve veri çoğaltma (augmentation) uygular.

Her 1 kayıttan ~15 yeni örnek üretir:
  - Orijinal
  - Hızlandırılmış (x1.1, x1.2)
  - Yavaşlatılmış (x0.85, x0.9)
  - Arkaplan gürültüsü eklenmiş (3 farklı seviye)
  - Perde kaydırılmış (pitch shift +1, -1, +2 yarı ton)
  - Ses seviyesi değiştirilmiş (düşük, yüksek)
  - Hafif yankı eklenmiş
"""

import os
import shutil
import random
import numpy as np
import soundfile as sf
import librosa


def _find_ffmpeg() -> str | None:
    """
    ffmpeg yürütülebilir dosyasını bulur.
    Önce PATH'e bakar, bulamazsa yaygın kurulum konumlarını tarar.
    """
    if shutil.which("ffmpeg"):
        return shutil.which("ffmpeg")

    candidates = [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files (x86)\ffmpeg\bin\ffmpeg.exe",
    ]

    winget_base = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages")
    if os.path.isdir(winget_base):
        for pkg in os.listdir(winget_base):
            if "ffmpeg" in pkg.lower():
                for root, dirs, files in os.walk(os.path.join(winget_base, pkg)):
                    if "ffmpeg.exe" in files:
                        candidates.append(os.path.join(root, "ffmpeg.exe"))

    for path in candidates:
        if os.path.isfile(path):
            return path

    return None


# pydub import edilmeden ÖNCE PATH'e ekle
_ffmpeg_path = _find_ffmpeg()
if _ffmpeg_path:
    _ffmpeg_dir = os.path.dirname(_ffmpeg_path)
    os.environ["PATH"] = _ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
else:
    print(
        "[augment] UYARI: ffmpeg bulunamadı!\n"
        "  Kurulum: https://ffmpeg.org/download.html\n"
        "  Windows: winget install ffmpeg\n"
        "  macOS:   brew install ffmpeg\n"
        "  Linux:   sudo apt install ffmpeg"
    )

from pydub import AudioSegment  # noqa: E402 — PATH ayarından sonra import edilmeli


# Augmentation parametreleri
SPEED_RATES   = [0.85, 0.9, 1.1, 1.2]
PITCH_STEPS   = [-2, -1, 1, 2]
NOISE_LEVELS  = [0.003, 0.007, 0.012]
VOLUME_SCALES = [0.6, 1.4]
SAMPLE_RATE   = 16000  # Wake word modelleri için standart


def webm_to_wav(webm_path: str, wav_path: str) -> bool:
    """
    .webm uzantılı dosyayı .wav formatına çevirir.
    Tarayıcılar bazen WAV verisini .webm uzantısıyla kaydeder —
    her iki durumu da handle eder.
    """
    try:
        # Önce direkt librosa ile okumayı dene (WAV içerikli webm için)
        audio, sr = librosa.load(webm_path, sr=SAMPLE_RATE, mono=True)
        sf.write(wav_path, audio, SAMPLE_RATE)
        return True
    except Exception:
        pass

    # Başarısız olursa pydub/ffmpeg ile dene
    try:
        audio = AudioSegment.from_file(webm_path)
        audio = audio.set_frame_rate(SAMPLE_RATE).set_channels(1)
        audio.export(wav_path, format="wav")
        return True
    except Exception as e:
        print(f"[augment] webm→wav hatası: {e}")
        return False


def load_wav(path: str) -> tuple[np.ndarray, int]:
    """Ses dosyasını yükler, mono 16kHz'e normalize eder."""
    audio, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return audio, sr


def save_wav(audio: np.ndarray, path: str):
    """Numpy dizisini .wav olarak kaydeder."""
    sf.write(path, audio, SAMPLE_RATE)


def augment_speed(audio: np.ndarray, rate: float) -> np.ndarray:
    """Sesi hızlandırır veya yavaşlatır (pitch değişmez)."""
    return librosa.effects.time_stretch(audio, rate=rate)


def augment_pitch(audio: np.ndarray, steps: float) -> np.ndarray:
    """Perde kaydırır (hız değişmez)."""
    return librosa.effects.pitch_shift(audio, sr=SAMPLE_RATE, n_steps=steps)


def augment_noise(audio: np.ndarray, level: float) -> np.ndarray:
    """Gaussian gürültü ekler."""
    noise = np.random.normal(0, level, len(audio))
    return np.clip(audio + noise, -1.0, 1.0)


def augment_volume(audio: np.ndarray, scale: float) -> np.ndarray:
    """Ses seviyesini değiştirir."""
    return np.clip(audio * scale, -1.0, 1.0)


def augment_echo(audio: np.ndarray, delay_ms: int = 80, decay: float = 0.3) -> np.ndarray:
    """Hafif yankı ekler."""
    delay_samples = int(SAMPLE_RATE * delay_ms / 1000)
    echo = np.zeros_like(audio)
    echo[delay_samples:] = audio[:-delay_samples] * decay
    return np.clip(audio + echo, -1.0, 1.0)


def process_recordings(recordings_dir: str, wake_word: str) -> dict:
    """
    Ana fonksiyon: recordings_dir/wake_word/ klasöründeki .webm dosyalarını
    önce .wav'a çevirir, sonra augmentation uygular.
    Zaten işlenmiş dosyaları atlar — tekrar çalıştırılabilir.

    Döndürür:
        {
          'wav_count': int,       # dönüştürülen .wav sayısı
          'aug_count': int,       # üretilen augmented örnek sayısı
          'output_dir': str,      # çıktı klasörü
          'errors': list[str]     # varsa hatalar
        }
    """
    safe_name = ''.join(
        c if c.isalnum() or c in '-_' else '_' for c in wake_word
    ).lower()

    input_dir = os.path.join(recordings_dir, safe_name)
    wav_dir   = os.path.join(input_dir, 'wav')
    aug_dir   = os.path.join(input_dir, 'augmented')

    os.makedirs(wav_dir, exist_ok=True)
    os.makedirs(aug_dir, exist_ok=True)

    errors    = []
    wav_count = 0
    aug_count = 0

    # 1. Adım: .webm → .wav (zaten varsa atla)
    webm_files = [f for f in os.listdir(input_dir) if f.endswith('.webm')]
    if not webm_files:
        return {
            'wav_count': 0,
            'aug_count': 0,
            'output_dir': aug_dir,
            'errors': ['Hiç .webm dosyası bulunamadı.']
        }

    print(f"[augment] {len(webm_files)} .webm dosyası kontrol ediliyor...")
    for webm_file in webm_files:
        webm_path = os.path.join(input_dir, webm_file)
        wav_name  = webm_file.replace('.webm', '.wav')
        wav_path  = os.path.join(wav_dir, wav_name)

        if os.path.exists(wav_path):
            print(f"  → {wav_name} zaten var, atlandı.")
            wav_count += 1
            continue

        if webm_to_wav(webm_path, wav_path):
            wav_count += 1
            print(f"  ✓ {webm_file} → {wav_name}")
        else:
            errors.append(f"{webm_file} dönüştürülemedi.")

    # 2. Adım: Her .wav için augmentation (zaten varsa atla)
    wav_files    = [f for f in os.listdir(wav_dir) if f.endswith('.wav')]
    existing_aug = set(os.listdir(aug_dir))

    skipped = 0
    print(f"\n[augment] {len(wav_files)} .wav dosyasına augmentation uygulanıyor...")

    for wav_file in wav_files:
        wav_path = os.path.join(wav_dir, wav_file)
        base     = wav_file.replace('.wav', '')

        try:
            audio, _ = load_wav(wav_path)
        except Exception as e:
            errors.append(f"{wav_file} yüklenemedi: {e}")
            continue

        def _save(out_audio: np.ndarray, filename: str):
            nonlocal aug_count, skipped
            if filename in existing_aug:
                skipped += 1
                aug_count += 1
                return
            save_wav(out_audio, os.path.join(aug_dir, filename))
            aug_count += 1

        # Orijinal
        _save(audio, f"{base}_orig.wav")

        # Hız değişimi
        for rate in SPEED_RATES:
            try:
                _save(augment_speed(audio, rate), f"{base}_speed{int(rate*100)}.wav")
            except Exception as e:
                errors.append(f"speed {rate}: {e}")

        # Perde kaydırma
        for steps in PITCH_STEPS:
            try:
                tag = f"p{'+' if steps > 0 else ''}{steps}"
                _save(augment_pitch(audio, steps), f"{base}_pitch{tag}.wav")
            except Exception as e:
                errors.append(f"pitch {steps}: {e}")

        # Gürültü
        for level in NOISE_LEVELS:
            try:
                _save(augment_noise(audio, level), f"{base}_noise{int(level*1000)}.wav")
            except Exception as e:
                errors.append(f"noise {level}: {e}")

        # Ses seviyesi
        for scale in VOLUME_SCALES:
            try:
                _save(augment_volume(audio, scale), f"{base}_vol{int(scale*10)}.wav")
            except Exception as e:
                errors.append(f"volume {scale}: {e}")

        # Yankı
        try:
            _save(augment_echo(audio), f"{base}_echo.wav")
        except Exception as e:
            errors.append(f"echo: {e}")

    print(f"\n[augment] Tamamlandı: {wav_count} wav, {aug_count} augmented örnek")
    if skipped:
        print(f"[augment] {skipped} dosya zaten vardı, atlandı.")
    if errors:
        print(f"[augment] {len(errors)} hata:")
        for err in errors:
            print(f"  ! {err}")

    return {
        'wav_count':  wav_count,
        'aug_count':  aug_count,
        'output_dir': aug_dir,
        'errors':     errors
    }
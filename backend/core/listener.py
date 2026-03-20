"""
core/listener.py
----------------
Gerçek zamanlı wake word tespiti.

Mikrofonu sürekli dinler, kayan pencere ile modele sorar.
Wake word algılandığında callback fonksiyonunu çağırır.

Kullanım:
    from core.listener import WakeWordListener

    def on_detected():
        print("Hermes algılandı!")

    listener = WakeWordListener("recordings/hermes/hermes.onnx", on_detected)
    listener.start()
"""

import threading
import numpy as np
import librosa
import onnxruntime as ort


SAMPLE_RATE    = 16000
N_MELS         = 32
FRAMES         = 76
WINDOW_SEC     = 1.5
STEP_SEC       = 0.5
THRESHOLD      = 0.984
COOLDOWN_SEC   = 3.0   # Tetikleme sonrası 3 saniye bekle


def audio_to_mel(audio: np.ndarray) -> np.ndarray:
    """Ses verisini mel spektrograma çevirir — train.py ile aynı."""
    target_len = int(SAMPLE_RATE * WINDOW_SEC)
    if len(audio) > target_len:
        audio = audio[:target_len]
    else:
        audio = np.pad(audio, (0, target_len - len(audio)))

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_mels=N_MELS,
        hop_length=320,
        n_fft=1024
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    if mel_db.shape[1] > FRAMES:
        mel_db = mel_db[:, :FRAMES]
    elif mel_db.shape[1] < FRAMES:
        mel_db = np.pad(mel_db, ((0, 0), (0, FRAMES - mel_db.shape[1])))

    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-8)
    return mel_db.astype(np.float32)


class WakeWordListener:
    def __init__(self, model_path: str, on_detected, cooldown_sec: float = COOLDOWN_SEC):
        """
        model_path:   .onnx dosyasının yolu
        on_detected:  Wake word algılandığında çağrılacak fonksiyon
        cooldown_sec: Tetikleme sonrası bekleme süresi (çift algılamayı önler)
        """
        self.model_path   = model_path
        self.on_detected  = on_detected
        self.cooldown_sec = cooldown_sec

        self._session     = None
        self._running     = False
        self._thread      = None
        self._cooldown    = False

        self._load_model()

    def _load_model(self):
        """ONNX modelini yükler."""
        try:
            self._session = ort.InferenceSession(
                self.model_path,
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
            self._input_name = self._session.get_inputs()[0].name
            print(f"[listener] Model yüklendi: {self.model_path}")
        except Exception as e:
            print(f"[listener] Model yüklenemedi: {e}")
            raise

    def _predict(self, audio: np.ndarray) -> float:
        """Ses verisini modele sorar, 0..1 arası olasılık döndürür."""
        mel   = audio_to_mel(audio)
        inp   = mel[np.newaxis, np.newaxis, :, :]  # (1, 1, N_MELS, FRAMES)
        out   = self._session.run(None, {self._input_name: inp})
        return float(out[0][0][0])

    def _listen_loop(self):
        """Mikrofonu dinleyen ana döngü."""
        import pyaudio

        chunk      = int(SAMPLE_RATE * STEP_SEC)
        window_len = int(SAMPLE_RATE * WINDOW_SEC)
        buffer     = np.zeros(window_len, dtype=np.float32)

        pa     = pyaudio.PyAudio()
        stream = pa.open(
            rate=SAMPLE_RATE,
            channels=1,
            format=pyaudio.paFloat32,
            input=True,
            frames_per_buffer=chunk
        )

        print(f"[listener] Dinleniyor... (eşik: {THRESHOLD})")

        try:
            while self._running:
                raw   = stream.read(chunk, exception_on_overflow=False)
                chunk_audio = np.frombuffer(raw, dtype=np.float32)

                # Kayan pencere: eski veriyi sola kaydır, yeniyi sona ekle
                buffer = np.roll(buffer, -len(chunk_audio))
                buffer[-len(chunk_audio):] = chunk_audio

                score = self._predict(buffer)

                if score >= THRESHOLD and not self._cooldown:
                    print(f"[listener] Wake word algılandı! (skor: {score:.3f})")
                    self._cooldown = True
                    # Tamponu sıfırla — aynı sesin tekrar algılanmasını önle
                    buffer = np.zeros(window_len, dtype=np.float32)
                    threading.Thread(
                        target=self._reset_cooldown, daemon=True
                    ).start()
                    if self.on_detected:
                        self.on_detected()

        finally:
            stream.stop_stream()
            stream.close()
            pa.terminate()

    def _reset_cooldown(self):
        """Cooldown süresini bekler, sonra sıfırlar."""
        import time
        time.sleep(self.cooldown_sec)
        self._cooldown = False

    def start(self):
        """Dinlemeyi başlatır (arka planda)."""
        if self._running:
            print("[listener] Zaten çalışıyor.")
            return
        self._running = True
        self._thread  = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()
        print("[listener] Başlatıldı.")

    def stop(self):
        """Dinlemeyi durdurur."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        print("[listener] Durduruldu.")
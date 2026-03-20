"""
core/train.py
-------------
openWakeWord kullanarak wake word modeli eğitir.

Giriş:
  - recordings/<wake_word>/augmented/  → pozitif örnekler
  - recordings/<wake_word>/tts/        → TTS pozitif örnekler
  - data/negatives/                    → negatif örnekler

Çıkış:
  - recordings/<wake_word>/<wake_word>.onnx  → model dosyası
"""

import os
import glob
import numpy as np
import torch
import torch.nn as nn
import soundfile as sf
import librosa
from torch.utils.data import Dataset, DataLoader


SAMPLE_RATE   = 16000
N_MELS        = 32      # Mel spektrogram boyutu
FRAMES        = 76      # ~1.5 saniye
BATCH_SIZE    = 32
EPOCHS        = 100
LEARNING_RATE = 0.001
DEVICE        = 'cuda' if torch.cuda.is_available() else 'cpu'


# ─── Mel Spektrogram ──────────────────────────────────────────────────────────

def audio_to_mel(audio: np.ndarray) -> np.ndarray:
    """
    Ses verisini sabit boyutlu mel spektrograma çevirir.
    Çıktı: (N_MELS, FRAMES) shape
    """
    # 1.5 saniyelik pencereye kırp veya doldur
    target_len = int(SAMPLE_RATE * 1.5)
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

    # Sabit FRAMES boyutuna getir
    if mel_db.shape[1] > FRAMES:
        mel_db = mel_db[:, :FRAMES]
    elif mel_db.shape[1] < FRAMES:
        pad = FRAMES - mel_db.shape[1]
        mel_db = np.pad(mel_db, ((0, 0), (0, pad)))

    # Normalize et [-1, 1]
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-8)
    return mel_db.astype(np.float32)


def load_audio(path: str) -> np.ndarray | None:
    """Ses dosyasını yükler, 16kHz mono'ya çevirir."""
    try:
        audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        return audio
    except Exception as e:
        print(f"[train] Ses yüklenemedi {path}: {e}")
        return None


# ─── Dataset ──────────────────────────────────────────────────────────────────

class WakeWordDataset(Dataset):
    def __init__(self, samples: list[tuple[np.ndarray, int]]):
        """
        samples: [(mel_spectrogram, label), ...]
        label: 1 = wake word, 0 = negatif
        """
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        mel, label = self.samples[idx]
        return torch.tensor(mel).unsqueeze(0), torch.tensor(label, dtype=torch.float32)


# ─── Model ────────────────────────────────────────────────────────────────────

class WakeWordModel(nn.Module):
    """
    Hafif CNN modeli — wake word tespiti için.
    Giriş: (batch, 1, N_MELS, FRAMES)
    Çıkış: (batch, 1) — 0..1 arası olasılık
    """
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(8, 19))
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.fc(self.conv(x))


# ─── Eğitim ───────────────────────────────────────────────────────────────────

def train_model(recordings_dir: str, wake_word: str) -> dict:
    """
    Ana eğitim fonksiyonu.

    Döndürür:
        {
          'model_path': str,    # .onnx dosya yolu
          'accuracy': float,    # doğrulama doğruluğu
          'epochs': int,
          'error': str | None
        }
    """
    print(f"\n[train] Cihaz: {DEVICE}")
    if DEVICE == 'cuda':
        print(f"[train] GPU: {torch.cuda.get_device_name(0)}")

    safe_name = ''.join(
        c if c.isalnum() or c in '-_' else '_' for c in wake_word
    ).lower()

    word_dir  = os.path.join(recordings_dir, safe_name)
    aug_dir   = os.path.join(word_dir, 'augmented')
    tts_dir   = os.path.join(word_dir, 'tts')
    neg_dir   = os.path.join(os.path.dirname(os.path.dirname(recordings_dir)), 'data', 'negatives')
    model_dir = word_dir

    # ── 1. Pozitif örnekleri yükle ──
    pos_files = (
        glob.glob(os.path.join(aug_dir, '*.wav')) +
        glob.glob(os.path.join(tts_dir, '*.wav'))
    )

    if not pos_files:
        return {
            'model_path': None,
            'accuracy': 0.0,
            'epochs': 0,
            'error': 'Pozitif örnek bulunamadı. Önce augmentation ve TTS çalıştırın.'
        }

    print(f"[train] {len(pos_files)} pozitif örnek yükleniyor...")
    samples = []
    for path in pos_files:
        audio = load_audio(path)
        if audio is not None:
            mel = audio_to_mel(audio)
            samples.append((mel, 1))

    # ── 2. Negatif örnekleri yükle ──
    neg_files = []
    if os.path.exists(neg_dir):
        neg_files += glob.glob(os.path.join(neg_dir, '**', '*.wav'), recursive=True)
        neg_files += glob.glob(os.path.join(neg_dir, '**', '*.mp3'), recursive=True)

    if not neg_files:
        print("[train] Negatif örnek klasörü boş — sentetik negatifler üretiliyor...")
        for path in pos_files[:50]:
            audio = load_audio(path)
            if audio is not None:
                noise = np.random.normal(0, 0.1, len(audio)).astype(np.float32)
                mel = audio_to_mel(noise)
                samples.append((mel, 0))
    else:
        # Negatif sayısını pozitifle dengele
        np.random.shuffle(neg_files)
        neg_files = neg_files[:len(pos_files)]
        print(f"[train] {len(neg_files)} negatif örnek yükleniyor...")
        for path in neg_files:
            audio = load_audio(path)
            if audio is not None:
                mel = audio_to_mel(audio)
                samples.append((mel, 0))

    print(f"[train] Toplam: {len(samples)} örnek "
          f"({sum(1 for _, l in samples if l == 1)} pozitif, "
          f"{sum(1 for _, l in samples if l == 0)} negatif)")

    # ── 3. Dataset ve DataLoader ──
    np.random.shuffle(samples)
    split     = int(len(samples) * 0.8)
    train_set = WakeWordDataset(samples[:split])
    val_set   = WakeWordDataset(samples[split:])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE)

    # ── 4. Model, optimizer, loss ──
    model     = WakeWordModel().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5, verbose=False
    )

    # ── 5. Eğitim döngüsü ──
    best_val_acc = 0.0
    best_state   = None

    print(f"\n[train] Eğitim başlıyor — {EPOCHS} epoch, batch={BATCH_SIZE}")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            pred = model(X).squeeze(1)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Doğrulama
        model.eval()
        correct = 0
        val_loss = 0.0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                pred = model(X).squeeze(1)
                val_loss += criterion(pred, y).item()
                correct  += ((pred > 0.5) == y.bool()).sum().item()

        val_acc = correct / len(val_set)
        scheduler.step(val_loss)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d}/{EPOCHS} — "
                  f"train_loss: {train_loss/len(train_loader):.4f} — "
                  f"val_acc: {val_acc:.2%}")

    # ── 6. En iyi modeli ONNX olarak kaydet ──
    model.load_state_dict(best_state)
    model.eval()

    onnx_path = os.path.join(model_dir, f"{safe_name}.onnx")
    dummy     = torch.zeros(1, 1, N_MELS, FRAMES).to(DEVICE)

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
        opset_version=11
    )

    print(f"\n[train] Model kaydedildi: {onnx_path}")
    print(f"[train] En iyi doğrulama doğruluğu: {best_val_acc:.2%}")

    return {
        'model_path': onnx_path,
        'accuracy':   round(best_val_acc, 4),
        'epochs':     EPOCHS,
        'error':      None
    }
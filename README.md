# Turkish Wake Word / Türkçe Uyandırma Kelimesi

> Kendi uyandırma kelimeni eğit. Türkçe, açık kaynak, tamamen lokal.  
> Train your own wake word. Turkish, open source, runs fully locally.

---

## 🇹🇷 Türkçe

### Nedir?

Turkish Wake Word, Türkçe konuşan geliştiricilerin kendi sesli asistanları için özel uyandırma kelimesi modeli oluşturmasını sağlayan açık kaynaklı bir araçtır.

Mikrofona birkaç kez kelimeni söyle → model eğitilir → `.onnx` dosyasını indir → Python asistanına tak.

### Özellikler

- Tarayıcı üzerinden ses kaydı veya dosya yükleme
- Otomatik veri çoğaltma (augmentation) ile az kayıttan çok örnek üretme
- Türkçe TTS ile yapay ses verisi üretme
- GPU destekli model eğitimi (CUDA)
- Gizlilik odaklı — ses verileri sunucuya gönderilmez, sadece kendi bilgisayarında işlenir
- `.onnx` formatında model çıktısı — her platforma taşınabilir

### Gereksinimler

- Python 3.11
- [ffmpeg](https://ffmpeg.org/download.html)
- NVIDIA GPU (opsiyonel, CPU ile de çalışır)

### Kurulum

```bash
git clone https://github.com/MuratBeraa/turkish-wake-word.git
cd turkish-wake-word/backend

# PyTorch — GPU (CUDA 12.1)
py -3.11 -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Diğer bağımlılıklar
py -3.11 -m pip install -r requirements.txt
```

### Kullanım

**1. Backend'i başlat**
```bash
cd backend
py -3.11 app.py
```

**2. Frontend'i başlat**
```bash
cd frontend
python -m http.server 8000
```

**3. Tarayıcıda aç**
```
http://localhost:8000
```

**4. Modeli Python asistanına tak**
```python
from core.listener import WakeWordListener

def asistan_uyan():
    print("Uyandım! Dinliyorum...")

listener = WakeWordListener("hermes.onnx", asistan_uyan)
listener.start()

import time
while True:
    time.sleep(0.1)
```

### Negatif Örnekler (Opsiyonel ama önerilir)

Modelin doğruluğunu artırmak için Mozilla Common Voice Türkçe veri setinden negatif örnekler ekleyebilirsin:

1. [Mozilla Common Voice](https://commonvoice.mozilla.org/datasets) → Turkish → İndir
2. `clips/` klasöründen 500 `.mp3` dosyasını `data/negatives/` klasörüne kopyala

```powershell
# Windows PowerShell
$source = "indirdiğin\klasör\clips"
$dest   = "turkish-wake-word\data\negatives"
New-Item -ItemType Directory -Force -Path $dest
Get-ChildItem $source -Filter "*.mp3" | Select-Object -First 500 | Copy-Item -Destination $dest
```

---

## 🇬🇧 English

### What is it?

Turkish Wake Word is an open-source tool that allows Turkish-speaking developers to create custom wake word models for their voice assistants.

Record your word a few times → model trains → download `.onnx` → plug into your Python assistant.

### Features

- Browser-based audio recording or file upload
- Data augmentation — generates hundreds of samples from a few recordings
- Turkish TTS for synthetic training data
- GPU-accelerated training (CUDA)
- Privacy-first — audio never leaves your computer
- `.onnx` output — runs on any platform

### Requirements

- Python 3.11
- [ffmpeg](https://ffmpeg.org/download.html)
- NVIDIA GPU (optional, CPU works too)

### Installation

```bash
git clone https://github.com/MuratBeraa/turkish-wake-word.git
cd turkish-wake-word/backend

# PyTorch — GPU (CUDA 12.1)
py -3.11 -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Other dependencies
py -3.11 -m pip install -r requirements.txt
```

### Usage

**1. Start the backend**
```bash
cd backend
py -3.11 app.py
```

**2. Start the frontend**
```bash
cd frontend
python -m http.server 8000
```

**3. Open in browser**
```
http://localhost:8000
```

**4. Use in your Python assistant**
```python
from core.listener import WakeWordListener

def on_wake():
    print("Wake word detected! Listening...")

listener = WakeWordListener("hermes.onnx", on_wake)
listener.start()

import time
while True:
    time.sleep(0.1)
```

### Negative Examples (Optional but recommended)

To improve model accuracy, add negative examples from Mozilla Common Voice Turkish dataset:

1. Go to [Mozilla Common Voice](https://commonvoice.mozilla.org/datasets) → Turkish → Download
2. Copy 500 `.mp3` files from `clips/` to `data/negatives/`

```bash
# Linux / macOS
ls /path/to/clips/*.mp3 | head -500 | xargs -I{} cp {} data/negatives/
```

---

## Proje Yapısı / Project Structure

```
turkish-wake-word/
├── frontend/
│   ├── index.html       # Web arayüzü / Web UI
│   ├── style.css
│   └── app.js
├── backend/
│   ├── app.py           # Flask API
│   ├── requirements.txt
│   └── core/
│       ├── augment.py   # Veri çoğaltma / Data augmentation
│       ├── tts.py       # Türkçe TTS
│       ├── train.py     # Model eğitimi / Model training
│       └── listener.py  # Gerçek zamanlı algılama / Real-time detection
├── data/
│   └── negatives/       # Negatif ses örnekleri / Negative audio samples
└── README.md
```

---

## Lisans / License

MIT License — Özgürce kullan, değiştir, dağıt. / Free to use, modify, distribute.

---

## Katkı / Contributing

Pull request ve issue'lar memnuniyetle karşılanır.
Pull requests and issues are welcome.

**Murat Beraa** — [@MuratBeraa](https://github.com/MuratBeraa)
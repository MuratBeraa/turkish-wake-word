import os
import threading
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from core.augment import process_recordings
from core.tts import run_tts
from core.train import train_model

app = Flask(__name__)
CORS(app)

RECORDINGS_DIR = os.path.join(os.path.dirname(__file__), 'recordings')
os.makedirs(RECORDINGS_DIR, exist_ok=True)


@app.route('/health', methods=['GET'])
def health():
    """Sunucunun ayakta olup olmadığını kontrol eder."""
    return jsonify({'status': 'ok'})


@app.route('/upload', methods=['POST'])
def upload():
    """
    Frontend'den gelen ses kayıtlarını ve wake word ismini alır.
    Kayıtları recordings/<wake_word>/ klasörüne kaydeder.
    """
    # Wake word ismini al
    wake_word = request.form.get('wake_word', '').strip()
    if not wake_word:
        return jsonify({'error': 'Wake word boş olamaz.'}), 400

    # Güvenli klasör ismi oluştur (boşluk → alt çizgi, özel karakter yok)
    safe_name = ''.join(c if c.isalnum() or c in '-_' else '_' for c in wake_word).lower()
    save_dir = os.path.join(RECORDINGS_DIR, safe_name)
    os.makedirs(save_dir, exist_ok=True)

    # Gelen dosyaları kaydet
    files = request.files.getlist('recordings')
    if not files:
        return jsonify({'error': 'Hiç ses dosyası gönderilmedi.'}), 400

    saved = []
    for i, file in enumerate(files, start=1):
        filename = f'kayit_{i:02d}.webm'
        filepath = os.path.join(save_dir, filename)
        file.save(filepath)
        saved.append(filename)

    return jsonify({
        'status': 'ok',
        'wake_word': wake_word,
        'saved_dir': save_dir,
        'files': saved,
        'count': len(saved)
    })


@app.route('/train', methods=['POST'])
def train():
    """
    İleride model eğitimini başlatacak endpoint.
    Şimdilik sadece kayıtların var olup olmadığını kontrol eder.
    """
    data = request.get_json()
    wake_word = (data or {}).get('wake_word', '').strip()
    if not wake_word:
        return jsonify({'error': 'Wake word boş olamaz.'}), 400

    safe_name = ''.join(c if c.isalnum() or c in '-_' else '_' for c in wake_word).lower()
    save_dir = os.path.join(RECORDINGS_DIR, safe_name)

    if not os.path.exists(save_dir):
        return jsonify({'error': f'"{wake_word}" için kayıt bulunamadı.'}), 404

    files = [f for f in os.listdir(save_dir) if f.endswith('.webm')]
    if len(files) < 5:
        return jsonify({'error': f'En az 5 kayıt gerekli, şu an {len(files)} kayıt var.'}), 400

    def run_augment():
        print(f"\n[train] '{wake_word}' için augmentation başlıyor...")
        aug_result = process_recordings(RECORDINGS_DIR, wake_word)
        print(f"[train] Augmentation bitti: {aug_result['aug_count']} örnek üretildi.")

        print(f"\n[train] '{wake_word}' için TTS başlıyor...")
        tts_result = run_tts(RECORDINGS_DIR, wake_word)
        print(f"[train] TTS bitti: {tts_result['count']} örnek üretildi.")

        total = aug_result['aug_count'] + tts_result['count']
        print(f"\n[train] Toplam eğitim verisi: {total} örnek.")

        print(f"\n[train] Model eğitimi başlıyor...")
        train_result = train_model(RECORDINGS_DIR, wake_word)

        if train_result['error']:
            print(f"[train] HATA: {train_result['error']}")
        else:
            print(f"[train] ✓ Model hazır: {train_result['model_path']}")
            print(f"[train] ✓ Doğrulama doğruluğu: {train_result['accuracy']:.2%}")

    thread = threading.Thread(target=run_augment, daemon=True)
    thread.start()

    return jsonify({
        'status': 'ok',
        'message': f'"{wake_word}" için eğitim kuyruğa alındı.',
        'recording_count': len(files)
    })


@app.route('/status/<wake_word>', methods=['GET'])
def status(wake_word):
    """Model eğitiminin tamamlanıp tamamlanmadığını kontrol eder."""
    safe_name = ''.join(c if c.isalnum() or c in '-_' else '_' for c in wake_word).lower()
    model_path = os.path.join(RECORDINGS_DIR, safe_name, f'{safe_name}.onnx')

    if os.path.exists(model_path):
        size_kb = os.path.getsize(model_path) // 1024
        return jsonify({
            'status': 'ready',
            'model': f'{safe_name}.onnx',
            'size_kb': size_kb
        })
    return jsonify({'status': 'training'})


@app.route('/download/<wake_word>', methods=['GET'])
def download(wake_word):
    """Eğitilmiş .onnx modelini indirir."""
    safe_name = ''.join(c if c.isalnum() or c in '-_' else '_' for c in wake_word).lower()
    model_path = os.path.join(RECORDINGS_DIR, safe_name, f'{safe_name}.onnx')

    if not os.path.exists(model_path):
        return jsonify({'error': 'Model henüz hazır değil.'}), 404

    return send_file(
        model_path,
        as_attachment=True,
        download_name=f'{safe_name}.onnx',
        mimetype='application/octet-stream'
    )


if __name__ == '__main__':
    print("Turkish Wake Word — Backend başlatılıyor...")
    print(f"Kayıtlar şuraya kaydedilecek: {RECORDINGS_DIR}")
    app.run(debug=True, port=5000)
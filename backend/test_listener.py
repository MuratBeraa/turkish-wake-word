"""
test_listener.py
----------------
Wake word modelini gerçek zamanlı test eder.

Kullanım:
    py -3.11 test_listener.py hermes
"""

import sys
import os
import time

def main():
    wake_word = sys.argv[1] if len(sys.argv) > 1 else "hermes"
    safe_name = ''.join(
        c if c.isalnum() or c in '-_' else '_' for c in wake_word
    ).lower()

    model_path = os.path.join(
        os.path.dirname(__file__),
        'recordings', safe_name, f'{safe_name}.onnx'
    )

    if not os.path.exists(model_path):
        print(f"Model bulunamadı: {model_path}")
        print("Önce 'Modeli eğit' butonuna bas.")
        sys.exit(1)

    from core.listener import WakeWordListener

    detect_count = 0

    def on_detected():
        nonlocal detect_count
        detect_count += 1
        print(f"\n🎯 '{wake_word}' algılandı! (toplam: {detect_count})\n")

    print(f"Model: {model_path}")
    print(f"'{wake_word}' kelimesini söylemeyi dene!")
    print("Çıkmak için Ctrl+C\n")

    listener = WakeWordListener(model_path, on_detected)
    listener.start()

    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nDurduruldu.")
        listener.stop()

if __name__ == '__main__':
    main()
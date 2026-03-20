const TOTAL_RECORDINGS = 10;
const REC_DURATION_MS = 1800;
const BACKEND_URL = 'http://localhost:5000';

let recCount = 0;
let recording = false;
let mediaRecorder = null;
let audioChunks = [];
let uploadedFiles = [];

// Wake word güncellemesi
async function updateWord(val) {
  const w = val.trim() || 'Hermes';
  document.getElementById('word-display').textContent = w;
  checkReady();

  // Mevcut model var mı kontrol et
  if (val.trim()) {
    try {
      const res  = await fetch(`${BACKEND_URL}/status/${encodeURIComponent(val.trim())}`);
      const data = await res.json();
      if (data.status === 'ready') {
        const btn = document.getElementById('train-btn');
        btn.textContent = `Model hazır (${data.size_kb} KB) — İndir`;
        btn.classList.add('ready');
        btn.disabled = false;
        btn.onclick = () => downloadModel(val.trim());
      }
    } catch (e) {}
  }
}

// Mikrofon butonu
async function toggleRec() {
  if (recCount >= TOTAL_RECORDINGS) return;
  if (recording) return;

  const btn = document.getElementById('mic-btn');
  const hint = document.getElementById('mic-hint');
  const word = document.getElementById('wakeword').value.trim() || 'Hermes';

  // Mikrofon izni iste
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
  } catch (err) {
    hint.textContent = 'Mikrofon izni reddedildi. Lütfen tarayıcı ayarlarından izin ver.';
    return;
  }

  recording = true;
  audioChunks = [];
  btn.classList.add('active');
  hint.innerHTML = '<span class="rec-dot"></span>Kaydediliyor...';

  // MediaRecorder başlat
  mediaRecorder = new MediaRecorder(stream);
  mediaRecorder.ondataavailable = (e) => {
    if (e.data.size > 0) audioChunks.push(e.data);
  };

  mediaRecorder.onstop = () => {
    // Mikrofonu kapat
    stream.getTracks().forEach(t => t.stop());

    // Blob oluştur ve dosya olarak kaydet
    const blob = new Blob(audioChunks, { type: 'audio/webm' });
    const fileName = `kayit_${recCount + 1}.webm`;
    const file = new File([blob], fileName, { type: 'audio/webm' });

    recording = false;
    btn.classList.remove('active');
    recCount++;

    document.getElementById('rec-count').textContent = recCount;
    document.getElementById('prog').style.width = (recCount / TOTAL_RECORDINGS * 100) + '%';

    // Dosya listesine ekle (backend'e gönderilecek)
    uploadedFiles.push(file);
    renderFileItem(file);

    if (recCount >= TOTAL_RECORDINGS) {
      hint.textContent = 'Tüm kayıtlar tamamlandı!';
      btn.disabled = true;
      btn.style.opacity = '0.4';
      btn.style.cursor = 'not-allowed';
    } else {
      hint.innerHTML = `Butona bas, "<span id="word-display">${word}</span>" de, bırak`;
    }

    checkReady();
  };

  mediaRecorder.start();

  // REC_DURATION_MS sonra otomatik durdur
  setTimeout(() => {
    if (mediaRecorder && mediaRecorder.state === 'recording') {
      mediaRecorder.stop();
    }
  }, REC_DURATION_MS);
}

// Eğit butonunu aktif/pasif yap
function checkReady() {
  const word = document.getElementById('wakeword').value.trim();
  const hasRecordings = recCount >= TOTAL_RECORDINGS || uploadedFiles.length > 0;
  const trainBtn = document.getElementById('train-btn');

  if (word.length > 0 && hasRecordings) {
    trainBtn.classList.add('ready');
    trainBtn.disabled = false;
  } else {
    trainBtn.classList.remove('ready');
    trainBtn.disabled = true;
  }
}

// Sürükle bırak
function onDragOver(e) {
  e.preventDefault();
  document.getElementById('drop-zone').classList.add('drag-over');
}

function onDragLeave(e) {
  document.getElementById('drop-zone').classList.remove('drag-over');
}

function onDrop(e) {
  e.preventDefault();
  document.getElementById('drop-zone').classList.remove('drag-over');
  const files = Array.from(e.dataTransfer.files).filter(f => isAudioFile(f));
  addFiles(files);
}

function onFileSelect(e) {
  const files = Array.from(e.target.files);
  addFiles(files);
  e.target.value = '';
}

function isAudioFile(file) {
  return ['audio/wav', 'audio/mpeg', 'audio/ogg', 'audio/x-wav'].includes(file.type)
    || file.name.match(/\.(wav|mp3|ogg)$/i);
}

function addFiles(files) {
  files.forEach(file => {
    if (!uploadedFiles.find(f => f.name === file.name)) {
      uploadedFiles.push(file);
      renderFileItem(file);
    }
  });
  checkReady();
}

function renderFileItem(file) {
  const list = document.getElementById('file-list');
  const li = document.createElement('li');
  li.className = 'file-item';
  li.id = 'file-' + encodeURIComponent(file.name);
  li.innerHTML = `
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none"
      stroke="currentColor" stroke-width="1.5" stroke-linecap="round">
      <path d="M9 18V5l12-2v13"/>
      <circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/>
    </svg>
    <span class="file-name">${file.name}</span>
    <button class="file-remove" onclick="removeFile('${encodeURIComponent(file.name)}')" title="Kaldır">
      <svg width="13" height="13" viewBox="0 0 24 24" fill="none"
        stroke="currentColor" stroke-width="2" stroke-linecap="round">
        <line x1="18" y1="6" x2="6" y2="18"/>
        <line x1="6" y1="6" x2="18" y2="18"/>
      </svg>
    </button>
  `;
  list.appendChild(li);
}

function removeFile(encodedName) {
  const name = decodeURIComponent(encodedName);
  uploadedFiles = uploadedFiles.filter(f => f.name !== name);
  const el = document.getElementById('file-' + encodedName);
  if (el) el.remove();
  checkReady();
}

// Modeli eğit — backend'e kayıtları gönder
async function trainModel() {
  const word = document.getElementById('wakeword').value.trim();
  const btn = document.getElementById('train-btn');

  if (!word) {
    alert('Lütfen önce bir uyandırma kelimesi gir.');
    return;
  }
  if (uploadedFiles.length === 0) {
    alert('Hiç ses kaydı yok.');
    return;
  }

  btn.textContent = 'Kayıtlar yükleniyor...';
  btn.disabled = true;
  btn.classList.remove('ready');

  try {
    // 1. Adım: Kayıtları yükle
    const formData = new FormData();
    formData.append('wake_word', word);
    uploadedFiles.forEach(file => formData.append('recordings', file));

    const uploadRes = await fetch(`${BACKEND_URL}/upload`, {
      method: 'POST',
      body: formData
    });
    const uploadData = await uploadRes.json();

    if (!uploadRes.ok) {
      throw new Error(uploadData.error || 'Yükleme başarısız.');
    }

    // 2. Adım: Eğitimi başlat
    btn.textContent = 'Model eğitiliyor...';
    const trainRes = await fetch(`${BACKEND_URL}/train`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ wake_word: word })
    });
    const trainData = await trainRes.json();

    if (!trainRes.ok) {
      throw new Error(trainData.error || 'Eğitim başlatılamadı.');
    }

    btn.textContent = 'Tamamlandı!';
    alert(`"${word}" için eğitim başlatıldı.\n${trainData.message}`);

    // 3. Adım: Model hazır olana kadar bekle
    btn.textContent = 'Eğitim devam ediyor...';
    await pollUntilReady(word);

  } catch (err) {
    btn.textContent = 'Hata oluştu — tekrar dene';
    btn.classList.add('ready');
    btn.disabled = false;
    alert('Hata: ' + err.message + '\n\nBackend çalışıyor mu? python backend/app.py');
  }
}

// Model hazır olana kadar her 5 saniyede bir kontrol et
async function pollUntilReady(word) {
  const btn = document.getElementById('train-btn');

  while (true) {
    await new Promise(r => setTimeout(r, 5000));
    try {
      const res  = await fetch(`${BACKEND_URL}/status/${encodeURIComponent(word)}`);
      const data = await res.json();

      if (data.status === 'ready') {
        btn.textContent = `Model hazır (${data.size_kb} KB) — İndir`;
        btn.classList.add('ready');
        btn.disabled = false;
        btn.onclick = () => downloadModel(word);
        return;
      }
    } catch (e) {
      // Backend meşgul olabilir, devam et
    }
  }
}

// Modeli indir
function downloadModel(word) {
  window.location.href = `${BACKEND_URL}/download/${encodeURIComponent(word)}`;
}

// Sayfa yüklenince mevcut model var mı kontrol et
window.addEventListener('load', async () => {
  const word = document.getElementById('wakeword').value.trim();
  if (!word) return;
  try {
    const res  = await fetch(`${BACKEND_URL}/status/${encodeURIComponent(word)}`);
    const data = await res.json();
    if (data.status === 'ready') {
      const btn = document.getElementById('train-btn');
      btn.textContent = `Model hazır (${data.size_kb} KB) — İndir`;
      btn.classList.add('ready');
      btn.disabled = false;
      btn.onclick = () => downloadModel(word);
    }
  } catch (e) {}
});
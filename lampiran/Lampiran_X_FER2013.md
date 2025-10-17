
# Lampiran X — Pengumpulan Data Sekunder (FER2013)

**Sumber & Lisensi.** FER2013 (Kaggle: msambare/fer2013), diunduh **16 Oktober 2025**. Ringkasan lisensi/ketentuan: **Dataset publik untuk penelitian, tidak untuk komersial tanpa izin**. Sitasi: **Goodfellow, I.J., et al. (2013). Challenges in representation learning: A report on three machine learning contests. arXiv preprint arXiv:1307.0414**.

**Integritas Unduhan.** Berkas: `fer2013.csv` (ukuran: **287 MB**), `SHA256: 3B8D9617D1017F34733C8F2474D7784C563CE86C40A86AC12C2D37CC968F871B` (lihat `artifacts/SHA256SUMS.txt`).

**Struktur & Split.** Dataset disiapkan **train/val/test = 80/10/10**, *stratified*, `random_state=42`. Pratinjau indeks per split: `artifacts/split_preview.json`.

**Distribusi Kelas.** Tabel distribusi kelas per split ada di `artifacts/class_distribution.csv`. Kelas **disgust (1.53%)** dan **fear (11.15%)** relatif minoritas → strategi penyeimbangan diterapkan. Kelas mayoritas: **happy (25.05%)** dan **surprise (17.27%)**.

**Preprocessing.** 48×48 grayscale; normalisasi **min–max (0–1)**; *face alignment tidak diterapkan pada tahap awal*.

**Augmentasi.** `RandomHorizontalFlip(p=0.5)`, `Brightness/Contrast(±10–15%)`, `RandomCrop/Padding(±2 px)`.

**Penyeimbangan.** *Class weighting*; bobot tersimpan di `artifacts/class_weights.json`. Bobot kelas: **disgust=9.36, fear=1.28, angry=1.04, sad=1.00, surprise=0.83, happy=0.57, neutral=0.83**. Alternatif: oversampling atau focal loss dapat diterapkan.

**Relevansi BADS.** Domain operasional kamera **IR in-cabin** → rencana *fine-tuning/domain adaptation* untuk mengurangi *domain gap*.

**Reproduksibilitas.** Lingkungan: Python **3.13.5**, paket `env/requirements.txt` (frozen: `env/requirements.lock.txt`). Jalankan:
```bash
python scripts/verify_hash.py data/raw/fer2013.csv
python scripts/prepare_fer2013.py
```

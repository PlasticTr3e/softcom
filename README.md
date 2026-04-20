# CineScope: Studi Komparasi Kinerja Soft Computing

Platform analisis komparatif yang mengimplementasikan metodologi Soft Computing untuk menyelesaikan permasalahan rekomendasi film. Proyek ini membandingkan kinerja intuisi manusia (Manual Fuzzy Inference System) dengan optimasi evolusioner dan neural otomatis (Algoritma Genetika dan Jaringan Saraf Tiruan).

## Arsitektur Sistem

Mesin rekomendasi mengevaluasi film berdasarkan tiga input (`avg_rating`, `popularity`, `genre_match`) untuk menghasilkan `recommendation_score` bersifat kontinu (0-100) dan label kategorikal (Recommended, Maybe, Not Recommended). 

Sistem ini beroperasi di atas tiga tahapan evaluasi utama:
- **Tahap 1 (Manual FIS)**: Sistem inferensi Fuzzy Mamdani yang bergantung pada Fungsi Keanggotaan (Membership Function/MF) dan aturan pakar (expert rules) buatan manusia. Berfungsi sebagai representasi pembanding (ground-truth proxy).
- **Tahap 2 (GA Tuning)**: Algoritma Genetika yang dirancang untuk menggeser batas-batas MF secara dinamis, mengoptimalkan penurunan nilai Mean Squared Error (MSE) terhadap prediksi FIS manual. Menggunakan komputasi paralel (`joblib`) untuk efisiensi perhitungan nilai *fitness*.
- **Tahap 3 (ANN Tuning)**: Multi-Layer Perceptron (MLP) yang dilatih untuk memetakan variabel input terhadap target prediksi. Jaringan neural ini kemudian memperbaiki nilai MF pada sistem FIS melalui mekanisme pencarian rentang parameter (gradient-free grid search).

## Struktur Repositori

```text
softcom/
├── app.py                  # Aplikasi utama Streamlit dan alur antarmuka (UI)
├── README.md               # Dokumentasi proyek
├── requirements.txt        # Daftar dependensi library
├── data/                   # Penyimpanan internal/cache untuk dataset MovieLens 100K
├── models/
│   ├── fuzzy_manual.py     # Definisi FIS Mamdani dan logika prediksi utama
│   ├── ga_tuning.py        # Implementasi Algoritma Genetika dan pengkodean kromosom
│   └── ann_tuning.py       # Pelatihan MLP, evaluasi data sintetis, dan penyesuaian MF
└── utils/
    ├── data_loader.py      # Pengunduhan dataset, ekstraksi, dan normalisasi
    └── visualize.py        # Pembuatan plotting visual (matplotlib/plotly)
```

## Persiapan & Instalasi

1. **Persiapan Lingkungan** (Direkomendasikan Python 3.9+):
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Linux/macOS
   source .venv/bin/activate
   ```

2. **Dependensi**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Eksekusi**:
   ```bash
   streamlit run app.py
   ```

## Panduan Penggunaan

Akses aplikasi melalui server lokal Streamlit (`http://localhost:8501`).

1. **Inisialisasi**: Pada blok "Setup & Context" di area paling atas, jalankan modulis pemuat data (data loader) untuk menarik dataset MovieLens 100K dan tentukan preferensi genre dasar Anda.
2. **Tahap 1 (Manual FIS)**: Tinjau pemetaan inferensi pakar, visualisasikan nilai default Membership Functions, dan lakukan uji coba input secara interaktif.
3. **Tahap 2 (GA Tuning)**: Konfigurasikan hiperparameter area lokal (Population, Generations, Crossover, Mutation) serta eksekusi model optimasinya. Sistem akan mencatat riwayat progresi MSE tiap *epoch* dan memvisualisasikan pergeseran geometris pada kurva MF.
4. **Tahap 3 (ANN Tuning)**: Tentukan dimensi *hidden layer* dan batasan iterasi epoch. Latih model MLP untuk kemudian meninjau kurva *loss* serta peningkatan nilai analitis yang dihasilkan.
5. **Evaluasi**: Buka bagian "Comparative Analysis" dan "Ablation Study" untuk membandingkan matriks performa antar model, melacak ambang batas konvergensi prematur algoritma genetika, serta membaca kesimpulan analisis sistem.
- Klik **"Run Ablation Study"**
- Lihat efek perubahan Population Size & Generasi pada konvergensi GA

---

## 📊 Output Variables

| Variable | Range | Keterangan |
|---|---|---|
| `avg_rating` | 1–10 | Rating rata-rata film (dari skala 1-5 × 2) |
| `popularity` | 0–1 | Normalized vote count |
| `genre_match` | 0–1 | Kecocokan genre dengan preferensi user |
| `recommendation_score` | 0–100 | Skor rekomendasi akhir |

| Score Range | Label |
|---|---|
| ≥ 60 | ✅ Recommended |
| 35–59 | 🟡 Maybe |
| < 35 | ❌ Not Recommended |

---

## 👥 Tim
Yazid Dahren Fauzan - 140810230001
Bagas Diatama Wardoyo - 140810230061

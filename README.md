# Proyek Akhir PBM — Machine Reading Comprehension

Repo kelompok untuk proyek akhir CSCE604031 Pengolahan Bahasa Manusia (Gasal 2026/2027).

## Struktur folder

```
Proyek-Akhir-NLP/
├── data/
│   ├── raw/            # train.jsonl, validation.jsonl, test.jsonl dari SCeLE (TIDAK di-commit)
│   └── processed/      # hasil praproses (TIDAK di-commit)
├── notebooks/
│   └── (notebook EDA & model ditambahkan lewat branch masing-masing)
├── src/
│   ├── data_utils.py   # baca .jsonl, tokenisasi, kata tanya
│   └── evaluate.py     # EM & F1 lokal
├── outputs/
│   ├── figures/        # grafik untuk laporan
│   └── predictions/    # CSV prediksi `id,answer`
├── models/             # checkpoint model (TIDAK di-commit)
├── reports/            # laporan progress & laporan akhir
├── requirements.txt
└── .gitignore
```

## Mulai cepat

```bash
git clone https://github.com/sbmntaryah/Proyek-Akhir-NLP.git
cd Proyek-Akhir-NLP
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
nbstripout --install             # output notebook dibersihkan otomatis saat commit
```

Lalu taruh `train.jsonl` dan `validation.jsonl` dari SCeLE di `data/raw/`.

## Evaluasi lokal

```bash
python -m src.evaluate data/raw/validation.jsonl outputs/predictions/<nama_file>.csv
```

Normalisasi evaluator leaderboard resmi belum diketahui, jadi skor lokal bisa sedikit berbeda.

## Aturan kerja

- Jangan commit langsung ke `main`: buat branch, lalu Pull Request.
- Dataset, checkpoint model, dan API key tidak boleh masuk repo.
- Penggunaan AI dideklarasikan di laporan.

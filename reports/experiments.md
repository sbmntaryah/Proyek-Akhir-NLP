# Catatan eksperimen

Skor EM/F1 diambil dari `python -m src.evaluate` (normalisasi gaya SQuAD, bisa sedikit
beda dari evaluator leaderboard). Semua angka berasal dari output yang dijalankan.

## Ringkasan skor (validation, n = 2003)

| Tanggal | Model | Konfigurasi | EM | F1 |
| --- | --- | --- | --- | --- |
| 2026-11-26 | baseline_empty | semua prediksi kosong | 36.0 | 36.0 |

---

## 2026-11-26 — Baseline nol (semua prediksi kosong)

- Kode: `src/baseline_empty.py`, output `outputs/predictions/baseline_empty_validation.csv`.
- Perintah: `python -m src.baseline_empty validation`, lalu
  `python -m src.evaluate data/raw/validation.jsonl outputs/predictions/baseline_empty_validation.csv`.
- Hasil: `{'EM': 36.0, 'F1': 36.0, 'n': 2003}`.
- Catatan: EM sama dengan proporsi unanswerable validation (36,0% di EDA), jadi evaluator
  dan format CSV konsisten. F1 = EM karena untuk kasus kosong skornya 0/1. Skor ini jadi
  batas bawah; model apa pun harus di atasnya.

## 2026-11-27 — M1 tahap 1: sentence retrieval TF-IDF

- Kode: `src/m1_retrieval.py`; evaluasi di `notebooks/02_m1_retrieval.ipynb`.
- Konfigurasi:
  - segmentasi kalimat: split spasi setelah `.`, `!`, `?`; offset dihitung di context asli;
  - normalisasi untuk skor: huruf kecil, hapus penanda sitasi `[n]`;
  - `TfidfVectorizer(lowercase=False, token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)`;
  - vocabulary dan IDF di-fit dari kalimat passage unik **train** (vocabulary 31.633 token);
  - skor = cosine similarity pertanyaan vs kalimat; seri -> kalimat lebih awal.
- Evaluasi: soal answerable di validation (n = 1282). Kalimat gold = kalimat yang memuat
  `answer_start` (salah satu gold answer cukup).

| Metrik | Nilai |
| --- | --- |
| Sentence recall@1 | 58,58% |
| Sentence recall@2 | 80,73% |
| `answer_start` tidak jatuh di kalimat mana pun | 0 |
| Jawaban melewati batas kalimat | 26 |
| Top-1 salah | 531 dari 1282 |

Per jumlah kalimat di passage:

| Jumlah kalimat | Soal | Recall@1 (%) | Recall@2 (%) |
| --- | --- | --- | --- |
| 1 | 159 | 100,00 | 100,00 |
| 2-3 | 558 | 62,72 | 91,40 |
| 4-5 | 295 | 48,81 | 72,88 |
| >=6 | 270 | 36,30 | 55,93 |

### Pengamatan

- Recall turun jelas saat passage makin panjang (recall@1: 62,72 -> 48,81 -> 36,30).
  Angka total terdongkrak passage 1 kalimat (100% otomatis) dan, untuk @2, passage 2 kalimat.
- Recall@2 jauh di atas @1 (80,73 vs 58,58), jadi kalimat gold sering ada di peringkat 2.
  Meneruskan 2 kalimat teratas ke tahap span ranker layak dicoba, dengan syarat ranker
  bisa membedakan kalimat yang benar.
- 26 jawaban melewati batas kalimat; untuk soal ini kandidat span dari satu kalimat tidak
  bisa menangkap jawaban utuh.

### Pola error dari 5 contoh (random_state=42, bukan hitungan seluruh data)

1. Soal "kapan kompor gas ditemukan": top-1 kalimat pendek tentang kompor (skor 0,311),
   kalimat gold memuat "masa kolonial". Kata tanya "kapan" tidak memandu ke kalimat yang
   memuat keterangan waktu.
2. Soal Adorno/Benjamin/Habermas: top-1 cocok pada frasa "tidak pernah mendefinisikan diri
   mereka sendiri", sedangkan kalimat gold memuat nama-nama dan jawabannya.
3. Soal "kapan gitar elektrik diciptakan": top-1 "Komponen utama pada gitar elektrik adalah
   pickup." (skor 0,505) menang atas kalimat yang memuat "1931".
4. Soal "panjang sungai kuning": top-1 memuat nama "Kali Kuning", kalimat gold dimulai
   "Sungai ini memiliki panjang sekitar 40km" (nama entitas diganti "ini").
5. Soal "Naskah Komentari Kitab Habakuk": top-1 memuat "Kitab Habakuk" (skor 0,139), kalimat
   gold dimulai "Gulungan ini ..." tanpa nama entitas.

Dugaan penyebab (belum diuji): (a) kalimat jawaban merujuk entitas lewat "ini" sehingga tidak
cocok secara kata (contoh 4 dan 5); (b) tipe jawaban dari kata tanya (kapan -> tahun,
berapa -> angka) belum dipakai (contoh 1 dan 3); (c) kalimat pendek mungkin diuntungkan
normalisasi cosine (contoh 1 dan 3).

### Ide eksperimen berikutnya (belum dijalankan)

- Ablation: buang kata tanya dari pertanyaan, tambah bigram, BM25 sebagai pembanding.
- Tambah fitur tipe jawaban (kata tanya vs ada tahun/angka/entitas di kalimat) pada tahap ranker.

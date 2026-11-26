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

## 2026-11-27 — M1 tahap 1: ablation retrieval (unigram/bigram, kata tanya)

- Kode: `src/m1_retrieval.py` (opsi `ngram_range`, `drop_question_words`, fungsi `gold_rank`);
  evaluasi di `notebooks/02b_m1_retrieval_ablation.ipynb`.
- Data: soal answerable validation (n = 1282); IDF di-fit dari passage train. Konfigurasi lain
  sama dengan entri sebelumnya.

| Varian | Vocab | Recall@1 (%) | Recall@2 (%) | Recall@3 (%) | Recall@1, passage >=4 kalimat (%) |
| --- | --- | --- | --- | --- | --- |
| base (unigram, kata tanya dipertahankan) | 31.633 | 58,58 | 80,73 | 91,19 | 42,83 |
| no_qword (unigram, kata tanya dibuang) | 31.633 | 58,58 | 80,73 | 91,19 | 42,83 |
| bigram (1-2 gram, kata tanya dipertahankan) | 191.842 | 57,57 | 80,81 | 91,50 | 43,36 |
| bigram_no_qword | 191.842 | 57,57 | 80,81 | 91,50 | 43,36 |

Perubahan top-1 dibanding base (jumlah soal):

| Varian | Membaik (salah -> benar) | Memburuk (benar -> salah) |
| --- | --- | --- |
| no_qword | 0 | 0 |
| bigram | 27 | 40 |
| bigram_no_qword | 27 | 40 |

### Pengamatan

- `base` mereproduksi angka entri sebelumnya (58,58 dan 80,73).
- Membuang kata tanya tidak mengubah satu soal pun (0 membaik, 0 memburuk). Penjelasan
  yang masuk akal: kata tanya hampir tidak muncul di kalimat passage, jadi tidak ikut
  menyumbang skor cosine; menghapusnya hanya mengubah skala vektor pertanyaan, yang
  sama untuk semua kalimat dan tidak mengubah urutan. Belum dicek dengan menghitung
  seberapa sering kata tanya muncul di kalimat passage.
- Bigram menurunkan recall@1 sebesar 1,01 poin (27 soal membaik, 40 memburuk), naik tipis
  di recall@2 (+0,08) dan recall@3 (+0,31), dan menaikkan vocabulary sekitar 6 kali lipat.
  Selisihnya kecil dan tidak diuji signifikansinya; tidak ada alasan memakai bigram.
- Konfigurasi retrieval yang dipakai lanjut: **base** (unigram, kata tanya tidak dibuang,
  karena tidak ada bedanya dan lebih sederhana).
- Recall@3 = 91,19%, jadi meneruskan 2-3 kalimat teratas ke tahap berikutnya masih
  menyisakan sekitar 9-19% soal yang kalimat gold-nya tidak ikut.

### Ide eksperimen berikutnya (belum dijalankan)

- Tahap span: kandidat span dari top-k kalimat, fitur tipe jawaban dari kata tanya
  (kapan -> tahun, berapa -> angka), skor retrieval kalimat sebagai fitur.
- Retrieval: BM25 atau pembuangan stopword sebagai pembanding, jika masih diperlukan.

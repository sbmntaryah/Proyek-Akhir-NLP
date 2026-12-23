# Catatan eksperimen

Skor EM/F1 diambil dari `python -m src.evaluate` (normalisasi gaya SQuAD, bisa sedikit
beda dari evaluator leaderboard). Semua angka berasal dari output yang dijalankan.

## Ringkasan skor (validation, n = 2003)

| Tanggal | Model | Konfigurasi | EM | F1 |
| --- | --- | --- | --- | --- |
| 2026-11-26 | baseline_empty | semua prediksi kosong | 36.0 | 36.0 |
| 2026-12-02 | M1 (TF-IDF + HGB + threshold) | top-3 kalimat, tau = 0,87 dituning di validation (CV 5-fold: EM 35.40, F1 36.61) | 36.2 | 37.85 |
| 2026-12-03 | M1 (sama, prediksi yang sama) | dinilai ulang dengan normalisasi kompetisi (tanda baca -> spasi); score = (EM+F1)/2 = 37.17 | 36.2 | 38.14 |
| 2026-12-03 | baseline_empty | dinilai ulang dengan normalisasi kompetisi; score 36.0 | 36.0 | 36.0 |
| 2026-12-03 | M1 (jawaban = potongan asli context) | tau = 0,87; valid sebagai submission; score 37.19 (CV 5-fold: EM 35.50, F1 37.08) | 36.25 | 38.13 |
| 2026-12-03 | M2 zero-shot (deepset/xlm-roberta-base-squad2) | tanpa training, threshold 0 | 54.42 | 63.39 |
| 2026-12-03 | M2 fine-tuned (deepset/xlm-roberta-base-squad2) | lr 3e-5, 3 epoch, threshold 0; score 76.43 | 73.29 | 79.58 |
| 2026-12-03 | M2 fine-tuned (sama) | threshold -1.2187 dituning di validation; score 77.04 (CV 5-fold: EM 73.24, F1 79.59) | 73.79 | 80.30 |
| 2026-12-03 | M2 fine-tuned (indobenchmark/indobert-base-p1) | lr 3e-5, 3 epoch, threshold 0 | 63.26 | 70.25 |
| 2026-12-03 | M2 fine-tuned IndoBERT (sama) | threshold 0.6885 dituning di validation (CV 5-fold: EM 63.40, F1 70.12) | 63.60 | 70.32 |
| 2026-12-03 | M2 zero-shot (deepset/xlm-roberta-large-squad2) | tanpa training, threshold 0 | 61.61 | 70.52 |
| 2026-12-03 | M2 fine-tuned (deepset/xlm-roberta-large-squad2) | lr 1,5e-5, 3 epoch, threshold 0; score 81.25 | 77.73 | 84.76 |
| 2026-12-03 | M2 fine-tuned XLM-R large (sama) | threshold 0.4453 dituning di validation; score 81.32 (CV 5-fold: EM 77.68, F1 84.76) | 77.83 | 84.80 |
| 2026-12-04 | M2 ensemble logit XLM-R base + large | w = 0,7 dipilih di validation, threshold 0; score 81.47 (CV 5-fold: EM 77.63, F1 84.56) | 78.08 | 84.85 |
| 2026-12-04 | M2 fine-tuned XLM-R large seed 13 (run 1, checkpoint hilang) | resep sama dengan large seed 42, threshold 0; epoch terbaik 2; score 80.75 | 77.23 | 84.27 |
| 2026-12-04 | M2 fine-tuned XLM-R large seed 13 (run 2, dipakai) | konfigurasi sama dengan run 1, threshold 0; epoch terbaik 3; score 81.14 (tuned -3.2522: CV 5-fold EM 77.33, F1 84.56) | 77.58 | 84.70 |
| 2026-12-04 | M2 ensemble logit XLM-R large seed 42 + seed 13 | bobot tetap 0,5 (tanpa tuning), threshold 0; score 81.34 | 77.78 | 84.90 |
| 2026-12-04 | M2 zero-shot (timpal0l/mdeberta-v3-base-squad2) | tanpa training, threshold 0 | 62.36 | 71.53 |
| 2026-12-04 | M2 fine-tuned (timpal0l/mdeberta-v3-base-squad2) | lr 3e-5, 3 epoch, threshold 0; epoch terbaik 2; score 79.58 | 76.04 | 83.12 |
| 2026-12-04 | M2 fine-tuned mDeBERTa (sama) | threshold 1.4251 dituning di validation; score 79.99 (CV 5-fold: EM 76.24, F1 83.14) | 76.54 | 83.45 |
| 2026-12-04 | M2 ensemble span XLM-R large s42 + s13 + mDeBERTa | bobot sama rata 1/3 (ditetapkan sebelum melihat hasil), threshold 0; score 81.85 | 78.43 | 85.27 |
| 2026-12-05 | M3 LLM few-shot (Qwen2.5-7B-Instruct 4-bit, 4-shot) | tanpa training, snap + trim_span, threshold 0; score 63.38 | 57.56 | 69.19 |
| 2026-12-05 | M3 LLM (sama) | threshold 12.173 dituning di validation; score 65.54 (CV 5-fold: EM 59.36, F1 70.03) | 60.26 | 70.83 |
| 2026-12-07 | M2 fine-tuned mDeBERTa seed 13 (Colab) | lr 3e-5, 3 epoch, threshold 0; epoch terbaik 3; score 79.38 | 75.79 | 82.97 |
| 2026-12-07 | M2 fine-tuned mDeBERTa seed 13 (sama) | threshold 2.0557 dituning di validation; score 79.74 (CV 5-fold: EM 75.64, F1 82.61) | 76.29 | 83.20 |
| 2026-12-07 | M2 ensemble span XLM-R large s42 + s13 + mDeBERTa s42 + s13 | bobot sama rata 1/4 (ditetapkan sebelum melihat hasil), threshold 0; score 81.67 | 78.38 | 84.96 |
| 2026-12-07 | M3 Qwen2.5-7B-Instruct zero-shot (dipilih di pilot train) | greedy, vLLM, alignment F1 >= 0,5; score 58.47 | 50.72 | 66.22 |
| 2026-12-07 | M3 Qwen2.5-7B-Instruct few-shot (3 answerable + 2 unanswerable) | sama; score 58.21 | 50.02 | 66.39 |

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

## 2026-11-27 — M1 tahap 2: kandidat span dan batas atas (oracle)

- Kode: `src/m1_spans.py` (kandidat), `src/m1_labels.py` (label), evaluasi di
  `notebooks/02c_m1_span_coverage.ipynb`.
- Konfigurasi kandidat: semua rentang 1-30 kata berurutan di dalam top-k kalimat dari retriever
  `base`; token dipisah spasi, tanda baca di tepi token dibuang dari offset, sitasi `[n]`
  dimasking dan dibuang dari teks kandidat; kandidat tidak melewati batas kalimat.
- Label: kandidat benar jika `normalize(teks)` sama dengan salah satu gold ternormalisasi
  (normalisasi yang sama dengan `src/evaluate.py`).
- Data: validation, 2003 soal (1282 answerable, 721 unanswerable).
- Oracle EM = (soal answerable ter-cover + 721 unanswerable) / 2003, yaitu batas atas EM bila
  ranker dan keputusan no-answer sempurna.

| Top-k kalimat | Soal ter-cover | Coverage (%) | Oracle EM (%) | Rata-rata kandidat/soal |
| --- | --- | --- | --- | --- |
| 1 | 744 | 58,03 | 73,14 | 372,3 |
| 2 | 999 | 77,93 | 85,87 | 632,3 |
| 3 | 1113 | 86,82 | 91,56 | 798,6 |

Uji awal pada seluruh validation (top-3): rata-rata 795,5 kandidat per soal, median 619,
maksimum 7611, total 1.593.479.

Soal answerable yang tidak ter-cover di top-3: 169 dari 1282.

| Penyebab | Jumlah |
| --- | --- |
| Kalimat gold di luar top-3 | 106 |
| Lainnya (kalimat gold di top-3, tapi tidak ada kandidat cocok) | 33 |
| Jawaban melewati batas kalimat | 21 |
| Gold > 30 kata | 9 |

### Pengamatan

- Coverage@1 (58,03%) sedikit di bawah sentence recall@1 (58,58%): beda ini berasal dari
  jawaban yang kalimat gold-nya benar tetapi kandidatnya tidak cocok EM.
- Top-3 menambah coverage 8,89 poin dibanding top-2 dan oracle EM 5,69 poin, dengan
  rata-rata kandidat naik dari 632,3 ke 798,6. Belum diketahui apakah kandidat tambahan itu
  membantu atau mengganggu ranker; perlu ablation k di tahap ranker.
- Kegagalan retrieval (106 soal) adalah penyebab terbesar dari 169 soal yang tidak ter-cover.
- Lima contoh kategori "lainnya" (dari 33; belum diperiksa sisanya):
  1. gold `1,104km`, di teks `1,104km2`: batas gold ada di tengah token.
  2. gold `3 Februari 1945`, di teks `13 Februari 1945`: batas gold di tengah token
     (kemungkinan anotasi).
  3. gold `Bandar Udara Internasional São Paulo`, di teks `São Paulo/Guarulhos`: gold berhenti
     sebelum `/` yang menempel pada kata.
  4. gold berakhir di `meluas`, di teks `meluas,dan` (koma tanpa spasi): batas di tengah token.
  5. gold dua kalimat yang memuat penanda `[6]` di tengahnya. Teks kandidat membuang `[n]`
     sedangkan gold menyimpannya, jadi tidak cocok. Kalimat gold yang tampil juga berisi
     sekitar 15 kalimat sekaligus, karena batas kalimat tidak terdeteksi bila penanda sitasi
     menempel setelah titik (`...anak.[4] Kucing ...`).
- Temuan dari contoh 5 (belum diukur skalanya): aturan segmentasi kalimat gagal memecah
  kalimat bila `[n]` mengikuti tanda titik. Sekitar 37% passage train memuat sitasi (EDA),
  jadi bisa memengaruhi retrieval dan jumlah kandidat. Dugaan: ini juga sumber maksimum 7611
  kandidat, belum dicek.

### Ide eksperimen berikutnya (belum dijalankan)

- Perbaiki segmentasi kalimat agar batas dikenali walau ada `[n]` setelah tanda titik, lalu
  ulangi evaluasi retrieval dan coverage dan bandingkan dengan angka di atas.
- Tahap ranker: fitur tipe jawaban dari kata tanya (kapan -> tahun, berapa -> angka), skor
  retrieval kalimat, posisi, panjang; negative sampling karena jumlah kandidat besar.
- Retrieval: BM25 atau pembuangan stopword sebagai pembanding, jika masih diperlukan.

## 2026-11-28 — Perbaikan segmentasi kalimat (penanda sitasi `[n]`)

- Perubahan: `_SENT_BOUNDARY` di `src/m1_retrieval.py` sekarang mengenali batas kalimat walau
  `[n]` menempel setelah `.`, `!`, atau `?` (sitasi ikut kalimat sebelumnya). Konfigurasi lain
  tidak berubah. Notebook 02, 02b, dan 02c dijalankan ulang.
- Dampak pada passage validation (968 unik): 189 passage berubah jumlah kalimatnya, rata-rata
  kalimat per passage 3,96 -> 4,31, tidak ada passage yang jumlah kalimatnya berkurang.

Perbandingan (soal answerable validation, n = 1282):

| Metrik | Segmentasi lama | Segmentasi baru |
| --- | --- | --- |
| Sentence recall@1 (%) | 58,58 | 55,23 |
| Sentence recall@2 (%) | 80,73 | 78,32 |
| Recall@3, base (%) | 91,19 | 89,39 |
| Soal pada passage 1 kalimat | 159 | 92 |
| Coverage top-1 / top-2 / top-3 (%) | 58,03 / 77,93 / 86,82 | 55,15 / 75,74 / 85,26 |
| Oracle EM top-1 / top-2 / top-3 (%) | 73,14 / 85,87 / 91,56 | 71,29 / 84,47 / 90,56 |
| Kandidat per soal top-1 / top-2 / top-3 | 372,3 / 632,3 / 798,6 | 251,4 / 481,8 / 641,5 |
| Tidak ter-cover di top-3 | 169 | 189 |

Recall per jumlah kalimat (baru; lama di kurung):

| Jumlah kalimat | Soal | Recall@1 (%) | Recall@2 (%) |
| --- | --- | --- | --- |
| 1 | 92 (159) | 100,00 (100,00) | 100,00 (100,00) |
| 2-3 | 520 (558) | 62,88 (62,72) | 92,50 (91,40) |
| 4-5 | 350 (295) | 48,29 (48,81) | 71,43 (72,88) |
| >=6 | 320 (270) | 37,50 (36,30) | 56,56 (55,93) |

Penyebab soal tidak ter-cover di top-3 (baru; lama di kurung): kalimat gold di luar top-3
128 (106), lainnya 32 (33), jawaban melewati batas kalimat 21 (21), gold > 30 kata 8 (9).

Ablation ulang (segmentasi baru): `base` recall@1/@2/@3 = 55,23 / 78,32 / 89,39; `no_qword`
identik dengan `base`; `bigram` 54,13 / 78,08 / 89,55 (30 soal membaik, 44 memburuk).

### Pengamatan

- Angka recall dan coverage pada top-k yang sama tidak sebanding antar segmentasi: kalimat
  sekarang lebih kecil dan lebih banyak, sehingga k kalimat mencakup lebih sedikit teks.
- Penurunan recall total sebagian besar berasal dari komposisi soal: soal pada passage 1
  kalimat (selalu benar) turun dari 159 ke 92, sedangkan recall per bucket tidak banyak
  berubah (selisih dalam kisaran 0,2-1,5 poin, arah tidak konsisten).
- Pada jumlah kandidat yang kira-kira sama, segmentasi baru lebih baik: top-3 baru
  (641,5 kandidat) mencakup 85,26% soal, sedangkan top-2 lama (632,3 kandidat) mencakup 77,93%.
- Oracle EM top-3 turun 1,00 poin (91,56 -> 90,56), dengan rata-rata kandidat turun dari 798,6
  ke 641,5.
- Keputusan: pakai segmentasi baru dan top-3 untuk tahap berikutnya.
- Kategori "lainnya" (32 soal): lima contoh yang tampil semuanya berupa batas gold di tengah
  token (`1,104km` vs `1,104km2`; `3 Februari` vs `13 Februari`; `São Paulo` vs
  `São Paulo/Guarulhos`; `meluas` vs `meluas,dan`; `Tahun baru` vs `baru(正月,...)`). Dua yang
  pertama tampak seperti batas anotasi dan tidak bisa dihasilkan tokenisasi apa pun yang
  berbasis kata; tiga lainnya bisa dihasilkan dengan memecah token di `/`, `,`, `(`. Sisa
  27 soal belum diperiksa. Batas atas perbaikan ini 32 dari 1282 soal (2,5%).
- Maksimum jumlah kandidat per soal tidak dihitung ulang, jadi dugaan sebelumnya
  (sumber 7611 kandidat) belum terjawab.

### Ide eksperimen berikutnya (belum dijalankan)

- Tahap ranker pada kandidat top-3: label dari `src/m1_labels.py`, fitur tipe jawaban dari kata
  tanya, skor retrieval kalimat, posisi, panjang; negative sampling.
- Tokenisasi kandidat: pecah token di `/`, `,`, `(` untuk menutup sebagian kasus "lainnya".

## 2026-11-29 — M1 tahap 3: ranker Logistic Regression (hasil pertama)

- Kode: `src/m1_features.py` (22 fitur), `src/m1_dataset.py` (dataset latih),
  `src/m1_ranker.py` (model); evaluasi di `notebooks/02d_m1_ranker.ipynb`.
- Dataset latih: train, top-3 kalimat, semua kandidat positif + 50 negatif acak per soal
  (seed 0): 406.003 baris, 4.485 positif (1,10%); 662 dari 4.491 soal answerable tanpa kandidat
  positif. Waktu pembuatan 322 detik.
- Model: `StandardScaler` untuk 19 fitur numerik, `OneHotEncoder` untuk 3 fitur kategorikal
  (`qword`, `cand_type`, `qword_type`), `LogisticRegression(C=1.0, max_iter=1000, random_state=0)`.
  Varian A: hanya soal answerable (228.492 baris, 1,6 detik); varian B: semua baris (406.003 baris,
  2,2 detik).
- Evaluasi: semua kandidat top-3 kalimat pada 1282 soal answerable validation; jawaban = kandidat
  dengan skor tertinggi. Belum ada keputusan no-answer, jadi angka ini **bukan** EM/F1 seluruh
  validation dan tidak sebanding dengan baseline 36,0.

| Model | EM (%) | F1 (%) | hit@3 (%) | hit@5 (%) |
| --- | --- | --- | --- | --- |
| A: answerable saja | 9,67 | 21,71 | 20,75 | 27,54 |
| B: semua baris | 10,06 | 22,02 | 21,37 | 27,69 |

EM per kata tanya (A / B, %; jumlah soal): apa 5,4 / 5,2 (463); kapan 19,9 / 19,1 (246);
siapa 3,5 / 2,5 (201); berapa 12,1 / 16,2 (198); di mana 9,9 / 10,8 (111); mana 14,3 / 14,3 (21);
lainnya 21,1 / 21,1 (19); bagaimana 0,0 / 0,0 (10); mengapa 0,0 / 12,5 (8); dari mana 20,0 / 20,0 (5).

Koefisien terbesar (model B): `kapan|tanggal/tahun` 1,896; `siapa|nama/entitas` 1,673;
`berapa|angka` 1,362; `apa|nama/entitas` 1,151; `kapan|angka+satuan` 1,117.
Koefisien terkecil: `cand_type_frasa lain` -2,776; `kapan|nama/entitas` -2,249;
`last_func` -2,078; `berapa|nama/entitas` -2,016; `cand_type_tanggal/tahun` -1,590;
`n_words` -1,229.

### Pengamatan

- Ranker belajar pola yang dirancang: pasangan kata tanya dan tipe yang cocok bernilai positif,
  yang tidak cocok negatif, kandidat berakhir kata fungsi dan kandidat panjang dihukum.
- EM sekitar 10% jauh di bawah coverage top-3 (85,26%); hit@5 hanya 27,69%.
- F1 lebih tinggi sekitar 12 poin dari EM (model B: 22,02 vs 10,06), menunjukkan bahwa sering
  ada irisan antara prediksi dan gold. Belum diperiksa apakah penyebabnya batas span.
- Selisih A dan B kecil (EM 0,39 poin, sekitar 5 soal); tidak ada dasar memilih salah satunya.
- Dugaan (belum diuji): negatif latih acak tidak memuat kandidat yang hampir benar (batas
  meleset beberapa kata), sehingga ranker tidak belajar membedakan batas span; fitur saat ini
  juga hampir sama untuk varian batas dari entitas yang sama.

### Ide eksperimen berikutnya (belum dijalankan)

- Diagnosis jenis kesalahan top-1 (di dalam gold, memuat gold, tumpang tindih, kalimat lain):
  `notebooks/02e_m1_ranker_errors.ipynb`.
- Jika batas span jadi masalah: negatif sulit saat melatih (kandidat beririsan dengan gold),
  fitur batas span tambahan, atau Gradient Boosting sebagai pembanding.

## 2026-12-01 — Diagnosis kesalahan top-1 ranker Logistic Regression (model B)

- Kode: `notebooks/02e_m1_ranker_errors.ipynb`; 1282 soal answerable validation, top-1 model B.
- Kategori ditentukan dari offset karakter prediksi vs gold (urutan: exact, di dalam gold, memuat
  gold, tumpang tindih, lalu kalimat gold atau kalimat lain).

| Kategori | Jumlah | % |
| --- | --- | --- |
| kalimat_lain | 455 | 35,49 |
| kalimat_gold (di kalimat gold, tidak beririsan) | 370 | 28,86 |
| di_dalam_gold (terlalu pendek) | 274 | 21,37 |
| exact | 129 | 10,06 |
| memuat_gold (terlalu panjang) | 36 | 2,81 |
| tumpang_tindih | 18 | 1,40 |

Panjang pada soal yang salah (kata): prediksi rata-rata 1,5 (median 1), gold rata-rata 5,4
(median 3).

Per kata tanya (% di tiap kata tanya):

| Kategori | apa | berapa | di mana | kapan | siapa |
| --- | --- | --- | --- | --- | --- |
| exact | 5,2 | 16,2 | 10,8 | 19,1 | 2,5 |
| di_dalam_gold | 20,5 | 29,8 | 22,5 | 17,5 | 20,4 |
| memuat_gold | 2,2 | 1,5 | 0,0 | 8,1 | 1,5 |
| tumpang_tindih | 0,2 | 1,0 | 0,0 | 5,3 | 1,0 |
| kalimat_gold | 36,7 | 24,2 | 30,6 | 21,5 | 24,4 |
| kalimat_lain | 35,2 | 27,3 | 36,0 | 28,5 | 50,2 |

Contoh (4 per kategori, random_state=42): di_dalam_gold: gold `Alessandro Giuseppe Antonio Anastasio
Gerolamo Umberto Volta`, prediksi `Alessandro`; gold `Ikeda, Prefektur Osaka, Jepang`, prediksi
`Jepang`. memuat_gold: gold `1984`, prediksi `1984 oleh Mike Lazaridis`; gold `1962`, prediksi
`1962 dengan judul Dr`. kalimat_lain: gold `18` untuk "berapa jumlah fakultas di UGM", prediksi
`Yogyakarta`.

### Pengamatan

- Kesalahan batas span (di_dalam + memuat + tumpang tindih) 328 soal (25,58%), terbesar karena
  prediksi terlalu pendek (274 soal). Kesalahan wilayah (kalimat_gold + kalimat_lain) 825 soal
  (64,35%).
- Top-1 ranker jatuh di kalimat gold pada 827 dari 1282 soal (64,5%), lebih tinggi dari sentence
  recall@1 retriever TF-IDF saja (55,23%).
- Dari 02c, sekitar 128 soal punya kalimat gold di luar top-3; definisinya tidak identik dengan
  kategori di sini, jadi sekitar 327 dari 455 `kalimat_lain` kemungkinan adalah kasus ranker
  salah memilih kalimat padahal kalimat gold ada di top-3 (perkiraan, belum dihitung langsung).
- Dugaan sebelumnya (masalah batas span sebagai penyebab utama) hanya sebagian terbukti: batas
  span menyumbang sekitar seperempat kesalahan.
- Dugaan (belum diuji): model linear tidak bisa menangkap interaksi tipe jawaban x panjang;
  koefisien `n_words` hanya satu nilai negatif sehingga kandidat pendek dipilih.

### Ide eksperimen berikutnya (belum dijalankan)

- Bandingkan LR dengan Gradient Boosting (`HistGradientBoostingClassifier`) di data dan fitur
  yang sama: `notebooks/02f_m1_ranker_hgb.ipynb` (evaluasi lewat `src/m1_eval.py`).
- Negatif sulit saat melatih (kandidat beririsan dengan gold) dan fitur tambahan.

## 2026-12-01 — Logistic Regression vs Gradient Boosting (ranker)

- Kode: `src/m1_ranker.py` (`kind="lr"` atau `"hgb"`), `src/m1_eval.py`; evaluasi di
  `notebooks/02f_m1_ranker_hgb.ipynb`.
- Data dan fitur sama dengan entri sebelumnya (dataset latih 406.003 baris, semua baris dipakai,
  22 fitur). HGB = `HistGradientBoostingClassifier` dengan hiperparameter default sklearn,
  `categorical_features` untuk 3 fitur kategorikal (ordinal-encode), `random_state=0`.
  Waktu latih: LR 2,1 detik, HGB 3,4 detik.
- Evaluasi: 1282 soal answerable validation, tanpa keputusan no-answer (tidak sebanding dengan
  skor seluruh validation).

| Model | EM (%) | F1 (%) | hit@3 (%) | hit@5 (%) |
| --- | --- | --- | --- | --- |
| LR | 10,06 | 22,02 | 21,37 | 27,69 |
| HGB | 18,95 | 34,78 | 33,07 | 41,34 |

Kategori kesalahan top-1 (%, HGB / LR): exact 18,95 / 10,06; di_dalam_gold 13,49 / 21,37;
memuat_gold 9,98 / 2,81; tumpang_tindih 2,18 / 1,40; kalimat_gold 23,63 / 28,86;
kalimat_lain 31,75 / 35,49.

Panjang prediksi pada soal yang salah: HGB rata-rata 4,1 kata (median 2), LR 1,5 (median 1);
gold rata-rata 5,4.

EM per kata tanya (HGB / LR, %; jumlah soal): apa 17,9 / 5,2 (463); kapan 32,9 / 19,1 (246);
siapa 9,5 / 2,5 (201); berapa 23,7 / 16,2 (198); di mana 9,0 / 10,8 (111); mana 4,8 / 14,3 (21);
lainnya 5,3 / 21,1 (19); bagaimana 0,0 / 0,0 (10); mengapa 12,5 / 12,5 (8); dari mana 0,0 / 20,0 (5).

### Pengamatan

- HGB menaikkan EM 8,89 poin dan F1 12,76 poin dibanding LR di data dan fitur yang sama;
  bias ke kandidat pendek berkurang (rata-rata panjang prediksi salah 1,5 -> 4,1 kata).
  Ini mendukung dugaan bahwa interaksi fitur penting; hiperparameter belum dituning dan
  dijalankan sekali.
- Total kesalahan batas span hampir tidak berubah (LR 25,58%, HGB 25,65%): bergeser dari terlalu
  pendek ke terlalu panjang (memuat_gold 2,81 -> 9,98).
- Kesalahan wilayah (kalimat_gold + kalimat_lain) turun dari 64,35% ke 55,38%.
- Kata tanya dengan sedikit soal (mana, lainnya, dari mana, n <= 21) tidak cukup untuk
  disimpulkan; di mana (n = 111) hampir sama (9,0 vs 10,8).
- Model yang dipakai untuk tahap berikutnya (keputusan no-answer): HGB.

### Ide eksperimen berikutnya (belum dijalankan)

- Keputusan no-answer dengan threshold pada skor top-1, dituning di validation, untuk skor EM/F1
  pertama M1 di seluruh validation: `notebooks/02g_m1_no_answer.ipynb`.
- Negatif sulit saat melatih untuk mengurangi kesalahan batas span; tuning hiperparameter HGB.

## 2026-12-02 — M1 tahap 4: keputusan no-answer dan skor validation pertama

- Notebook: `notebooks/02g_m1_no_answer.ipynb`; prediksi: `outputs/predictions/m1_validation.csv`;
  grafik: `outputs/figures/06_m1_threshold.png`.
- Model: ranker HGB (seluruh baris latih, hiperparameter default, `random_state=0`), top-3 kalimat,
  retriever TF-IDF yang sama. Aturan: jawab dengan kandidat top-1 jika skor >= tau, selain itu kosong.
  tau dipilih dari grid 0..1 (langkah 0,005) plus 1,01 yang memaksimalkan EM (seri: F1).
- Data: seluruh validation, 2003 soal (1282 answerable, 721 unanswerable).

| Konfigurasi | tau | EM | F1 |
|---|---|---|---|
| Baseline kosong | - | 36,00 | 36,00 |
| Selalu menjawab top-1 | 0,00 | 12,13 | 22,26 |
| tau terbaik di validation | 0,87 | 36,20 | 37,85 |
| Cross-validation 5-fold per passage | 1,0 / 0,87 / 0,95 / 0,865 / 0,87 | 35,40 | 36,61 |

Dengan tau = 0,87: soal dijawab 15,83%; answerable yang dijawab 18,02%; unanswerable yang
dikosongkan dengan benar 88,07%; EM pada soal answerable saja 7,02%.
Pengecekan dengan `python -m src.evaluate`: EM 36,2, F1 37,85, n 2003 (sama dengan notebook).

### Pengamatan

- tau dituning di validation yang sama, jadi 36,20 / 37,85 bersifat optimis. Estimasi
  cross-validation (35,40 EM, 36,61 F1) EM-nya di bawah baseline kosong (36,00); F1-nya sedikit di atasnya.
- Selisih terhadap baseline sangat kecil (EM +0,20 di validation, -0,60 di CV). Dengan 2003 soal,
  selisih sebesar itu belum bisa dibedakan dari noise; tidak ada uji signifikansi yang dijalankan.
- tau berpindah-pindah antar fold (0,865 sampai 1,0), yang menunjukkan kurva skor datar di sekitar optimum.
- Pada tau optimum, hampir semua soal dikosongkan; keuntungan dari menjawab (answerable yang benar)
  hampir seimbang dengan kerugian dari menjawab soal unanswerable.
- Hipotesis (belum diuji): skor top-1 HGB belum memisahkan answerable dari unanswerable dengan baik,
  dan EM top-1 yang rendah (18,95% pada answerable) membatasi keuntungan dari menjawab.

### Ide eksperimen berikutnya (belum dijalankan)

- Mengukur kemampuan skor top-1 membedakan answerable vs unanswerable (AUC) dan menambah fitur
  tingkat soal (skor kalimat teratas, jumlah kata soal yang muncul di passage) untuk keputusan no-answer.
- Negatif sulit saat melatih ranker; tuning hiperparameter HGB.

## 2026-12-02 — Diagnosis keputusan no-answer: AUC answerable vs unanswerable

- Notebook: `notebooks/02h_m1_no_answer_auc.ipynb`. Model: ranker HGB yang sama dengan 02g.
- Data: seluruh validation (2003 soal; positif = answerable, 1282; negatif = unanswerable, 721).
- Metrik: ROC-AUC (0,5 = acak). Tidak ada threshold yang dituning.

| Skor per soal | AUC | rata-rata answerable | rata-rata unanswerable |
|---|---|---|---|
| top1 (probabilitas kandidat top-1 HGB) | 0,573 | 0,518 | 0,448 |
| sent_tfidf (skor TF-IDF kalimat teratas) | 0,574 | 0,310 | 0,266 |
| overlap_top (porsi kata isi soal di kalimat teratas) | 0,518 | 0,369 | 0,353 |
| overlap_max (porsi terbaik di antara kalimat passage) | 0,525 | 0,409 | 0,389 |

Di antara soal answerable (EM top-1 18,95%): AUC `top1` untuk jawaban benar vs salah = 0,690.

### Pengamatan

- Semua skor memisahkan answerable dari unanswerable hanya sedikit di atas acak (0,52-0,57). Ini
  konsisten dengan hasil 02g: threshold pada skor ini hampir tidak mengalahkan baseline kosong.
- Overlap kata isi hampir tidak informatif (0,52-0,53); rata-rata overlap soal unanswerable (0,35-0,39)
  mendekati answerable (0,37-0,41).
- `top1` lebih baik membedakan jawaban benar dari salah (0,690) daripada answerable dari
  unanswerable (0,573). Skor mencerminkan keyakinan memilih span, bukan keberadaan jawaban.
- Hipotesis (belum diuji): soal unanswerable di dataset ini ditulis mirip soal answerable sehingga
  kemiripan leksikal dengan passage tidak membedakan keduanya; pemisah yang berguna kemungkinan
  butuh kecocokan makna/tipe entitas, bukan hanya overlap kata.
- Menambah fitur overlap di tingkat soal kemungkinan kecil manfaatnya; hanya fitur yang
  membawa sinyal baru yang layak dicoba.

### Ide eksperimen berikutnya (belum dijalankan)

- Fitur baru untuk no-answer: kecocokan tipe jawaban (mis. soal "kapan" vs ada tahun/tanggal di kalimat
  teratas), kata soal yang tidak muncul sama sekali di passage (kata benda/nama), bukan hanya overlap total.
- Peningkatan ranker (negatif sulit, tuning HGB) menaikkan EM answerable sehingga menjawab lebih menguntungkan.
- Pembanding M2 (IndoBERT) untuk melihat batas pendekatan fitur leksikal.

## 2026-12-03 — M2 persiapan: pemilihan checkpoint dan cek preprocessing

- Checkpoint (dicek di Hugging Face): `deepset/xlm-roberta-base-squad2` (CC-BY-4.0, sudah dilatih
  SQuAD 2.0 bahasa Inggris; eksperimen utama: zero-shot lalu fine-tune) dan
  `indobenchmark/indobert-base-p1` (MIT, pra-latih Indo4B, kepala QA dari nol; pembanding).
  Checkpoint QA komunitas berbahasa Indonesia tidak dipakai (kualitas/lisensi belum dicek dan
  risiko pernah melihat data yang sama).
- Kode: `src/m2_qa.py` (max_length 384, doc_stride 128, label [CLS] untuk unanswerable/jawaban
  terpotong, n-best 20, panjang jawaban maks. 50 token, keputusan null dengan threshold).
- Tokenizer IndoBERT: fast tokenizer dengan normalizer `lowercase: true`; vocab 30.522 token tanpa
  huruf kapital (model uncased, konsisten). Jawaban tetap diambil dari offset di context asli.
- Perintah: `python -m src.m2_qa check --model <checkpoint> --split validation`.

| Tokenizer | Window | Window berlabel span | Window soal answerable berlabel [CLS] | Label != gold (persis) | Label != gold (normalisasi evaluator) | Jawaban bukan substring (logit acak) |
|---|---|---|---|---|---|---|
| XLM-R (deepset) | 2036 | 1286 | 18 | 67 | 11 | 0 |
| IndoBERT p1 | 2026 | 1284 | 11 | 12 | 12 | 0 |

### Pengamatan

- Postprocessing selalu menghasilkan substring persis dari context (0 pelanggaran di 2003 soal).
- Selisih label vs gold muncul saat batas jawaban gold jatuh di tengah token (mis. gold "1852",
  token XLM-R "1852."; gold "3 Februari 1945" di dalam "13 Februari 1945"). Sebagian besar selisih
  XLM-R berupa tanda baca yang hilang saat normalisasi evaluator (67 -> 11).
- Window soal answerable berlabel [CLS] = window yang tidak memuat jawaban utuh (passage panjang).
- Lingkungan lokal (Mac Intel x86_64) hanya bisa menjalankan tokenizer: torch terakhir untuk
  platform ini 2.2.2, sedangkan transformers 5.25.1 butuh torch >= 2.6. Training dan inference di Colab.

## 2026-12-03 — Normalisasi evaluasi disamakan dengan deskripsi kompetisi

- Perubahan `src/evaluate.py`: casefold; setiap tanda baca diganti spasi (sebelumnya dihapus);
  spasi dirapikan; keluaran ditambah `score = (EM + F1) / 2`. Himpunan tanda baca =
  `string.punctuation` + karakter Unicode kategori P* (asumsi; `score.py` resmi belum dirilis).
- Penilaian ulang file prediksi yang sama (`python -m src.evaluate data/raw/validation.jsonl <csv>`):

| Prediksi | EM | F1 | score | F1 dengan normalisasi lama |
|---|---|---|---|---|
| baseline kosong | 36,0 | 36,0 | 36,0 | 36,0 |
| M1 (`m1_validation.csv`) | 36,2 | 38,14 | 37,17 | 37,85 |

- EM M1 tidak berubah; F1 naik 0,29 karena token yang dipisah tanda baca (mis. "Trans-Jawa")
  kini dihitung sebagai dua token. Angka M1 sebelumnya di catatan ini memakai normalisasi lama.

## 2026-12-03 — M2: XLM-R (deepset SQuAD 2.0) zero-shot dan fine-tuning

- Notebook: `notebooks/03_m2_train_colab.ipynb` (Colab, GPU T4). Kode: `src/m2_qa.py`.
- Lingkungan: Python 3.13, torch 2.14.1+cu130, transformers 5.25.1, protobuf 7.36.2.
- Checkpoint: `deepset/xlm-roberta-base-squad2` (CC-BY-4.0).
- Hyperparameter: lr 3e-5, 3 epoch, batch 16 x grad_acc 2 (efektif 32), warmup 0,1 (rasio),
  weight decay 0,01, scheduler linear, fp16, seed 42; max_length 384, doc_stride 128,
  n-best 20, panjang jawaban maks. 50 token.
- Data: train 8.042 soal -> 8.223 window; validation 2.003 soal -> 2.036 window.
- Waktu: training 558 detik (`train_runtime`); 9,3 menit termasuk evaluasi validation tiap epoch.
  Training loss rata-rata 0,723. Evaluasi zero-shot 2.003 soal: 41 detik.
- Checkpoint terbaik (epoch dengan EM validation tertinggi, threshold 0) disimpan di Google Drive
  `models/m2_xlmr_squad2_lr3e-5_ep3/best`, tidak di repo. Prediksi validation:
  `outputs/m2_xlmr_squad2_lr3e-5_ep3/m2_validation_thr0.csv` dan `..._tuned.csv` di Drive.
- Skor dari `src/evaluate.py` (normalisasi kompetisi). `score.py` resmi belum dirilis, jadi belum dijalankan.

Validation per epoch (threshold 0, dihitung di callback):

| Epoch | EM | F1 | Disimpan |
|---|---|---|---|
| 1 | 68,30 | 76,04 | ya |
| 2 | 71,64 | 78,78 | ya |
| 3 | 73,19 | 79,52 | ya |

Hasil akhir (validation, n = 2003; answerable 1282, unanswerable 721):

| Konfigurasi | Threshold | Dijawab (%) | EM | F1 | EM answerable | F1 answerable | EM unanswerable |
|---|---|---|---|---|---|---|---|
| Zero-shot | 0 | 62,56 | 54,42 | 63,39 | 43,06 | 57,07 | 74,62 |
| Zero-shot | 2,58 (dituning) | 52,12 | 56,17 | 64,16 | 39,39 | 51,89 | 85,99 |
| Fine-tuned | 0 | 60,21 | 73,29 | 79,58 | 63,03 | 72,85 | 91,54 |
| Fine-tuned | -1,2187 (dituning) | 62,26 | 73,79 | 80,30 | 64,59 | 74,75 | 90,15 |
| Fine-tuned, CV 5-fold per passage | per fold | 61,11 | 73,24 | 79,59 | 63,65 | 73,57 | 90,29 |

Threshold per fold CV: -1,5202; -1,5202; -1,0875; 0,9473; -1,2187.
Pengecekan CSV lewat `python -m src.evaluate`: threshold 0 -> EM 73,29, F1 79,58, score 76,43;
dituning -> EM 73,79, F1 80,30, score 77,04.

### Pengamatan

- Fine-tuning menaikkan EM dari 54,42 (zero-shot) ke 73,29 (threshold 0), dan jauh di atas M1
  (EM 36,2 / F1 38,14) serta baseline kosong (36,0).
- Zero-shot sudah di atas M1, tetapi soal unanswerable baru 74,62% benar; setelah fine-tuning 91,54%.
  Kemampuan no-answer dari SQuAD 2.0 bahasa Inggris tertransfer sebagian, dan data latih Indonesia
  memperbaikinya.
- Tuning threshold di validation menambah EM 0,50; estimasi CV (73,24) hampir sama dengan threshold 0
  (73,29), jadi keuntungan tuning belum terbukti; threshold antar fold juga tidak stabil (-1,52 sampai 0,95).
- EM masih naik di epoch 3 (68,30 -> 71,64 -> 73,19). Hipotesis (belum diuji): epoch tambahan
  masih bisa menambah skor.
- Skor epoch 3 di callback (EM 73,19, F1 79,52) sedikit berbeda dari evaluasi ulang checkpoint yang
  dimuat dari Drive (EM 73,29, F1 79,58), sekitar 2 soal. Penyebabnya belum dicek (dugaan:
  non-determinisme komputasi GPU). Angka yang dilaporkan = evaluasi ulang checkpoint.
- Epoch terbaik dan threshold sama-sama dipilih di validation, jadi skor validation sedikit optimis.

### Ide eksperimen berikutnya (belum dijalankan)

- Pembanding `indobenchmark/indobert-base-p1` dengan konfigurasi yang sama (`ZERO_SHOT = False`).
- XLM-R dengan epoch lebih banyak (mis. 4-5) karena EM belum jenuh di epoch 3.
- Jalankan `score.py` resmi pada kedua CSV setelah dirilis.

## 2026-12-03 — M2 pembanding: IndoBERT base p1 fine-tuning

- Notebook dan konfigurasi sama dengan run XLM-R (lr 3e-5, 3 epoch, batch efektif 32, warmup 0,1,
  weight decay 0,01, fp16, seed 42, max_length 384, doc_stride 128); `ZERO_SHOT = False` karena
  kepala QA belum dilatih. Lingkungan: torch 2.14.1+cu130, transformers 5.25.1, GPU T4.
- Checkpoint: `indobenchmark/indobert-base-p1` (MIT). Load report: `qa_outputs` MISSING (dilatih dari
  nol), `pooler` UNEXPECTED (tidak dipakai QA).
- Masalah yang ditemukan: `config.json` checkpoint menyimpan `num_labels = 5`, sehingga `qa_outputs`
  punya 5 keluaran dan forward gagal (`too many values to unpack`). Perbaikan: `num_labels=2` saat
  memuat model (notebook dan `src/m2_qa.py`).
- Data: train 8.042 soal -> 8.177 window; validation 2.003 soal -> 2.026 window.
- Waktu: training 520 detik (`train_runtime`); 8,7 menit termasuk evaluasi per epoch.
  Training loss rata-rata 1,279 (XLM-R: 0,723).
- Checkpoint terbaik di Google Drive `models/m2_indobert_lr3e-5_ep3/best`.

Validation per epoch (threshold 0): epoch 1 EM 56,57 / F1 61,95; epoch 2 EM 62,06 / F1 68,35;
epoch 3 EM 63,26 / F1 70,25 (ketiganya disimpan berurutan, epoch 3 terbaik).

| Konfigurasi | Threshold | Dijawab (%) | EM | F1 | EM answerable | F1 answerable | EM unanswerable |
|---|---|---|---|---|---|---|---|
| Fine-tuned | 0 | 58,36 | 63,26 | 70,25 | 49,77 | 60,69 | 87,24 |
| Fine-tuned | 0,6885 (dituning) | 56,91 | 63,60 | 70,32 | 49,53 | 60,03 | 88,63 |
| Fine-tuned, CV 5-fold per passage | per fold | 56,81 | 63,40 | 70,12 | 49,30 | 59,80 | 88,49 |

Threshold per fold CV: 0,8364; 0,6885; 0,6041; 0,8364; 0,6885.

### Perbandingan dengan XLM-R (threshold 0)

| Checkpoint | EM | F1 | EM answerable | F1 answerable | EM unanswerable | Training (detik) |
|---|---|---|---|---|---|---|
| deepset/xlm-roberta-base-squad2 | 73,29 | 79,58 | 63,03 | 72,85 | 91,54 | 558 |
| indobenchmark/indobert-base-p1 | 63,26 | 70,25 | 49,77 | 60,69 | 87,24 | 520 |

### Pengamatan

- XLM-R deepset unggul 10,03 EM dan 9,33 F1. Selisih terbesar di soal answerable (EM 63,03 vs 49,77);
  di soal unanswerable selisihnya lebih kecil (91,54 vs 87,24).
- Perbandingan ini tidak memisahkan faktor "vocab Indonesia" dari "pengalaman QA": XLM-R deepset sudah
  dilatih SQuAD 2.0, IndoBERT mulai dari kepala QA acak dengan 8.042 soal. Hipotesis (belum diuji):
  keunggulan XLM-R lebih banyak berasal dari pelatihan SQuAD sebelumnya daripada arsitektur/vocab.
  Pembanding yang adil untuk faktor ini: `xlm-roberta-base` tanpa SQuAD.
- IndoBERT juga belum jenuh di epoch 3 (56,57 -> 62,06 -> 63,26), tetapi kenaikannya mengecil.
- Tuning threshold menambah 0,34 EM di validation; estimasi CV (63,40) hampir sama dengan threshold 0.
- Skor epoch 3 di callback sama dengan evaluasi ulang checkpoint (EM 63,26), berbeda dengan run XLM-R
  yang selisih sekitar 2 soal.
- CSV prediksi IndoBERT belum dicek dengan `python -m src.evaluate` di catatan ini (keluaran sel tidak dicatat).

### Ide eksperimen berikutnya (belum dijalankan)

- Model utama tetap `deepset/xlm-roberta-base-squad2`; coba epoch lebih banyak (4-5) atau lr 2e-5.
- `xlm-roberta-base` tanpa SQuAD sebagai kontrol (memisahkan efek pelatihan SQuAD).
- Fungsi prediksi test set (CSV `id,answer` dalam ZIP `submission.csv`) dengan threshold 0.

## 2026-12-03 — Alat submission Codabench dan cek format

- Kode: `src/make_submission.py` (validasi header `id,answer`, kelengkapan id, id ganda/asing,
  substring context; menulis ZIP berisi `submission.csv` di root). Notebook prediksi test:
  `notebooks/04_m2_predict_colab.ipynb` (belum dijalankan).
- M2 XLM-R threshold 0 (`outputs/predictions/m2_validation_thr0.csv`, diunduh dari Drive):
  `python -m src.evaluate` -> EM 73,29, F1 79,58, score 76,43 (sama dengan Colab);
  `make_submission` -> OK, 2003 baris, jawaban kosong 797 (39,79%), terisi 1206 (60,21%);
  `unzip -l` -> hanya `submission.csv`.
- M1 (`outputs/predictions/m1_validation.csv`): `make_submission` -> GAGAL, 6 jawaban bukan substring
  persis context. Penyebab: `clean_text` di `src/m1_spans.py` membuang penanda sitasi `[n]` dari teks
  kandidat (mis. context `Kimigayo[1](Jepang`, prediksi `Kimigayo (Jepang`). Skor M1 yang tercatat
  sebelumnya berasal dari file yang tidak valid sebagai submission; belum diperbaiki.

## 2026-12-03 — Codabench Validation Phase: submission pertama (M2 XLM-R, threshold 0)

- File: `submissions/m2_xlmr_thr0_val.zip` (dari `outputs/predictions/m2_validation_thr0.csv`).
- Hasil Codabench: Exact Match 0,7329; Token F1 0,7958; Score 0,7643 (submission ID 1080748).
- Sama dengan `src/evaluate.py` (EM 73,29, F1 79,58, score 76,43): normalisasi lokal cocok dengan
  evaluator resmi untuk file ini.
- Posisi saat dicek (2026-12-03 14:12 WIB): peringkat 9 dari 9 baris leaderboard validation;
  skor tertinggi 0,9367.

## 2026-12-03 — M1: jawaban sebagai substring persis context (perbaikan)

- Perubahan: `src/m1_eval.py` mengeluarkan jawaban sebagai `context[start:end]` (fungsi `span_text`),
  juga untuk EM/F1, hit@k, dan kategori kesalahan. Label latih dan fitur tetap memakai teks bersih,
  jadi model tidak berubah. `notebooks/02g_m1_no_answer.ipynb` dijalankan ulang.
- Hasil (normalisasi kompetisi):

| | tau | EM | F1 | score | CV EM | CV F1 |
|---|---|---|---|---|---|---|
| Sebelum (teks bersih, 6 jawaban bukan substring) | 0,87 | 36,20 | 38,14 | 37,17 | - | - |
| Sesudah (potongan asli context) | 0,87 | 36,25 | 38,13 | 37,19 | 35,50 | 37,08 |

- Sesudah: selalu menjawab -> EM 12,18 / F1 22,88; soal dijawab 15,83%; answerable dijawab 18,02%;
  unanswerable dikosongkan benar 88,07%; EM answerable saja 7,10%. tau per fold CV: 0,95; 0,87; 0,95;
  0,865; 0,87.
- `make_submission`: OK, 2003 baris, kosong 1686 (84,17%), terisi 317 (15,83%).
- Catatan: angka CV 02g sebelumnya (35,40 / 36,61) dihitung dengan normalisasi lama, jadi tidak
  sebanding langsung dengan CV sesudah. Kenaikan EM 0,05 = 1 soal; penyebabnya belum dicek
  (dugaan: ada jawaban gold yang memuat penanda sitasi). Angka 02e/02f/02h tercatat dengan teks
  jawaban lama dan normalisasi lama.

## 2026-12-03 — M2: XLM-R large (deepset SQuAD 2.0) zero-shot dan fine-tuning

- Notebook: `notebooks/03_m2_train_colab.ipynb`, `PRESET = "xlmr_large_squad2"` (Colab, GPU T4).
  Lingkungan sama dengan run base (torch 2.14.1+cu130, transformers 5.25.1).
- Checkpoint: `deepset/xlm-roberta-large-squad2` (CC-BY-4.0, sekitar 2,24 GB). Load report: hanya
  `pooler` UNEXPECTED (tidak dipakai QA); kepala QA ikut dimuat.
- Hyperparameter: lr 1,5e-5, 3 epoch, batch 4 x grad_acc 8 (efektif 32, sama dengan run base),
  gradient checkpointing aktif, batch evaluasi 32; lainnya sama dengan run base (warmup 0,1,
  weight decay 0,01, scheduler linear, fp16, seed 42, max_length 384, doc_stride 128).
- Data: train 8.042 soal -> 8.223 window; validation 2.003 soal -> 2.036 window (tokenizer sama
  dengan XLM-R base).
- Waktu: training 2.378,7 detik (`train_runtime`, 771 step); 39,7 menit termasuk evaluasi tiap epoch
  (52-59 detik per evaluasi). Training loss rata-rata 0,544. Evaluasi zero-shot: 133 detik.
  Tidak ada OOM di T4 dengan batch 4.
- Peringatan transformers: `gradient_checkpointing` deprecated (diganti `activation_checkpointing`
  di v6); di 5.25.1 masih berfungsi.
- Checkpoint terbaik di Google Drive `models/m2_xlmr_large_squad2_lr1.5e-5_ep3/best`.
- Skor dari `src/evaluate.py`; `score.py` resmi belum dirilis.

Validation per epoch (threshold 0, callback): epoch 1 EM 76,04 / F1 83,00; epoch 2 EM 76,98 /
F1 84,29; epoch 3 EM 77,68 / F1 84,71 (ketiganya disimpan berurutan, epoch 3 terbaik).

| Konfigurasi | Threshold | Dijawab (%) | EM | F1 | EM answerable | F1 answerable | EM unanswerable |
|---|---|---|---|---|---|---|---|
| Zero-shot | 0 | 56,76 | 61,61 | 70,52 | 48,67 | 62,60 | 84,60 |
| Zero-shot | -2,9 (dituning) | 61,41 | 61,61 | 71,16 | 51,01 | 65,93 | 80,44 |
| Fine-tuned | 0 | 61,21 | 77,73 | 84,76 | 68,17 | 79,16 | 94,73 |
| Fine-tuned | 0,4453 (dituning) | 60,81 | 77,83 | 84,80 | 68,02 | 78,91 | 95,28 |
| Fine-tuned, CV 5-fold per passage | per fold | 61,36 | 77,68 | 84,76 | 68,17 | 79,23 | 94,59 |

Threshold per fold CV: 0,4453; -0,3606; -0,3606; -0,7194; 0,4453.
Pengecekan CSV lewat `evaluate`: threshold 0 -> EM 77,73, F1 84,76, score 81,25;
dituning -> EM 77,83, F1 84,80, score 81,32.

### Perbandingan (fine-tuned, threshold 0)

| Checkpoint | EM | F1 | Score | EM answerable | F1 answerable | EM unanswerable | Training (detik) |
|---|---|---|---|---|---|---|---|
| deepset/xlm-roberta-large-squad2 | 77,73 | 84,76 | 81,25 | 68,17 | 79,16 | 94,73 | 2.379 |
| deepset/xlm-roberta-base-squad2 | 73,29 | 79,58 | 76,43 | 63,03 | 72,85 | 91,54 | 558 |
| indobenchmark/indobert-base-p1 | 63,26 | 70,25 | 66,76 | 49,77 | 60,69 | 87,24 | 520 |

### Pengamatan

- Large unggul dari base: +4,44 EM, +5,18 F1, +4,82 score. Kenaikan ada di dua jenis soal:
  answerable (EM +5,14, F1 +6,31) dan unanswerable (+3,19). Biaya: training sekitar 4,3 kali lebih lama.
- Zero-shot large (EM 61,61) sudah 7,19 EM di atas zero-shot base (54,42), tetapi masih jauh di bawah
  base yang sudah di-fine-tune (73,29): data latih Indonesia tetap lebih penting daripada ukuran model.
- Large sudah kuat sejak epoch 1 (EM 76,04, di atas base epoch 3), dan kenaikannya mengecil
  (+0,94 lalu +0,70). Hipotesis (belum diuji): epoch tambahan memberi kenaikan kecil saja.
- Tuning threshold kembali tidak terbukti membantu: +0,10 EM di validation, estimasi CV (77,68) di
  bawah threshold 0 (77,73), dan threshold per fold berganti tanda (-0,72 sampai 0,45).
  Threshold 0 tetap pilihan untuk submission.
- Skor epoch 3 di callback (EM 77,68) berbeda sekitar 1 soal dari evaluasi ulang checkpoint (77,73).
  Angka yang dilaporkan = evaluasi ulang checkpoint.
- Epoch terbaik dipilih di validation, jadi skor validation sedikit optimis.

### Ide eksperimen berikutnya (belum dijalankan)

- Submission Codabench validation untuk large threshold 0 (`notebooks/04_m2_predict_colab.ipynb`,
  `RUN_NAME = "m2_xlmr_large_squad2_lr1.5e-5_ep3"`) untuk konfirmasi skor resmi.
- Prediksi test dengan model ini setelah `test.jsonl` dirilis.

## 2026-12-03 — Codabench Validation Phase: submission kedua (M2 XLM-R large, threshold 0)

- Prediksi: `notebooks/04_m2_predict_colab.ipynb`, `RUN_NAME = "m2_xlmr_large_squad2_lr1.5e-5_ep3"`.
  Skor ulang di notebook sama dengan notebook 03 (thr0: EM 77,73, F1 84,76, score 81,25; tuned:
  EM 77,83, F1 84,80, score 81,32).
- `make_submission`: kedua ZIP OK, 2003 baris, isi hanya `submission.csv`. thr0: kosong 777 (38,79%),
  terisi 1226 (61,21%); tuned: kosong 785 (39,19%), terisi 1218 (60,81%).
- File yang di-submit: `m2_xlmr_large_squad2_lr1.5e-5_ep3_thr0_validation.zip`.
- Hasil Codabench: Exact Match 0,7773; Token F1 0,8476; Score 0,8125 (submission ID 1081132,
  2026-12-03 19:02). Sama dengan `src/evaluate.py`.
- Posisi saat dicek: peringkat 6 dari 6 baris yang tampil di leaderboard validation (submission
  pertama 0,7643 tidak lagi tampil). Skor tertinggi 0,9367; peringkat 5 = 0,8141 (selisih 0,0016).
- Model ini menjadi kandidat utama untuk prediksi test (threshold 0).

## 2026-12-03 — M2: analisis kesalahan XLM-R large vs base (validation, threshold 0)

- Kode: `src/m2_errors.py` (kategori kesalahan, skor per kata tanya dan panjang jawaban, kesepakatan
  dua model). CSV: `outputs/predictions/m2_large_validation_thr0.csv` (large, EM 77,73) dan
  `outputs/predictions/m2_validation_thr0.csv` (base, EM 73,29). Jalankan pertama tertukar file
  (CSV large ternyata salinan CSV base, terdeteksi dari kesepakatan 0 soal berbeda); angka base di
  bawah berasal dari jalankan itu.

| Kategori | Large (soal) | Large (%) | Base (soal) |
|---|---|---|---|
| benar | 1557 | 77,73 | 1468 |
| unanswerable dijawab | 38 | 1,90 | 61 |
| answerable dikosongkan | 94 | 4,69 | 137 |
| jawaban terlalu panjang (memuat seluruh gold) | 91 | 4,54 | 89 |
| jawaban terlalu pendek (bagian dari gold) | 102 | 5,09 | 98 |
| beririsan lain | 45 | 2,25 | 40 |
| salah total (F1 = 0) | 76 | 3,79 | 110 |

Large per kata tanya (EM / F1): apa 72,90 / 83,84 (679 soal); kapan 85,53 / 88,94 (387);
siapa 80,55 / 85,49 (329); berapa 83,60 / 87,98 (317); di mana 62,99 / 72,03 (154); mana 76,79 / 84,77 (56).

Large, answerable per panjang jawaban gold (token): 1 -> EM 76,85 / F1 80,61; 2-3 -> 73,59 / 80,82;
4-6 -> 63,91 / 78,47; 7-10 -> 53,12 / 76,85; >10 -> 49,46 / 73,84. Porsi dikosongkan 5,21-8,88%.

Kesepakatan EM large vs base: keduanya benar 1385; hanya large benar 172; hanya base benar 83;
keduanya salah 363. Batas atas oracle (selalu pilih yang benar, bukan skor nyata): EM 81,88.

### Pengamatan

- Kesalahan batas jawaban (terlalu panjang + terlalu pendek + beririsan) = 238 soal (11,88%), lebih
  banyak dari kesalahan keputusan no-answer (38 + 94 = 132 soal, 6,59%) dan salah total (76).
- Large memperbaiki keputusan no-answer (61 -> 38, 137 -> 94) dan salah total (110 -> 76), tetapi
  hampir tidak mengubah kesalahan batas (227 -> 238 soal).
- Sebagian kesalahan batas tampak berasal dari anotasi yang tidak konsisten (contoh: gold
  "melindungi perdagangan ..." vs prediksi "untuk melindungi perdagangan ...", gold "1,104km" vs
  "1,104km2", gold "gal 14 dan 26 Januari"); bagian ini sulit diperbaiki model. Belum dihitung berapa.
- EM turun tajam untuk jawaban panjang (1 token 76,85 -> >10 token 49,46) sementara F1 tetap 73-81:
  jawaban panjang biasanya hampir benar, tetapi batasnya meleset.
- "di mana" adalah kata tanya terlemah (EM 62,99).
- 83 soal hanya benar di base: kesalahan kedua model tidak identik, jadi ensemble layak dicoba.
  Hipotesis (belum diuji): ensemble logit base + large menaikkan EM sedikit di atas 77,73.

## 2026-12-04 — M2: ensemble logit XLM-R base + large (validation, threshold 0)

- Notebook: `notebooks/05_m2_ensemble_colab.ipynb` (tanpa training; GPU Colab sedang habis kuota,
  notebook dibuat bisa jalan di CPU). Logit start/end per token: `w * large + (1 - w) * base`, lalu
  postprocessing biasa. Tokenizer kedua run identik (2.036 window validation, `input_ids` sama).
- Logit base dibaca dari cache Drive (`ensemble/logits/`, dari jalankan sebelumnya); inferensi large
  141 detik.
- Baris w = 0 dan w = 1 sama dengan skor run base dan large: implementasi ensemble konsisten.

| w (large) | Dijawab (%) | EM | F1 | Score | EM answerable | F1 answerable | EM unanswerable |
|---|---|---|---|---|---|---|---|
| 0 (base) | 60,21 | 73,29 | 79,58 | 76,43 | 63,03 | 72,85 | 91,54 |
| 0,5 | 60,46 | 78,08 | 84,54 | 81,31 | 68,02 | 78,11 | 95,98 |
| 0,6 | 60,26 | 78,03 | 84,70 | 81,36 | 67,86 | 78,27 | 96,12 |
| 0,7 | 60,66 | 78,08 | 84,85 | 81,47 | 68,25 | 78,82 | 95,56 |
| 0,8 | 60,96 | 77,88 | 85,05 | 81,47 | 68,02 | 79,22 | 95,42 |
| 0,9 | 60,81 | 77,98 | 84,99 | 81,49 | 68,17 | 79,13 | 95,42 |
| 1 (large) | 61,21 | 77,73 | 84,76 | 81,25 | 68,17 | 79,16 | 94,73 |

- CV 5-fold per passage (bobot dipilih di fold latih dari 0,5-0,9): EM 77,63, F1 84,56, score 81,10;
  bobot terpilih per fold 0,7; 0,9; 0,5; 0,6; 0,7.
- Bobot final otomatis (EM lalu F1 tertinggi) w = 0,7: `evaluate` -> EM 78,08, F1 84,85, score 81,47.
  `make_submission` OK, kosong 788 (39,34%), terisi 1215 (60,66%). ZIP di Drive
  `submissions/m2_ens_xlmr_base_large_w0.7_thr0_validation.zip` (belum di-submit).

### Pengamatan

- Semua bobot 0,5-0,9 sedikit di atas large saja di validation (score +0,06 sampai +0,24; EM paling
  banyak +0,35 = 7 soal). Kenaikan terutama di soal unanswerable (94,73 -> 95,42-96,12); EM
  answerable hampir tidak berubah (67,86-68,25 vs 68,17).
- Estimasi CV (score 81,10) di bawah large saja (81,25), dan bobot terpilih berganti-ganti antar fold:
  keuntungan ensemble belum terbukti, besarnya setara variasi beberapa soal.
- Rata-rata sederhana w = 0,5 (tanpa tuning bobot) memberi score 81,31, hampir sama dengan large saja.
- Keputusan sementara: model utama untuk test tetap XLM-R large saja (threshold 0). Ensemble w = 0,7
  disimpan sebagai alternatif; biaya inferensinya dua model.

## 2026-12-04 — M2: XLM-R large seed 13, run 1 (model kedua untuk ensemble; checkpoint hilang)

- Notebook: `notebooks/03_m2_train_colab.ipynb`, `PRESET = "xlmr_large_squad2_seed13"` (Colab, GPU T4).
  Semua hyperparameter sama dengan run large seed 42 (lr 1,5e-5, 3 epoch, batch 4 x grad_acc 8,
  gradient checkpointing, warmup 0,1, weight decay 0,01, fp16); hanya seed 13 (urutan data dan
  dropout berbeda). Zero-shot dilewati (sudah diukur di run seed 42). Data latih: `train.jsonl` saja.
- Waktu: training 2.426,0 detik (`train_runtime`, 771 step); 40,4 menit termasuk evaluasi per epoch.
  Training loss rata-rata 0,551.
- Checkpoint terbaik seharusnya di Google Drive `models/m2_xlmr_large_squad2_lr1.5e-5_ep3_seed13/best`,
  tetapi `model.safetensors` tidak pernah tersimpan (Drive penuh); hanya tokenizer dan CSV yang ada.
  Notebook ensemble gagal memuat model (`OSError: no file named model.safetensors`). Run diulang
  (run 2, entri berikutnya) dengan penyimpanan Hugging Face.

Validation per epoch (threshold 0, callback): epoch 1 EM 75,04 / F1 82,43; epoch 2 EM 77,18 /
F1 84,23 (disimpan); epoch 3 EM 76,98 / F1 84,20 (tidak disimpan).

| Konfigurasi | Threshold | Dijawab (%) | EM | F1 | EM answerable | F1 answerable | EM unanswerable |
|---|---|---|---|---|---|---|---|
| Fine-tuned | 0 | 60,36 | 77,23 | 84,27 | 67,32 | 78,31 | 94,87 |
| Fine-tuned | -2,1993 (dituning) | 63,75 | 77,58 | 85,03 | 69,42 | 81,06 | 92,09 |
| Fine-tuned, CV 5-fold per passage | per fold | 63,70 | 77,43 | 84,88 | 69,27 | 80,90 | 91,96 |

Threshold per fold CV: -2,0076; -2,271; -2,1993; -2,1993; -2,0076.
Pengecekan CSV lewat `evaluate`: threshold 0 -> EM 77,23, F1 84,27, score 80,75;
dituning -> EM 77,58, F1 85,03, score 81,31.

### Pengamatan

- Dengan resep yang sama, seed 13 memberi score 80,75 vs seed 42 81,25 (threshold 0): variasi karena
  seed sekitar 0,5 poin score. Selisih antar konfigurasi yang lebih kecil dari ini belum bisa
  dianggap nyata.
- Epoch terbaik seed 13 adalah epoch 2 (seed 42: epoch 3); epoch 3 sedikit turun (77,18 -> 76,98).
- Berbeda dengan run lain, threshold hasil tuning stabil antar fold (-2,27 sampai -2,01) dan CV
  (EM 77,43) di atas threshold 0 (77,23). Untuk model ini threshold negatif (lebih sering menjawab)
  tampak konsisten membantu, terutama di soal answerable (EM 67,32 -> 69,27 di CV).
- Skor epoch 2 di callback (EM 77,18) berbeda sekitar 1 soal dari evaluasi ulang checkpoint (77,23).

## 2026-12-04 — M2: XLM-R large seed 13, run 2 (checkpoint di Hugging Face)

- Notebook dan konfigurasi sama persis dengan run 1 (`PRESET = "xlmr_large_squad2_seed13"`, seed 13,
  `train.jsonl` saja), dijalankan di akun Colab lain (GPU T4).
- Perubahan penyimpanan: `STORAGE = "hf"`. Checkpoint terbaik ditulis ke disk Colab lalu diunggah ke
  repo privat Hugging Face `bddaax/m2_xlmr_large_squad2_lr1.5e-5_ep3_seed13` (bobot, tokenizer, dan
  `outputs/` berisi CSV prediksi validation dan `run_config.json`); `outputs/` juga disalin ke Drive.
  Unggahan dicek: `model.safetensors` ada di repo.
- Waktu: training 2.406,2 detik (`train_runtime`, 771 step); 40,1 menit termasuk evaluasi per epoch.
  Training loss rata-rata 0,537.

Validation per epoch (threshold 0, callback): epoch 1 EM 75,44 / F1 82,32; epoch 2 EM 77,23 /
F1 84,39; epoch 3 EM 77,58 / F1 84,72 (ketiganya disimpan berurutan, epoch 3 terbaik).

| Konfigurasi | Threshold | Dijawab (%) | EM | F1 | EM answerable | F1 answerable | EM unanswerable |
|---|---|---|---|---|---|---|---|
| Fine-tuned | 0 | 61,06 | 77,58 | 84,70 | 67,86 | 78,97 | 94,87 |
| Fine-tuned | -3,2522 (dituning) | 64,00 | 77,78 | 85,16 | 69,66 | 81,19 | 92,23 |
| Fine-tuned, CV 5-fold per passage | per fold | 63,31 | 77,33 | 84,56 | 68,95 | 80,25 | 92,23 |

Threshold per fold CV: -3,2522; -3,6493; -3,2522; 0,9966; -3,2522.
Pengecekan CSV lewat `evaluate`: threshold 0 -> EM 77,58, F1 84,70, score 81,14;
dituning -> EM 77,78, F1 85,16, score 81,47.

### Pengamatan

- Seed sama, hasil berbeda dari run 1: training loss per langkah sudah berbeda sejak langkah 50
  (1,2084 vs 1,2123), epoch terbaik 3 (run 1: epoch 2), score threshold 0 81,14 (run 1: 80,75).
  Training di GPU dengan fp16 tidak deterministik penuh walaupun seed sama. Akibatnya, seed tetap
  tidak menjamin hasil identik; selisih sekitar 0,4 poin score juga bisa muncul hanya dari ini.
- Tiga run large dengan resep sama kini memberi score threshold 0: 81,25 (seed 42), 80,75 dan
  81,14 (seed 13). Rentang sekitar 0,5 poin: perbedaan konfigurasi di bawah ini belum bisa dianggap nyata.
- Pengamatan run 1 bahwa threshold negatif konsisten membantu tidak terulang: di run 2 satu fold
  memilih 0,9966 dan CV (EM 77,33) di bawah threshold 0 (77,58). Threshold 0 tetap dipakai.
- Model run 2 yang dipakai untuk ensemble dan prediksi selanjutnya.

### Eksperimen berikutnya

- Ensemble logit large seed 42 + large seed 13 (run 2) dengan bobot tetap 0,5 (tanpa tuning bobot):
  `notebooks/05_m2_ensemble_colab.ipynb`, `ENSEMBLE = "large_seeds"`.

## 2026-12-04 — M2: ensemble logit XLM-R large seed 42 + seed 13 (validation, threshold 0)

- Notebook: `notebooks/05_m2_ensemble_colab.ipynb`, `ENSEMBLE = "large_seeds"`. A = large seed 13
  run 2 (dimuat dari Hugging Face `bddaax/m2_xlmr_large_squad2_lr1.5e-5_ep3_seed13`), B = large
  seed 42 (Drive). Tokenizer identik (2.036 window). Logit A: 159 detik; logit B dari cache Drive.
- Bobot ditetapkan sebelum melihat hasil: w = 0,5 (dua model setara), jadi skor w = 0,5 tidak bias
  pemilihan bobot. Bobot lain dihitung sebagai informasi.
- Baris w = 0 dan w = 1 sama dengan skor run seed 13 (81,14) dan seed 42 (81,25): konsisten.

| w (seed 42) | Dijawab (%) | EM | F1 | Score | EM answerable | F1 answerable | EM unanswerable |
|---|---|---|---|---|---|---|---|
| 0 (seed 13) | 61,06 | 77,58 | 84,70 | 81,14 | 67,86 | 78,97 | 94,87 |
| 0,3 | 61,31 | 77,83 | 84,77 | 81,30 | 68,41 | 79,25 | 94,59 |
| 0,4 | 61,26 | 77,73 | 84,74 | 81,24 | 68,25 | 79,20 | 94,59 |
| **0,5 (dipakai)** | 61,41 | 77,78 | 84,90 | 81,34 | 68,25 | 79,37 | 94,73 |
| 0,6 | 61,36 | 77,73 | 84,92 | 81,33 | 68,17 | 79,40 | 94,73 |
| 0,7 | 61,46 | 77,78 | 84,92 | 81,35 | 68,33 | 79,48 | 94,59 |
| 1 (seed 42) | 61,21 | 77,73 | 84,76 | 81,25 | 68,17 | 79,16 | 94,73 |

- CV 5-fold per passage (bobot 0,3-0,7 dipilih di fold latih): EM 77,38, F1 84,65, score 81,02;
  bobot terpilih per fold 0,5; 0,7; 0,5; 0,3; 0,7.
- `evaluate` w = 0,5: EM 77,78, F1 84,90, score 81,34. `make_submission` OK, kosong 773 (38,59%),
  terisi 1230 (61,41%). ZIP `m2_ens_xlmr_large_s42_s13_w0.5_thr0_validation.zip` (Drive `submissions/`).

### Pengamatan

- Semua bobot 0,3-0,7 memberi score 81,24-81,35, rapat sekali; w = 0,5 hanya +0,09 di atas model
  tunggal terbaik (seed 42) dan +0,20 di atas seed 13. Ini di bawah variasi antar run (sekitar 0,5).
- Pemilihan bobot di validation tidak membantu (CV 81,02 < w = 0,5 tetap 81,34): bobot 0,5 tanpa
  tuning adalah pilihan yang wajar.
- Ensemble dua seed tidak menaikkan skor secara berarti, tetapi menghilangkan ketergantungan pada
  satu run yang kebetulan bagus/buruk. Hipotesis (belum diuji): untuk test, ensemble ini lebih stabil
  daripada satu model large.
- Kesalahan kedua model large tampaknya banyak yang sama (kenaikan kecil); sisa kesalahan terbesar
  tetap batas jawaban (lihat analisis kesalahan 2026-12-03).

## 2026-12-04 — Codabench Validation Phase: submission ketiga (ensemble XLM-R base + large, w = 0,7)

- File: `m2_ens_xlmr_base_large_w0.7_thr0_validation.zip` (notebook 05, `ENSEMBLE = "base_large"`).
- Hasil Codabench: Exact Match 0,7808; Token F1 0,8485; Score 0,8147 (submission ID 1082152,
  2026-12-04 12:03). Sama dengan `src/evaluate.py` (EM 78,08, F1 84,85, score 81,47).
- Posisi saat dicek: peringkat 8 dari 10 baris leaderboard validation (leaderboard menampilkan
  beberapa submission per tim; submission 2026-12-03 0,8125 masih tampil di peringkat 10).
  Skor tertinggi 0,9367; peringkat 5 = 0,8181.
- Catatan: bobot 0,7 dipilih di validation, jadi skor ini sedikit optimis (CV 5-fold: score 81,10).

## 2026-12-04 — M2 persiapan: mDeBERTa-v3 base SQuAD 2.0

- Checkpoint: `timpal0l/mdeberta-v3-base-squad2` (MIT, checkpoint komunitas multilingual).
  Tujuan: arsitektur lain dari XLM-R untuk ensemble.
- Cek tokenizer lokal (`python -m src.m2_qa check --model timpal0l/mdeberta-v3-base-squad2`):
  OK; postprocessing dengan logit acak selalu menghasilkan substring persis context.
  Offset token memuat spasi di depan kata (contoh label: `' 24 Agustus 1991'` untuk gold
  `'24 Agustus 1991'`); postprocessing membuang spasi tepi sehingga jawaban akhir tetap sama.
- Preset `mdeberta_base_squad2` di `notebooks/03_m2_train_colab.ipynb`: lr 3e-5, 3 epoch,
  batch 8 x grad_acc 4 (efektif 32), fp16, seed 42, `train.jsonl` saja. Hasil: entri berikutnya.

## 2026-12-04 — M2: fine-tuning mDeBERTa-v3 base SQuAD 2.0 (Kaggle)

- Notebook: `notebooks/03_m2_train_colab.ipynb`, `PRESET = "mdeberta_base_squad2"`, dijalankan di
  Kaggle (GPU T4, satu GPU dipakai, `CUDA_VISIBLE_DEVICES=0`; total runtime notebook 21 menit 43 detik).
  Checkpoint terbaik dan CSV disimpan di repo privat Hugging Face `bddaax/m2_mdeberta_squad2_lr3e-5_ep3`.
- Data: train 8.042 soal -> 8.372 window; validation 2.003 soal -> 2.079 window (lebih sedikit
  window daripada XLM-R, 2.036 vs 2.079 karena tokenizer berbeda).
- fp16 aman: loss turun normal (1,01 di step 50 -> 0,33 di step 750), tidak ada NaN.
  Training 18,0 menit (786 step), evaluasi per epoch 27-28 detik.

| Epoch | EM | F1 | Disimpan |
|---|---|---|---|
| 1 | 74,59 | 81,65 | ya |
| 2 | 75,99 | 83,04 | ya (terbaik) |
| 3 | 75,69 | 83,21 | tidak |

| Konfigurasi | Dijawab (%) | EM | F1 | EM answerable | F1 answerable | EM unanswerable |
|---|---|---|---|---|---|---|
| zero-shot, threshold 0 | 63,50 | 62,36 | 71,53 | 51,95 | 66,28 | 80,86 |
| zero-shot, threshold 0,89 | 61,66 | 62,86 | 71,87 | 51,25 | 65,34 | 83,50 |
| fine-tuned, threshold 0 | 63,01 | 76,04 | 83,12 | 67,08 | 78,15 | 91,96 |
| fine-tuned, threshold 1,4251 | 61,41 | 76,54 | 83,45 | 66,46 | 77,26 | 94,45 |
| fine-tuned, CV 5-fold per passage | 60,96 | 76,24 | 83,14 | 65,99 | 76,77 | 94,45 |

- Threshold per fold CV: 1,4251; 1,5211; 1,4251; 3,2497; 1,4251.
- `evaluate`: threshold 0 EM 76,04, F1 83,12, score 79,58; tuned EM 76,54, F1 83,45, score 79,99.

### Pengamatan

- mDeBERTa base (79,58) jauh di atas XLM-R base (76,43) dengan resep yang sama, tetapi masih di
  bawah XLM-R large (81,25). Zero-shot juga lebih baik dari XLM-R base (score 66,95 vs 58,91).
- Pada threshold 0 model ini lebih sering menjawab (63,01% vs 61,21% pada XLM-R large) sehingga
  EM unanswerable lebih rendah (91,96 vs 94,73); threshold positif (dituning, juga stabil di CV)
  memperbaikinya. Ini berbeda dari XLM-R yang threshold-nya dekat 0 atau negatif.
- Epoch 3 F1 naik tetapi EM turun; checkpoint dipilih berdasarkan EM (epoch 2).
- Arsitektur dan tokenizer berbeda dari XLM-R, jadi kesalahannya diharapkan kurang berkorelasi
  (hipotesis, diuji lewat ensemble). Logit tidak bisa dirata-rata per token karena window dan posisi
  token berbeda; perlu ensemble di level span karakter.

## 2026-12-04 — M2: ensemble level span XLM-R large (seed 42, seed 13) + mDeBERTa (Kaggle)

- Kode: `M.span_candidates` dan `M.ensemble_spans` di `src/m2_qa.py`; notebook
  `notebooks/07_m2_span_ensemble.ipynb` (Kaggle, GPU T4). Tokenizer mDeBERTa berbeda dari XLM-R,
  jadi logit per token tidak bisa dirata-rata. Per model: kandidat span karakter (n-best 20, maks
  50 token) + skor null -> softmax -> probabilitas dirata-rata dengan bobot -> jawab jika
  log p(span terbaik) - log p(null) > 0.
- Cek lokal sebelum dijalankan (logit acak, 400 soal x 2 tokenizer): untuk satu model, 799 dari 800
  jawaban sama dengan `postprocess`; satu beda = span terbaik hanya berisi spasi (di `postprocess`
  menjadi kosong, di ensemble diganti span valid berikutnya). Offset span campuran selalu benar.
- Checkpoint large seed 42 diunggah dari Drive ke repo privat Hugging Face
  `bddaax/m2_xlmr_large_squad2_lr1.5e-5_ep3` (Colab CPU) supaya bisa dibaca dari Kaggle.
- Inferensi validation: xl42 144 detik, xl13 148 detik (2.036 window), mdb 68 detik (2.079 window).
- Konfigurasi final ditetapkan sebelum melihat hasil: tiga model berbobot sama (1/3), threshold 0.

| Konfigurasi | Dijawab (%) | EM | F1 | Score | EM answerable | F1 answerable | EM unanswerable |
|---|---|---|---|---|---|---|---|
| xl42 | 61,21 | 77,73 | 84,76 | 81,25 | 68,17 | 79,16 | 94,73 |
| xl13 | 61,06 | 77,58 | 84,70 | 81,14 | 67,86 | 78,97 | 94,87 |
| mdb | 63,01 | 76,04 | 83,12 | 79,58 | 67,08 | 78,15 | 91,96 |
| xl42 + xl13 | 61,06 | 77,78 | 84,74 | 81,26 | 68,25 | 79,13 | 94,73 |
| xl42 + mdb | 60,46 | 78,03 | 84,62 | 81,32 | 68,25 | 78,54 | 95,42 |
| xl13 + mdb | 60,66 | 78,38 | 84,74 | 81,56 | 68,64 | 78,57 | 95,70 |
| 3 model, mdb 0,2 | 61,26 | 78,08 | 84,98 | 81,53 | 68,72 | 79,50 | 94,73 |
| 3 model, mdb 0,25 | 61,16 | 78,08 | 84,98 | 81,53 | 68,64 | 79,41 | 94,87 |
| **3 model, sama rata (dipakai)** | 60,86 | 78,43 | 85,27 | 81,85 | 68,80 | 79,48 | 95,56 |
| 3 model, mdb 0,4 | 60,76 | 78,33 | 85,01 | 81,67 | 68,64 | 79,07 | 95,56 |
| 3 model, mdb 0,5 | 60,86 | 78,43 | 84,91 | 81,67 | 68,72 | 78,84 | 95,70 |

- Baris model tunggal sama persis dengan skor run masing-masing: ensemble level span konsisten
  dengan postprocessing biasa.
- CV 5-fold per passage jika konfigurasi ensemble dipilih di validation: EM 78,18, F1 84,75,
  score 81,47 (terpilih per fold: sama rata; mdb 0,5 x4).
- Konfigurasi final dengan threshold dituning (CV 5-fold): EM 78,23, F1 85,17, score 81,70;
  threshold per fold -0,9844; -0,9844; -0,7235; -0,7235; -0,7235. Lebih rendah dari threshold 0,
  jadi threshold 0 dipertahankan.
- `evaluate` final: EM 78,43, F1 85,27, score 81,85. `make_submission` OK, kosong 784 (39,14%),
  terisi 1.219 (60,86%). ZIP `m2_ens_span_xl42_xl13_mdb_thr0_validation.zip` (output Kaggle).

### Pengamatan

- Skor tertinggi sejauh ini: +0,60 di atas XLM-R large tunggal terbaik dan +0,38 di atas ensemble
  base + large (81,47). Karena bobot ditetapkan sebelum melihat hasil, angka ini tidak bias
  pemilihan bobot.
- Kenaikan datang dari keragaman arsitektur: dua seed XLM-R saja hanya 81,26, sedangkan setiap
  pasangan XLM-R + mDeBERTa sudah 81,32-81,56. Selisih masih di sekitar variasi antar run
  (sekitar 0,5), jadi perlu dikonfirmasi di Codabench / test.
- Ensemble lebih konservatif (dijawab 60,86% vs 61-63% model tunggal) dan EM unanswerable naik
  (95,56), sementara F1 answerable tetap setara dengan model large.

## 2026-12-04 — Codabench Validation Phase: submission keempat (ensemble span 3 model)

- File: `m2_ens_span_xl42_xl13_mdb_thr0_validation.zip` (notebook 07, konfigurasi sama rata).
- Hasil Codabench: Exact Match 0,7843; Token F1 0,8527; Score 0,8185 (submission ID 1082496,
  2026-12-04 17:36). Sama dengan `src/evaluate.py` (EM 78,43, F1 85,27, score 81,85).
- Posisi saat dicek: peringkat 6 dari 12 baris leaderboard validation; per tim, peringkat 4 dari 4
  tim yang tampil (skor terbaik per tim: 0,9367; 0,8388; 0,8320; 0,8185).
- Naik +0,38 dari submission ketiga (0,8147).

## 2026-12-06 — M1 eksplorasi fitur: protokol evaluasi (ditetapkan sebelum eksperimen dijalankan)

Latar belakang: arahan mentoring 2026-12-04, M1 boleh ditambah fitur baru dan diuji fitur mana yang
membantu dan mana yang tidak. Skor turun tidak masalah; semua eksperimen dicatat, termasuk yang gagal.
Bagian ini hanya berisi inventaris dan protokol; belum ada angka hasil. Perubahan pada protokol
setelah eksperimen berjalan dicatat sebagai revisi bertanggal, bukan menimpa bagian ini.

### Inventaris 22 fitur dan kelompok

Sumber: `src/m1_features.py` (definisi), `src/m1_ranker.py` (`CAT_FEATURES`, `NUM_FEATURES`).
Fitur kategorikal 3, numerik 19 (termasuk fitur biner).

| Kelompok | Fitur | Isi |
|---|---|---|
| G1 Tipe jawaban | `qword`, `cand_type`, `qword_type` | kata tanya, tipe kandidat berbasis aturan (tanggal/tahun, angka, angka+satuan, nama/entitas, frasa lain), gabungan keduanya |
| G2 Skor retrieval | `sent_rank`, `sent_score`, `sent_score_ratio` | peringkat kalimat asal (1-3), skor TF-IDF kalimat asal, rasio terhadap kalimat peringkat 1 |
| G3 Posisi | `sent_idx`, `rel_start`, `at_sent_start`, `at_sent_end` | indeks kalimat asal, posisi relatif kandidat di passage, kandidat di awal/akhir kalimat |
| G4 Overlap leksikal | `q_overlap_sent`, `cand_q_overlap`, `window_q_overlap`, `dist_q` | porsi kata pertanyaan di kalimat, di dalam kandidat, di jendela +-5 token, dan jarak ke kata pertanyaan terdekat (maks 30) |
| G5 Panjang dan bentuk | `n_words`, `has_digit`, `has_year`, `first_cap` | panjang kandidat (kata), memuat angka, memuat tahun, huruf pertama kapital |
| G6 Tepi kandidat | `prev_punct`, `next_punct`, `first_func`, `last_func` | karakter sebelum/sesudah kandidat, kata fungsi (daftar 18 kata) di awal/akhir kandidat |

Keterbatasan yang diketahui dari membaca kode (dicatat sebelum ablation):

- Informasi tumpang tindih antar fitur. `cand_type` (G1) memakai aturan yang sama dengan `has_digit`,
  `has_year`, `first_cap` (G5); `qword_type` adalah hasil kali `qword` dan `cand_type`. Jadi menghapus
  satu kelompok belum tentu menghilangkan informasinya. Pasangan lain yang berkaitan: `sent_idx` dengan
  `rel_start`, `sent_rank` dengan `sent_score_ratio`. Hasil ablation per kelompok dibaca dengan catatan ini.
- `prev_punct` dan `next_punct` memakai `karakter in "(,;:"`. Untuk kandidat di awal atau akhir passage
  karakter tersebut berupa string kosong, dan `"" in "..."` bernilai True di Python, jadi fitur bernilai 1
  secara keliru pada kasus itu. Perilaku ini dipertahankan di baseline supaya hasil lama bisa direproduksi;
  jumlah kasusnya akan diukur di langkah berikutnya.
- Beberapa ide fitur baru sebenarnya sudah ada: jarak ke kata pertanyaan terdekat (`dist_q`), kata
  pertanyaan di jendela +-5 (`window_q_overlap`), diawali kapital (`first_cap`), memuat angka
  (`has_digit`), peringkat kalimat asal (`sent_rank`), tanda `(` sebelum kandidat (`prev_punct`, sebagian).
  Fitur baru akan diusulkan terpisah.

### Protokol (berlaku untuk semua konfigurasi)

**Data dan model**

1. Retriever TF-IDF, top-3 kalimat, kandidat 1-30 kata, label cocok EM dengan gold (`src/m1_labels.py`):
   tidak berubah dari 02d-02h. IDF di-fit dari seluruh passage train (tidak memakai label).
2. Ranker: `HistGradientBoostingClassifier` hiperparameter default sklearn, `random_state = 0` untuk semua
   konfigurasi; tiga fitur kategorikal di-ordinal-encode seperti `kind="hgb"`. Catatan: dengan data > 10.000
   baris, early stopping otomatis aktif dan memakai validation split acak 10% dari baris latih (bukan
   per soal); ini bagian dari hiperparameter default dan tidak diubah.
3. Data latih ranker: semua kandidat positif + 50 kandidat negatif acak per soal (`random.Random(seed)`
   dipakai berurutan atas semua soal train, sama dengan `src/m1_dataset.py`), soal unanswerable ikut
   menyumbang negatif. Seed sampling dasar = 0.
4. Cek reproduksi: tabel latih yang dibangun ulang dengan seed 0 harus sama dengan
   `data/processed/m1_train_rows.pkl` (406.003 baris, 4.485 positif). Jika berbeda, selisihnya dicatat
   sebelum eksperimen dilanjutkan.

**Cross-validation di TRAIN (dasar pemilihan fitur)**

5. 5-fold `GroupKFold` dengan grup = passage (string `context` yang sama), tanpa shuffle, sehingga fold
   deterministik dan sama untuk semua konfigurasi. Validation tidak dipakai untuk memilih konfigurasi.
6. Tiap fold: ranker dilatih dari baris latih (poin 3) milik soal di fold latih saja, lalu dievaluasi pada
   soal answerable di fold uji dengan SEMUA kandidat soal itu (tanpa sampling negatif). Top-1 = skor
   probabilitas tertinggi (`argsort` stabil). Jawaban = `context[start:end]`; EM dan F1 dari
   `src/evaluate.py` (normalisasi kompetisi), gold dengan skor terbaik; hit@3 = ada jawaban benar (EM)
   di 3 kandidat teratas. Soal unanswerable tidak masuk metrik ranker (sama dengan 02d-02f).
7. Metrik per konfigurasi: EM, F1, hit@3 pada soal answerable (%), dilaporkan sebagai rata-rata dari 5
   fold +- simpangan baku antar fold (ddof = 1). Metrik utama untuk pemilihan: EM answerable.
8. Fitur untuk semua kandidat soal train dihitung sekali dan disimpan di `data/processed/` (tidak
   di-commit). Konfigurasi hanya memilih kolom dari tabel ini.

**Noise**

9. Baseline (22 fitur) dijalankan dengan 3 seed sampling negatif (0, 1, 2); fold, `random_state` HGB,
   dan evaluasi tidak berubah. Noise R = selisih terbesar dan terkecil rata-rata EM answerable CV
   antar tiga seed. Konfigurasi lain dijalankan dengan seed 0 saja dan dibandingkan dengan baseline seed 0.
10. Aturan baca (ditetapkan sekarang): selisih EM answerable CV terhadap baseline yang <= R ditulis
    "tidak berbeda nyata". Sebagai informasi tambahan dilaporkan juga pada berapa dari 5 fold
    konfigurasi lebih baik dari baseline (pasangan fold yang sama).

**Pemilihan dan evaluasi di validation**

11. Konfigurasi final = EM answerable CV tertinggi (seri: F1, lalu jumlah fitur lebih sedikit). Hanya
    baseline dan konfigurasi final yang dievaluasi di validation, masing-masing sekali, supaya validation
    tidak ikut menyeleksi.
12. Evaluasi validation memakai pipeline lengkap seperti 02g: ranker dilatih dari seluruh baris latih
    (seed 0), skor top-1 + threshold tau dengan grid 0..1 (langkah 0,005) plus 1,01, tau dipilih lewat CV
    5-fold per passage di validation; dilaporkan EM, F1, score = (EM + F1) / 2 pada tau terbaik dan pada
    CV, plus AUC answerable vs unanswerable seperti 02h. Baseline dievaluasi ulang lewat jalur kode yang
    sama dan hasilnya dibandingkan dengan angka 02g yang tercatat (EM 36,25, F1 38,13, tau 0,87).

**Daftar eksperimen (urutan)**

- E0: baseline 22 fitur, seed 0, 1, 2; plus kontrol kandidat acak (seed 0) sebagai acuan batas bawah.
- E1: leave-one-group-out, 6 konfigurasi (semua fitur kecuali satu kelompok).
- E2: only-one-group, 6 konfigurasi.
- E3: pada 1-2 kelompok dengan |selisih EM answerable| terbesar di E1 yang melebihi R, ulangi per fitur
  (leave-one-out dan only-one). Jika tidak ada yang melebihi R, dipakai 1 kelompok dengan |selisih|
  terbesar dan dicatat bahwa pilihannya tidak melewati ambang noise.
- E4: permutation importance model baseline pada tiap fold uji (5 pengulangan per fitur, penurunan EM
  answerable). Catatan: fitur yang saling berkaitan cenderung terlihat kurang penting.
- Fitur baru (Langkah 3) memakai protokol yang sama; fitur level soal diuji lewat AUC
  answerable vs unanswerable, lalu sebagai input keputusan no-answer dibandingkan dengan threshold saja.

### Revisi protokol 2026-12-06: cek reproduksi dan aturan label

- Temuan: tabel latih yang dibangun ulang (seed 0, label dengan normalisasi saat ini) berisi 406.048 baris
  dan 4.530 positif, sedangkan `data/processed/m1_train_rows.pkl` berisi 406.003 baris dan 4.485 positif
  (keluaran notebook 02i bagian 2). Cek reproduksi pada poin 4 protokol gagal, dan eksperimen dihentikan.
- Diagnosis (skrip sementara, dijalankan sekali): himpunan positif di `m1_train_rows.pkl` sama persis dengan
  himpunan positif jika label dihitung dengan normalisasi `src/evaluate.py` versi sebelum commit 096a1e9
  (selisih 0 di kedua arah). Dengan normalisasi saat ini ada 45 positif tambahan dan tidak ada yang hilang.
  Contoh yang tampil semuanya kandidat dengan tanda pisah, mis. gold `11 Desember 1911` dan kandidat
  `11 Desember 1911 –`: normalisasi lama hanya membuang tanda baca ASCII, normalisasi kompetisi mengubah
  tanda baca Unicode seperti `–` menjadi spasi. Pickle dibuat 28/11, sebelum normalisasi diubah 03/12.
- Perubahan protokol:
  1. Cek reproduksi (poin 4) dilakukan dengan label dari pickle lama (`m1_cv.labels_from_rows`): baris latih
     seed 0 harus identik (baris, label, offset, 22 fitur). Pada uji 3.000 soal pertama train hasilnya
     identik (151.481 baris). Pengujian di seluruh train dilakukan di notebook 02i bagian 2.
  2. Semua eksperimen ablation memakai label dengan normalisasi saat ini (selaras dengan evaluator yang dipakai
     untuk EM), bukan label pickle lama. Pada uji 3.000 soal, 18 kandidat berubah menjadi positif dan tidak ada
     yang berubah menjadi negatif.
  3. Akibat: baseline ablation memakai data latih dengan label sedikit berbeda dari model M1 di 02g
     (45 positif dari 4.530). Perbandingan baseline pada poin 12 dengan angka 02g (EM 36,25, F1 38,13) tidak
     diharapkan identik; selisihnya dicatat sebagai pengamatan.


### M1 ablation fitur: hasil E0-E4 (2026-12-06)

Notebook `notebooks/02i_m1_ablation.ipynb`, kode `src/m1_cv.py`, tabel per fold dan ringkasan di
`outputs/m1_ablation/` (`cv_per_fold.csv`, `cv_summary.csv`, `noise_seeds.csv`, `permutation_importance.csv`).
Protokol seperti bagian sebelumnya: HGB default, train saja, 5-fold GroupKFold per passage, evaluasi pada semua
kandidat soal answerable fold uji, mean ± sd antar fold. Validation tidak dipakai.

**Cek reproduksi (bagian 2)**

- Tabel kandidat: 5.319.332 baris, 8.042 soal, 4.530 positif (3 fitur kategorikal: 11, 5, 55 kategori).
- (a) Dengan label pickle lama: 406.003 baris, label sama, offset sama, `fitur_beda: []` (22 fitur identik).
  Lolos.
- (b) Dengan label saat ini: 406.048 baris latih, 4.530 positif (pickle lama 4.485). 45 kandidat berubah
  menjadi positif dan 0 menjadi negatif, sesuai diagnosis pada revisi protokol. Contoh: gold `1258`, kandidat
  `1258[14] –`; gold `Eisleben`, kandidat `Eisleben–`.
- Kandidat mulai di posisi 0: 143.316 (2,69%); berakhir di akhir passage: 1.933 (0,036%); `prev_punct` = 1 pada
  semua kandidat posisi 0 dan `next_punct` = 1 pada semua kandidat akhir passage (1,0). Ini mengonfirmasi
  kebiasaan `"" in "(,;:"` yang dipertahankan di baseline.
- 8.042 soal, 4.491 answerable, fold: 1.609 / 1.609 / 1.608 / 1.608 / 1.608 soal.

**E0: baseline dan batas bawah**

| konfigurasi | EM answerable | F1 answerable | hit@3 |
|---|---|---|---|
| baseline seed 0 | 18,88 ± 2,15 | 36,22 ± 1,27 | 34,76 ± 0,95 |
| baseline seed 1 | 19,79 ± 1,88 | 36,64 ± 2,30 | 34,27 ± 0,95 |
| baseline seed 2 | 19,52 ± 2,02 | 36,88 ± 1,65 | 35,33 ± 2,03 |
| kandidat acak (seed 0) | 0,13 | 11,07 | 0,69 |

- Noise R = selisih maksimum EM CV antar seed sampling negatif = 0,91 poin EM (18,88; 19,79; 19,52).
  Selisih ≤ 0,91 dianggap tidak berbeda nyata.
- Catatan: EM ini dihitung hanya pada soal answerable dengan top-1 dari seluruh kandidat top-3 kalimat, tanpa
  keputusan no-answer. Angkanya tidak sebanding langsung dengan EM validation 02g (36,25) yang mencakup soal
  unanswerable dan threshold. Perbandingan baseline pada validation dilakukan pada Langkah 4.

**E1: leave-one-group-out (baseline seed 0 = 18,88)**

| konfigurasi | n fitur | EM ans | F1 ans | hit@3 | selisih EM | fold lebih baik | catatan |
|---|---|---|---|---|---|---|---|
| tanpa G1 tipe jawaban | 19 | 12,78 ± 1,49 | 28,09 ± 2,71 | 25,18 ± 1,14 | -6,10 | 0/5 | lebih buruk |
| tanpa G2 skor retrieval | 19 | 18,28 ± 2,18 | 35,32 ± 3,03 | 34,22 ± 1,97 | -0,60 | 3/5 | tidak berbeda nyata |
| tanpa G3 posisi | 18 | 18,43 ± 1,63 | 33,82 ± 1,35 | 33,26 ± 1,53 | -0,45 | 3/5 | tidak berbeda nyata |
| tanpa G4 overlap leksikal | 18 | 15,35 ± 2,21 | 31,79 ± 3,55 | 30,29 ± 2,82 | -3,53 | 0/5 | lebih buruk |
| tanpa G5 panjang dan bentuk | 18 | 9,82 ± 1,50 | 30,29 ± 2,23 | 21,55 ± 2,00 | -9,07 | 0/5 | lebih buruk |
| tanpa G6 tepi kandidat | 18 | 16,32 ± 0,88 | 34,47 ± 1,50 | 31,91 ± 0,67 | -2,56 | 1/5 | lebih buruk |

- Terbukti pada data ini: menghapus G5, G1, G4, atau G6 menurunkan EM melebihi R (0,91); G5 terbesar.
  Menghapus G2 atau G3 turun ≤ R pada EM (G3 menurunkan F1 sebesar 2,4 poin, tetapi sd antar fold 1,35-1,6).
- Hipotesis (belum diuji): G2 dan G3 tidak berbeda nyata karena informasinya sebagian tertutupi fitur
  overlap leksikal (G4), bukan karena tidak berguna. Pengujian only-one (E2) tidak memisahkan penjelasan ini.

**E2: only-one-group**

| konfigurasi | n fitur | EM ans | F1 ans | hit@3 | selisih EM | catatan |
|---|---|---|---|---|---|---|
| hanya G1 tipe jawaban | 3 | 3,79 ± 0,34 | 14,79 ± 0,66 | 8,17 ± 0,57 | -15,10 | lebih buruk |
| hanya G2 skor retrieval | 3 | 2,31 ± 0,74 | 5,65 ± 1,05 | 5,36 ± 1,08 | -16,57 | lebih buruk |
| hanya G3 posisi | 4 | 1,36 ± 0,49 | 17,17 ± 1,04 | 4,17 ± 1,37 | -17,52 | lebih buruk |
| hanya G4 overlap leksikal | 4 | 1,56 ± 0,58 | 10,66 ± 1,40 | 4,22 ± 1,72 | -17,33 | lebih buruk |
| hanya G5 panjang dan bentuk | 4 | 10,02 ± 0,78 | 19,04 ± 1,09 | 18,61 ± 2,02 | -8,86 | lebih buruk |
| hanya G6 tepi kandidat | 4 | 1,25 ± 0,24 | 14,72 ± 1,03 | 3,51 ± 1,01 | -17,63 | lebih buruk |

- Terbukti: tidak ada kelompok yang cukup sendirian. Hanya G5 yang mencapai EM 10,02 (≈ separuh baseline);
  kelompok lain 1,25-3,79, jauh di atas kontrol acak (0,13) tetapi jauh di bawah baseline.
- Pengamatan: EM dan F1 tidak bergerak searah. G3 (posisi) dan G6 (tepi) memberi F1 14-17 dengan EM ≈ 1,3:
  fitur itu memilih span di sekitar jawaban, tetapi tidak membatasi batasnya dengan tepat. Aturan seri
  (kandidat paling awal) pada kelompok dengan skor identik dapat memengaruhi angka only-one (G2, G3).
- Hipotesis: G5 menonjol sendirian karena `n_words` membedakan span panjang dari jawaban pendek (lihat E3).

**E3: per fitur pada G5 dan G1** (dipilih otomatis: dua kelompok dengan |selisih E1| > R terbesar)

| fitur | tanpa fitur: EM / F1 / hit@3 (selisih EM) | hanya fitur: EM / F1 / hit@3 |
|---|---|---|
| n_words | 10,24 / 30,59 / 22,53 (-8,64, lebih buruk) | 2,36 / 5,69 / 3,89 |
| has_digit | 18,79 / 36,15 / 34,53 (-0,09, tdk nyata) | 1,27 / 12,26 / 2,56 |
| has_year | 20,35 / 36,77 / 34,71 (+1,46, lebih baik, 3/5 fold) | 1,94 / 11,00 / 3,56 |
| first_cap | 18,52 / 36,14 / 34,11 (-0,36, tdk nyata) | 2,36 / 5,76 / 5,45 |
| qword | 18,65 / 36,34 / 33,91 (-0,23, tdk nyata) | 2,36 / 5,69 / 5,41 |
| cand_type | 18,46 / 35,55 / 34,72 (-0,42, tdk nyata) | 3,38 / 11,77 / 7,28 |
| qword_type | 19,12 / 36,68 / 33,86 (+0,24, tdk nyata) | 3,79 / 14,79 / 8,17 |

- Terbukti: dalam G5, `n_words` hampir seluruh kontribusi kelompok (tanpa `n_words` EM 10,24, hampir setara
  tanpa G5 = 9,82). `has_digit`, `has_year`, `first_cap` masing-masing tidak berbeda nyata saat dihapus.
- Terbukti: dalam G1, tidak ada satu fitur pun yang saat dihapus menurunkan EM melebihi R, padahal menghapus
  seluruh G1 menurunkan 6,10. Ini konsisten dengan informasi yang saling menggantikan di dalam G1
  (`qword_type` = kombinasi `qword` × `cand_type`); hanya hubungan struktural ini yang terbukti dari
  definisi fitur, kelebihan informasinya sendiri belum dihitung.
- `hanya qword_type` (3,79) sama dengan `hanya G1` (3,79 / 14,79 / 8,17): hasilnya identik karena `qword_type`
  sudah memuat `qword` dan `cand_type`.
- `tanpa has_year` naik +1,46 EM (> R = 0,91) pada 3 dari 5 fold dengan sd 1,25. Selisih ini hanya sedikit di atas
  R dan tidak konsisten antar fold, jadi diperlakukan sebagai kandidat penghapusan yang perlu dikonfirmasi
  pada seed lain, bukan sebagai temuan.

**E4: permutation importance** (baseline pada tiap fold uji, 5 pengulangan, penurunan EM answerable; 909 detik)

| set | penurunan EM (mean ± sd antar fold) |
|---|---|
| [kelompok] G1 tipe jawaban | 15,40 ± 2,36 |
| qword_type | 14,81 ± 2,06 |
| [kelompok] G5 panjang dan bentuk | 14,10 ± 2,06 |
| n_words | 12,84 ± 2,20 |
| [kelompok] G4 overlap leksikal | 9,82 ± 1,13 |
| [kelompok] G3 posisi | 6,82 ± 1,55 |
| [kelompok] G6 tepi kandidat | 6,81 ± 1,61 |
| has_year | 5,92 ± 3,39 |
| dist_q | 4,46 ± 1,62 |
| qword | 4,42 ± 1,03 |
| rel_start | 4,05 ± 0,94 |
| cand_q_overlap | 3,54 ± 0,88 |
| first_func | 3,23 ± 0,91 |
| q_overlap_sent | 2,98 ± 1,30 |
| at_sent_end | 2,91 ± 1,02 |
| [kelompok] G2 skor retrieval | 2,39 ± 0,93 |
| last_func | 2,16 ± 0,85 |
| first_cap | 2,07 ± 1,82 |
| window_q_overlap | 2,06 ± 0,88 |
| next_punct | 1,97 ± 1,29 |
| sent_score | 1,71 ± 0,56 |
| sent_score_ratio | 1,57 ± 0,73 |
| sent_idx | 1,54 ± 0,90 |
| has_digit | 0,15 ± 0,17 |
| at_sent_start | 0,13 ± 0,22 |
| sent_rank | 0,12 ± 0,30 |
| cand_type | 0,08 ± 0,40 |
| prev_punct | -0,06 ± 0,29 |

- Terbukti: fitur dengan penurunan ≈ 0 saat diacak (`has_digit`, `at_sent_start`, `sent_rank`, `cand_type`,
  `prev_punct`) tidak dipakai model yang sudah dilatih, dan penghapusannya (E3) tidak mengubah EM
  untuk `has_digit` dan `cand_type`.
- Perbedaan metode: `qword_type` saat diacak menurunkan EM 14,81, tetapi saat dihapus (E3) EM tidak berubah
  (+0,24). Dugaan (hipotesis): model yang dilatih tanpa `qword_type` memperoleh informasi yang sama dari
  `qword` + `cand_type`, sedangkan model yang sudah dilatih dengannya bergantung pada kolom itu. Ini sesuai
  catatan protokol bahwa fitur yang berkaitan sulit dibaca dari satu metode. Urutan permutation tidak dipakai sendirian untuk memilih fitur
  yang dihapus.
- Kandidat untuk dihapus pada Langkah 4 (hipotesis, perlu diuji CV): `has_year`, `prev_punct`,
  `sent_rank`, `at_sent_start`, `has_digit` (semuanya lemah di E3/E4). Keputusan akhir mengikuti aturan protokol
  (EM CV tertinggi, seri: F1, lalu fitur lebih sedikit).

**Ringkasan E0-E4**

- Fitur yang paling berpengaruh: `n_words` (G5) dan kelompok tipe jawaban (G1, lewat `qword_type`).
- G2 (skor retrieval) dan G3 (posisi) tidak menurunkan EM melebihi noise saat dihapus (EM CV baseline 18,88).
- Batasan: satu dataset, 5 fold, sd antar fold 1-3 poin EM; hanya baseline yang diulang dengan 3 seed, jadi R
  dihitung dari baseline dan dipakai untuk semua perbandingan.

### M1 fitur baru, putaran 1: N2, N3, N5 (E5, 2026-12-06)

Notebook `notebooks/02j_m1_new_features.ipynb`, kode `src/m1_newfeat.py` (fitur dihitung dari offset kandidat,
22 fitur baseline tidak diubah), hasil di `outputs/m1_ablation/new_features_*.csv`. Protokol sama dengan E0-E4
(HGB default, train saja, 5-fold per passage, validation tidak dipakai). Pembanding: baseline seed 0 yang dijalankan
ulang (EM 18,88 ± 2,15, sama dengan E0; `assert` lolos), R = 0,91.

Definisi fitur (hipotesis awal di kolom terakhir):

| kelompok | fitur | definisi | hipotesis awal |
|---|---|---|---|
| N2 kutip dan kurung | `in_quote` | awal kandidat berada di dalam tanda kutip | kutip menandai batas jawaban |
| | `in_paren` | awal kandidat berada di dalam kurung yang belum tertutup | idem |
| | `enclosed` | karakter sebelum kandidat pembuka (`"`, `“`, `(`) dan sesudahnya penutup | kandidat persis isi kutip/kurung |
| N3 panjang relatif | `sent_len` | jumlah kata kalimat asal | `n_words` terkuat di E3; versi relatif |
| | `n_words_rel` | `n_words` / `sent_len` | idem |
| N5 kapitalisasi | `cap_frac` | bagian kata kandidat yang diawali huruf kapital | `first_cap` hanya melihat kata pertama |
| | `all_cap` | semua kata kandidat berawalan kapital | idem |

Cek konsistensi: kandidat dengan jumlah kata tokenisasi passage ≠ `n_words`: 0 dari 5.319.332. Rata-rata fitur
(semua kandidat / positif): `cap_frac` 0,241 / 0,462; `all_cap` 0,039 / 0,356; `enclosed` 0,003 / 0,018;
`in_paren` 0,097 / 0,075; `in_quote` 0,015 / 0,011; `sent_len` 33,4 / 23,6; `n_words_rel` 0,335 / 0,207.

**Hasil (EM, F1, hit@3 = answerable, mean ± sd antar fold)**

| konfigurasi | n fitur | EM ans | F1 ans | hit@3 | selisih EM | fold lebih baik | catatan |
|---|---|---|---|---|---|---|---|
| baseline | 22 | 18,88 ± 2,15 | 36,22 ± 1,27 | 34,76 ± 0,95 | 0 | - | baseline |
| + N2 kutip dan kurung | 25 | 19,17 ± 2,10 | 36,60 ± 1,05 | 35,60 ± 0,94 | +0,29 | 3/5 | tidak berbeda nyata |
| + N3 panjang relatif | 24 | 18,50 ± 1,98 | 34,73 ± 0,66 | 34,13 ± 1,89 | -0,38 | 1/5 | tidak berbeda nyata |
| + N5 kapitalisasi | 24 | 23,01 ± 2,17 | 39,16 ± 1,58 | 39,47 ± 1,62 | +4,13 | 5/5 | lebih baik |
| + N2 + N3 + N5 | 29 | 22,28 ± 1,71 | 37,56 ± 1,44 | 39,18 ± 1,52 | +3,40 | 4/5 | lebih baik |
| + `in_quote` | 23 | 18,70 ± 1,56 | 36,07 ± 0,92 | 34,85 ± 0,57 | -0,18 | 1/5 | tidak berbeda nyata |
| + `in_paren` | 23 | 19,72 ± 1,37 | 37,37 ± 1,31 | 35,69 ± 1,14 | +0,84 | 3/5 | tidak berbeda nyata |
| + `enclosed` | 23 | 19,26 ± 1,77 | 36,22 ± 0,87 | 34,78 ± 0,54 | +0,38 | 4/5 | tidak berbeda nyata |
| + `sent_len` | 23 | 18,93 ± 1,53 | 35,58 ± 1,52 | 34,58 ± 0,48 | +0,05 | 1/5 | tidak berbeda nyata |
| + `n_words_rel` | 23 | 17,99 ± 2,29 | 34,55 ± 1,06 | 33,90 ± 2,78 | -0,89 | 1/5 | tidak berbeda nyata |
| + `cap_frac` | 23 | 21,25 ± 2,37 | 38,23 ± 2,56 | 37,82 ± 1,89 | +2,37 | 4/5 | lebih baik |
| + `all_cap` | 23 | 21,32 ± 2,84 | 38,39 ± 2,31 | 36,80 ± 2,54 | +2,44 | 4/5 | lebih baik |

**Ketahanan terhadap seed sampling negatif** (selisih EM terhadap baseline pada seed yang sama; baseline seed 1
19,79 dan seed 2 19,52 sama dengan E0):

| konfigurasi | seed 0 | seed 1 | seed 2 | positif di ketiga seed |
|---|---|---|---|---|
| + N5 kapitalisasi | +4,13 | +2,67 | +3,38 | ya |
| + N2 + N3 + N5 | +3,40 | +1,94 | +3,88 | ya |
| + `cap_frac` | +2,37 | +3,26 | +3,52 | ya |
| + `all_cap` | +2,44 | -0,28 | +0,80 | tidak |

Pengamatan:

- Terbukti pada data ini: menambahkan N5 menaikkan EM CV answerable 2,7 sampai 4,1 poin pada ketiga seed
  (lebih besar dari R = 0,91), dan hit@3 naik dari 34,76 menjadi 39,47 (seed 0). Seluruh 5 fold membaik pada
  seed 0.
- `cap_frac` konsisten di tiga seed (+2,37, +3,26, +3,52); `all_cap` tidak (seed 1: -0,28). Kenaikan N5 sebagian besar
  datang dari `cap_frac`, tetapi kedua fitur bersama (+4,13 / +2,67 / +3,38) lebih tinggi dari `cap_frac` sendiri pada
  seed 0 saja; selisih keduanya pada seed 1 dan 2 masih di dalam kisaran R sehingga belum dapat dikatakan
  kombinasi lebih baik dari `cap_frac` saja.
- N2 (kutip dan kurung) dan N3 (panjang relatif) tidak berbeda nyata dari baseline, baik sebagai kelompok maupun
  per fitur. `in_paren` (+0,84) berada di bawah R.
- Menambahkan N2 dan N3 ke N5 tidak membantu: 22,28 vs 23,01 (selisih -0,73 ≤ R, tidak berbeda nyata; F1 turun
  dari 39,16 ke 37,56).
- Hipotesis (belum diuji): N5 membantu karena sebagian besar jawaban berupa entitas atau tanggal berawalan kapital
  (rata-rata `all_cap` pada positif 0,356 vs 0,039 pada semua kandidat) sehingga fitur ini memisahkan jawaban
  dari frasa biasa lebih tajam daripada `first_cap` yang hanya melihat kata pertama. Hipotesis N2 (batas lewat
  kutip/kurung) dan N3 tidak didukung data ini; kemungkinan `n_words` sudah memuat informasi N3.
- Batasan: satu dataset, 5 fold, sd antar fold 1,4-2,8 poin EM; kenaikan dihitung terhadap baseline dengan
  sampling latih yang sama.

### M1 fitur baru, putaran 2: N6 dan N1 di atas baseline + N5 (E6, 2026-12-06)

Notebook `notebooks/02k_m1_new_features2.ipynb`, kode `src/m1_newfeat.py` (`extra_feature_table`), hasil di
`outputs/m1_ablation/new_features2_*.csv`. Protokol sama dengan E5. Pembanding = baseline + N5 (24 fitur),
dijalankan ulang dan sama dengan E5 (EM 23,01 ± 2,17; `assert` lolos). R = 0,91 (dari baseline 22 fitur, diasumsikan
berlaku juga untuk pembanding ini).

Definisi fitur:

| kelompok | fitur | definisi | hipotesis awal |
|---|---|---|---|
| N6 konteks tepi | `prev_cap_in` | kata tepat sebelum kandidat berkapital, di kalimat yang sama, dan bukan kata pertama kalimat | span terlalu pendek jika tetangga berkapital |
| | `next_cap` | kata tepat sesudah kandidat berkapital, di kalimat yang sama | idem |
| | `prev_digit`, `next_digit` | tetangga memuat angka | idem untuk angka |
| | `prev_func`, `next_func` | tetangga kata fungsi (daftar `FUNC_WORDS`) | kata fungsi menandai tepi yang tepat |
| N1 BM25 kalimat | `bm25` | skor BM25 (k1 1,5; b 0,75; IDF retriever; panjang rata-rata = rata-rata kalimat passage) | skor TF-IDF (G2) tidak berpengaruh di E1; BM25 menimbang panjang kalimat |
| | `bm25_ratio` | `bm25` / skor tertinggi di passage | idem |
| | `bm25_rank` | peringkat kalimat di antara semua kalimat passage (1 = terbaik) | idem |

Cek: tokenisasi ≠ `n_words`: 0; NaN: 0; `bm25_rank` = 1 pada 93,9% kandidat dari kalimat peringkat 1 TF-IDF.
Rata-rata (semua kandidat / positif): `prev_cap_in` 0,203 / 0,082; `next_cap` 0,226 / 0,081; `prev_func` 0,173 / 0,320;
`next_func` 0,178 / 0,263; `bm25` 12,6 / 14,7.

**Hasil (selisih EM terhadap baseline + N5)**

| konfigurasi | n fitur | EM ans | F1 ans | hit@3 | selisih EM | fold lebih baik | catatan |
|---|---|---|---|---|---|---|---|
| baseline + N5 (pembanding) | 24 | 23,01 ± 2,17 | 39,16 ± 1,58 | 39,47 ± 1,62 | 0 | - | baseline |
| + N6 konteks tepi | 30 | 24,27 ± 1,52 | 39,70 ± 1,83 | 40,95 ± 1,58 | +1,25 | 4/5 | lebih baik |
| + N1 BM25 kalimat | 27 | 21,66 ± 2,45 | 38,04 ± 2,19 | 38,35 ± 2,32 | -1,36 | 1/5 | lebih buruk |
| + N6 + N1 | 33 | 23,93 ± 1,71 | 39,15 ± 2,23 | 41,17 ± 1,20 | +0,92 | 4/5 | lebih baik |
| + `prev_cap_in` | 25 | 24,20 ± 1,10 | 39,93 ± 2,60 | 40,08 ± 1,46 | +1,19 | 4/5 | lebih baik |
| + `next_cap` | 25 | 23,39 ± 1,89 | 38,81 ± 1,59 | 39,30 ± 2,25 | +0,38 | 4/5 | tidak berbeda nyata |
| + `prev_digit` | 25 | 22,24 ± 0,74 | 39,10 ± 0,99 | 39,30 ± 1,13 | -0,77 | 2/5 | tidak berbeda nyata |
| + `next_digit` | 25 | 22,23 ± 2,75 | 38,92 ± 2,70 | 38,91 ± 1,94 | -0,79 | 1/5 | tidak berbeda nyata |
| + `prev_func` | 25 | 22,19 ± 1,72 | 39,08 ± 1,44 | 38,81 ± 1,13 | -0,82 | 1/5 | tidak berbeda nyata |
| + `next_func` | 25 | 22,12 ± 2,23 | 38,41 ± 1,68 | 38,74 ± 1,45 | -0,89 | 0/5 | tidak berbeda nyata |
| + `bm25` | 25 | 22,15 ± 1,90 | 38,54 ± 1,97 | 38,67 ± 2,28 | -0,87 | 1/5 | tidak berbeda nyata |
| + `bm25_ratio` | 25 | 22,50 ± 2,24 | 38,81 ± 1,44 | 38,63 ± 2,17 | -0,51 | 1/5 | tidak berbeda nyata |
| + `bm25_rank` | 25 | 22,02 ± 1,28 | 38,26 ± 1,42 | 38,51 ± 1,71 | -0,99 | 0/5 | lebih buruk |

**Ketahanan terhadap seed sampling negatif** (pembanding seed 1: 22,46; seed 2: 22,90):

| konfigurasi | seed 0 | seed 1 | seed 2 | positif di ketiga seed |
|---|---|---|---|---|
| + N6 konteks tepi | +1,25 | +3,54 | +1,90 | ya |
| + N6 + N1 | +0,92 | +2,98 | +2,19 | ya |
| + `prev_cap_in` | +1,19 | +1,72 | +1,47 | ya |

Pengamatan:

- Terbukti pada data ini: N6 menaikkan EM CV di atas baseline + N5 pada ketiga seed (+1,25 / +3,54 / +1,90) dan
  hit@3 dari 39,47 menjadi 40,95. Kenaikan seed 0 hanya sedikit di atas R (0,91); pada seed 1 dan 2 lebih besar.
- Dalam N6, hanya `prev_cap_in` yang melewati R sendirian (+1,19 / +1,72 / +1,47). Fitur tetangga lain (angka, kata
  fungsi, `next_cap`) tidak berbeda nyata. Hipotesis "kata fungsi menandai tepi yang tepat" tidak didukung.
- N1 (BM25) tidak membantu: sebagai kelompok -1,36 (lebih buruk), dan menambahkannya ke N6 menurunkan EM dari 24,27
  ke 23,93 (selisih -0,34 ≤ R, tidak berbeda nyata). Hipotesis bahwa BM25 memperbaiki sinyal retrieval tidak didukung;
  kemungkinan (hipotesis) 94% kandidat berasal dari kalimat yang peringkat BM25-nya sama dengan TF-IDF.
- N4 (panjang vs tipe tanya) tidak diuji. Alasan (hipotesis, tidak diuji): HGB dapat mempelajari interaksi `qword` ×
  `n_words` sendiri, dan statistik panjang jawaban per tipe tanya berasal dari label sehingga harus dihitung ulang
  di tiap fold latih agar CV bersih.
- Konfigurasi ranker terbaik sejauh ini: baseline + N5 + N6 (30 fitur), EM CV 24,27 (seed 0) dibanding baseline awal
  18,88. Seleksi di atas dilakukan pada CV yang sama sehingga angkanya cenderung optimistis; angka yang tidak bias
  hanya dari evaluasi validation sekali pada Langkah 4.

### M1 pemangkasan fitur lemah di atas B2 (E7, 2026-12-06)

Notebook `notebooks/02l_m1_pruning.ipynb`, hasil di `outputs/m1_ablation/pruning_*.csv`. Protokol sama dengan E5-E6.
Acuan B2 = baseline + N5 + N6 (30 fitur); dijalankan ulang dan sama dengan E6 (EM 24,27; `assert` lolos). R = 0,91.
Setiap konfigurasi dijalankan pada seed sampling negatif 0, 1, 2. Daftar fitur yang dibuang berasal dari E3/E4/E6:

- "importance ~ 0" (E4): `prev_punct`, `sent_rank`, `at_sent_start`, `has_digit`.
- `has_year` (E3: penghapusan menaikkan EM +1,46 pada baseline).
- "N6 lemah" (E6: tidak berbeda nyata): `next_digit`, `prev_func`, `next_func`, `prev_digit`. N6 yang tersisa:
  `prev_cap_in`, `next_cap`.

| konfigurasi | n fitur | EM seed 0 | F1 seed 0 | hit@3 seed 0 | EM seed 0 / 1 / 2 | EM rata-rata 3 seed | selisih vs B2 (seed 0 / 1 / 2) |
|---|---|---|---|---|---|---|---|
| B2 (acuan) | 30 | 24,27 ± 1,52 | 39,70 | 40,95 | 24,27 / 26,00 / 24,80 | 25,02 | - |
| B2 − `has_year` | 29 | 24,95 ± 2,36 | 40,29 | 41,08 | 24,95 / 25,42 / 24,80 | 25,06 | +0,69 / −0,58 / 0,00 |
| B2 − 4 fitur importance ~ 0 | 26 | 25,05 ± 1,49 | 40,17 | 41,75 | 25,05 / 25,64 / 25,70 | 25,46 | +0,78 / −0,36 / +0,90 |
| B2 − `has_year` − 4 fitur importance ~ 0 | 25 | 24,71 ± 2,23 | 40,04 | 41,63 | 24,71 / 24,44 / 24,88 | 24,68 | +0,44 / −1,56 / +0,08 |
| B2 − 4 fitur N6 lemah | 26 | 25,96 ± 0,64 | 41,18 | 41,13 | 25,96 / 25,89 / 24,99 | 25,62 | +1,69 / −0,11 / +0,19 |
| B2 − semua di atas | 21 | 23,97 ± 2,76 | 39,51 | 40,23 | 23,97 / 23,30 / 24,08 | 23,78 | −0,30 / −2,70 / −0,72 |

Pengamatan:

- Terbukti pada data ini: tidak ada pemangkasan yang berbeda nyata dari B2 secara konsisten di ketiga seed. Hanya
  "B2 − 4 fitur N6 lemah" yang melewati R pada seed 0 (+1,69), tetapi pada seed 1 dan 2 selisihnya −0,11 dan +0,19
  (≤ R). Rata-rata tiga seed: 25,62 dibanding 25,02 (+0,60, ≤ R).
- Membuang semua fitur lemah sekaligus (21 fitur) menurunkan EM pada ketiga seed (−0,30 / −2,70 / −0,72), jadi
  pemangkasan agresif tidak aman pada data ini. Fitur yang tampak tidak berguna satu per satu tidak sepenuhnya
  dapat dibuang bersama (hipotesis: sebagian saling menggantikan).
- Aturan protokol memilih konfigurasi dengan EM CV tertinggi (seri: F1, lalu fitur lebih sedikit): pada seed 0 itu
  "B2 − 4 fitur N6 lemah" (EM 25,96, F1 41,18, 26 fitur). Konfigurasi yang sama juga tertinggi pada rata-rata
  tiga seed (25,62) dan fiturnya lebih sedikit daripada B2. Karena selisihnya terhadap B2 di dalam kisaran noise
  pada dua dari tiga seed, keunggulan atas B2 dicatat sebagai lemah, bukan terbukti.

**Konfigurasi ranker final M1 (dipilih lewat CV train saja):** baseline 22 fitur + N5 (`cap_frac`, `all_cap`) +
`prev_cap_in` + `next_cap` = 26 fitur. Konfigurasi ini dan baseline 22 fitur dievaluasi sekali di validation pada
Langkah 4. Seleksi dilakukan pada CV yang sama dengan evaluasi sehingga EM CV cenderung optimistis.

### M1 keputusan no-answer di train: AUC fitur level soal dan classifier kecil (E8, 2026-12-06)

Notebook `notebooks/02m_m1_no_answer_cv.ipynb`, kode `src/m1_noans.py`, hasil di `outputs/m1_ablation/noans_*.csv`.
Semua di train (CV 5-fold per passage); validation tidak dipakai. 8.042 soal: 4.491 answerable, 3.551 unanswerable
(44,16% unanswerable, sehingga jawaban kosong untuk semua soal bernilai 44,16 EM = F1 = score).

Metode:

- Skor top-1 out-of-fold untuk semua soal train (termasuk unanswerable) dari ranker yang dilatih di fold lain (seed
  sampling negatif 0, 1, 2). Dua ranker: baseline 22 fitur (EM top-1 answerable 18,88 / 19,80 / 19,53) dan final 26
  fitur = baseline + `cap_frac`, `all_cap`, `prev_cap_in`, `next_cap` (25,96 / 25,90 / 25,01).
- Keputusan: jawab dengan top-1 jika skor atau probabilitas ≥ tau, selain itu kosong. Tau dipilih pada grid 0..1
  (langkah 0,005, plus 1,01) di fold latih dan dipakai di fold uji; untuk classifier tau dipilih dari prediksi
  out-of-fold di dalam fold latih (CV bersarang, 4 lipatan per passage).
- Classifier: HistGradientBoosting (`max_depth=3`, `max_iter=100`, `learning_rate=0.05`, `random_state=0`; hiperparameter
  ditetapkan di awal, tidak dituning) yang memprediksi P(answerable). Set fitur: A `s1`; B + `s2`, `top5`; C + fitur
  retrieval; D + fitur soal vs passage. Definisi fitur level soal di docstring `src/m1_noans.py`.

AUC answerable (positif) vs unanswerable per fitur, train, seed 0 (AUC < 0,5 = arah terbalik; AUC_arah = max(AUC, 1 − AUC)):

| fitur | AUC | AUC_arah |
|---|---|---|
| `s1` ranker baseline / final | 0,574 / 0,574 | 0,574 / 0,574 |
| `s2` baseline / final | 0,568 / 0,572 | |
| `top5` baseline / final | 0,579 / 0,577 | |
| `sent_tfidf` | 0,618 | 0,618 |
| `sent_gap` | 0,545 | 0,545 |
| `overlap_top` | 0,630 | 0,630 |
| `overlap_max` | 0,641 | 0,641 |
| `q_len` | 0,413 | 0,587 |
| `q_miss_frac` | 0,363 | 0,637 |
| `q_cap_miss` | 0,398 | 0,602 |
| `q_num_miss` | 0,487 | 0,513 |
| `has_neg` | 0,485 | 0,515 |
| `n_sent` | 0,490 | 0,510 |
| `qword` | 0,481 | 0,519 |

Skor (EM / F1 / score = (EM+F1)/2, % atas semua 8.042 soal; seed 0 kecuali kolom terakhir):

| ranker | keputusan | EM | F1 | score seed 0 | score seed 0 / 1 / 2 | AUC rata-rata |
|---|---|---|---|---|---|---|
| baseline 22 | selalu kosong | 44,16 | 44,16 | 44,16 | 44,16 / 44,16 / 44,16 | - |
| baseline 22 | threshold saja (`s1`) | 43,83 | 43,88 | 43,85 | 43,85 / 43,86 / 44,16 | 0,573 |
| baseline 22 | classifier A | 43,83 | 43,88 | 43,85 | 43,85 / 44,16 / 44,14 | 0,561 |
| baseline 22 | classifier B | 44,03 | 44,05 | 44,04 | 44,04 / 44,16 / 44,16 | 0,573 |
| baseline 22 | classifier C | 45,29 | 46,47 | 45,88 | 45,88 / 45,82 / 46,16 | 0,659 |
| baseline 22 | classifier D | 45,54 | 47,27 | 46,40 | 46,40 / 46,45 / 46,56 | 0,741 |
| final 26 | selalu kosong | 44,16 | 44,16 | 44,16 | 44,16 / 44,16 / 44,16 | - |
| final 26 | threshold saja (`s1`) | 44,16 | 44,16 | 44,16 | 44,16 / 44,16 / 44,16 | 0,571 |
| final 26 | classifier A | 44,13 | 44,15 | 44,14 | 44,14 / 44,12 / 44,15 | 0,566 |
| final 26 | classifier B | 44,08 | 44,14 | 44,11 | 44,11 / 44,14 / 44,15 | 0,571 |
| final 26 | classifier C | 45,66 | 46,86 | 46,26 | 46,26 / 46,38 / 46,51 | 0,658 |
| final 26 | classifier D | 45,96 | 47,74 | 46,85 | 46,85 / 46,82 / 47,07 | 0,742 |

Selisih score classifier terhadap threshold saja (seed 0 / 1 / 2):

| ranker | A | B | C | D |
|---|---|---|---|---|
| baseline 22 | +0,00 / +0,30 / −0,01 | +0,18 / +0,30 / +0,00 | +2,02 / +1,97 / +2,00 | +2,55 / +2,60 / +2,40 |
| final 26 | −0,02 / −0,03 / −0,01 | −0,05 / −0,01 / −0,01 | +2,10 / +2,23 / +2,35 | +2,70 / +2,67 / +2,91 |

Pengamatan:

- Terbukti pada data ini: dengan skor top-1 ranker saja, keputusan threshold tidak melebihi jawaban kosong untuk
  semua soal (final 26: 44,16 = 44,16 pada tiga seed; baseline 22: 43,85 / 43,86 / 44,16). AUC `s1` hanya 0,571-0,574.
  Peningkatan ranker (EM top-1 answerable 18,9 → 26,0) tidak mengubah skor keputusan no-answer pada threshold saja.
- Terbukti: classifier dengan fitur retrieval dan fitur soal vs passage (C, D) menaikkan score +2,0 sampai +2,9
  poin terhadap threshold saja pada ketiga seed, untuk kedua ranker; AUC naik dari ≈0,57 menjadi 0,66 (C) dan 0,74 (D).
  Classifier A dan B (hanya fitur dari ranker) tidak berbeda dari threshold saja (selisih −0,05 sampai +0,30).
- Fitur dengan AUC_arah tertinggi adalah fitur yang tidak berasal dari ranker: `overlap_max` 0,641, `q_miss_frac` 0,637,
  `overlap_top` 0,630, `sent_tfidf` 0,618, `q_cap_miss` 0,602, `q_len` 0,587. `q_num_miss`, `has_neg`, `n_sent`,
  `qword` mendekati 0,5 secara individual.
- Dengan classifier D, ranker final 26 lebih tinggi dari baseline 22 pada ketiga seed (46,85 / 46,82 / 47,07 vs
  46,40 / 46,45 / 46,56; selisih +0,45 / +0,37 / +0,51), selisih kecil tetapi searah.
- Hipotesis (belum diuji): soal unanswerable di data dibuat dengan mengubah entitas atau kata dari soal answerable
  sehingga lebih banyak kata soal yang tidak muncul di passage (`q_miss_frac` lebih tinggi pada unanswerable).
  Hanya arah AUC yang mendukung; tidak ada pengecekan langsung terhadap cara pembuatan data.
- Batasan: skor adalah CV di train (komposisi 44% unanswerable) dan tidak langsung sebanding dengan validation
  (36% unanswerable). Classifier dilatih pada skor top-1 out-of-fold, sedangkan di validation skor top-1 berasal dari
  ranker yang dilatih pada seluruh train; pergeseran distribusi ini kecil tetapi belum diukur.

**Konfigurasi final M1, ditetapkan dari hasil CV train sebelum evaluasi validation:** ranker 26 fitur (baseline 22 +
`cap_frac`, `all_cap`, `prev_cap_in`, `next_cap`, seed sampling 0) dengan keputusan no-answer classifier D (HGB kecil
di atas `s1`, `s2`, `top5`, fitur retrieval, fitur soal vs passage). Tau dipilih dari prediksi out-of-fold seluruh
train. Pembanding di validation: baseline 22 fitur + threshold saja (keputusan seperti 02g), serta dua konfigurasi
atribusi (baseline 22 + classifier D, ranker final + threshold saja). Masing-masing dievaluasi sekali.

### M1 evaluasi final di validation (E9, 2026-12-07)

Notebook `notebooks/02n_m1_final_validation.ipynb`, hasil di `outputs/m1_ablation/validation_final.csv`, prediksi di
`outputs/predictions/m1_validation_*.csv` (tidak di-commit). Konfigurasi final sudah ditetapkan di E7 dan E8 sebelum
notebook ini dijalankan. Semua model dilatih di train saja; empat konfigurasi dievaluasi sekali masing-masing di
validation (2.003 soal: 1.282 answerable, 721 unanswerable; jawaban kosong untuk semua soal = 36,00).

Prosedur: ranker dilatih pada seluruh baris latih (seed sampling 0, label dengan normalisasi saat ini); tabel kandidat
validation (1.303.629 kandidat, 2.003 soal punya kandidat) dibangun dengan kode yang sama dan kode kategori dipetakan ke
kode train (0 kategori tidak dikenal; tanpa pemetaan kode kategori tabel validation berbeda dari train). Tau dipilih dari
train (skor top-1 out-of-fold untuk threshold saja; probabilitas out-of-fold untuk classifier D) lalu dipakai apa adanya
di validation. Skor dicek ulang lewat `src/evaluate.py` (sama dengan perhitungan notebook). Reproduksi train: EM top-1
answerable out-of-fold 18,88 (baseline) dan 25,96 (final); score CV classifier D 46,40 dan 46,85, sama dengan E8.

| konfigurasi | tau dari train | EM | F1 | score | AUC | answerable dijawab | unanswerable dikosongkan | EM answerable (dari semua answerable) |
|---|---|---|---|---|---|---|---|---|
| baseline 22 + threshold saja | 1,01 | 36,00 | 36,00 | 36,00 | 0,573 | 0,00% | 100,00% | 0,00% |
| final 26 + threshold saja | 1,00 | 35,80 | 35,83 | 35,81 | 0,571 | 0,86% | 99,45% | 0,00% |
| baseline 22 + classifier D | 0,765 | 38,49 | 40,93 | 39,71 | 0,741 | 18,80% | 98,06% | 4,99% |
| **final 26 + classifier D** | 0,750 | **38,54** | **41,07** | **39,81** | 0,740 | 22,62% | 96,39% | 6,01% |

Pembanding cara 02g (tau ditala di validation, optimistis) dan CV di validation:

| konfigurasi | tau terbaik di validation | score dengan tau itu | score CV 5-fold di validation |
|---|---|---|---|
| baseline 22 + threshold saja | 0,900 | 37,13 | 36,88 |
| final 26 + threshold saja | 1,010 | 36,00 | 36,00 |
| baseline 22 + classifier D | 0,750 | 39,89 | 39,69 |
| final 26 + classifier D | 0,745 | 39,94 | 39,70 |

EM top-1 pada soal answerable tanpa keputusan no-answer di validation: baseline 22 = 19,03; final 26 = 22,54.

Pengamatan:

- Terbukti pada data ini: konfigurasi final mencapai score 39,81 (EM 38,54, F1 41,07), 3,81 poin di atas jawaban kosong
  (36,00) dan 2,62 poin di atas angka 02g (37,19, tau ditala di validation). Tau final berasal dari train, bukan dari
  validation; dengan tau yang ditala di validation score-nya 39,94 (selisih +0,13), dan tau terbaik di validation (0,745)
  hampir sama dengan tau dari train (0,750).
- Terbukti: peningkatan berasal dari classifier no-answer. Baseline 22 + classifier D = 39,71 (+3,71 dari kosong),
  sedangkan threshold saja tidak melampaui jawaban kosong dengan tau dari train (36,00 dan 35,81). AUC answerable vs
  unanswerable di validation 0,740-0,741 untuk classifier D (train, out-of-fold: 0,742) dan 0,571-0,573 untuk skor
  top-1, sehingga hasil train bertahan di validation.
- Sumbangan ranker 26 fitur terhadap score akhir kecil: 39,81 vs 39,71 (+0,10, satu seed, tidak dapat dibedakan dari
  noise; pada CV train +0,37 sampai +0,51). Sumbangannya terlihat pada EM top-1 answerable: 19,03 → 22,54 (+3,5) di
  validation, dibanding 18,88 → 25,96 (+7,1) pada CV train. Kenaikan di validation hanya sekitar separuh kenaikan CV;
  dugaan (hipotesis, belum diuji) bagian dari kenaikan CV berasal dari seleksi fitur pada CV yang sama.
- Classifier D menjawab 18,8-22,6% soal dan mengosongkan 96,4-98,1% soal unanswerable; EM jawaban pada soal
  answerable hanya 5,0-6,0% dari seluruh answerable, jadi hampir seluruh score berasal dari mengosongkan soal
  unanswerable dengan benar.
- Baseline 22 + threshold dengan tau ditala di validation = 37,13, sedekat angka 02g (37,19); selisih -0,06 sesuai
  perbedaan data latih (label dengan 45 positif lebih banyak) dan model yang dilatih ulang.
- Skor M1 (39,81 pada skala (EM+F1)/2 dalam persen) tidak dibandingkan dengan skor M2 (81,85) dalam catatan ini
  karena keduanya berasal dari metode berbeda; hanya dicatat sebagai angka terpisah.
- Batasan: satu evaluasi per konfigurasi, satu seed ranker di validation, 2.003 soal; perbedaan antar konfigurasi
  classifier (+0,10) tidak dibuktikan signifikan. Classifier dilatih pada skor top-1 out-of-fold, sedangkan di validation
  skor berasal dari ranker yang dilatih di seluruh train.

## 2026-12-07 — M2: fine-tuning mDeBERTa-v3 base SQuAD 2.0, seed 13 (Colab)

- Notebook: `notebooks/03_m2_train_colab.ipynb`, `PRESET = "mdeberta_base_squad2_seed13"`: semua angka sama dengan
  `mdeberta_base_squad2` (lr 3e-5, 3 epoch, batch 8 x grad_acc 4 = 32, fp16), hanya `seed = 13`. Zero-shot dilewati
  (sudah diukur di run seed 42). Tujuan: anggota keempat ensemble level span di `07_m2_span_ensemble.ipynb`.
- Lingkungan: Google Colab, GPU Tesla T4; Python 3.13.16, torch 2.14.1+cu130 (CUDA 13.0), transformers 5.25.1,
  accelerate 1.15.0, numpy 2.4.6, pandas 2.2.3, protobuf 7.36.2. Run seed 42 sebelumnya di Kaggle, jadi lingkungan
  kedua run berbeda.
- Data: train 8.042 soal -> 8.372 window; validation 2.003 soal -> 2.079 window (sama dengan run seed 42).
- Training: 786 step, 19,5 menit termasuk evaluasi per epoch (`train_runtime` 1168 detik; `train_loss` rata-rata 0,553).
  Loss turun dari 1,028 (step 50) ke 0,351 (step 750), tanpa NaN. `FutureWarning` soal `gradient_checkpointing`
  (deprecated) muncul dan tidak memengaruhi hasil.

| Epoch | EM | F1 | Disimpan |
|---|---|---|---|
| 1 | 74,64 | 81,32 | ya |
| 2 | 75,54 | 82,64 | ya |
| 3 | 75,69 | 82,90 | ya (terbaik) |

| Konfigurasi | Dijawab (%) | EM | F1 | EM answerable | F1 answerable | EM unanswerable |
|---|---|---|---|---|---|---|
| fine-tuned, threshold 0 | 62,71 | 75,79 | 82,97 | 66,30 | 77,52 | 92,65 |
| fine-tuned, threshold 2,0557 (dituning) | 60,31 | 76,29 | 83,20 | 65,44 | 76,25 | 95,56 |
| fine-tuned, CV 5-fold per passage | 60,71 | 75,64 | 82,61 | 65,13 | 76,03 | 94,31 |

- Threshold per fold CV: 0,8124; 2,6313; 1,9615; 1,9615; 2,0557.
- `evaluate`: threshold 0 EM 75,79, F1 82,97, score 79,38; tuned EM 76,29, F1 83,20, score 79,74.
- Checkpoint di repo privat Hugging Face `bddaax/m2_mdeberta_squad2_lr3e-5_ep3_seed13`
  (`config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `outputs/*`); `outputs/` juga
  disalin ke Google Drive. Skor resmi `score.py` tidak tercantum pada output yang dikirim.

### Pengamatan

- Dibanding run seed 42 (threshold 0: EM 76,04, F1 83,12, score 79,58): score seed 13 79,38, selisih −0,20, di
  dalam variasi antar run yang tercatat (≈ ±0,5 score; GPU fp16 tidak deterministik, dan lingkungan berbeda).
  Dengan threshold dituning: 79,74 (seed 42: 79,99), selisih −0,25.
- Epoch terbaik berbeda: seed 13 terbaik di epoch 3 (EM naik tiap epoch), seed 42 di epoch 2.
- Pola threshold sama dengan seed 42: pada threshold 0 model terlalu sering menjawab (62,71% dijawab, EM unanswerable
  92,65), dan threshold positif yang dituning (2,06; seed 42: 1,43) menaikkan EM unanswerable ke 95,56. Threshold per
  fold berkisar 0,81-2,63.
- Belum diuji: apakah anggota keempat menaikkan ensemble; dijalankan di notebook 07 (empat model, bobot sama rata,
  ditetapkan sebelum melihat hasil).

## 2026-12-07 — M2: ensemble level span empat model (XLM-R large s42, s13 + mDeBERTa s42, s13) (Colab)

- Notebook: `notebooks/07_m2_span_ensemble.ipynb` (Colab, GPU T4; Python 3.13.16, torch 2.14.1+cu130, transformers 5.25.1).
  Anggota dibaca dari repo privat Hugging Face `bddaax/*`: `xl42` (`m2_xlmr_large_squad2_lr1.5e-5_ep3`), `xl13`
  (`..._seed13`), `mdb` (`m2_mdeberta_squad2_lr3e-5_ep3`), `mdb13` (`..._seed13`). Semua dilatih hanya dengan `train.jsonl`.
- Konfigurasi final ditetapkan **sebelum melihat hasil**: empat model bobot sama (1/4), threshold 0 (`FINAL = "4 model,
  sama rata"`). Konfigurasi lain dihitung hanya sebagai informasi.
- Waktu inferensi validation (satu model): xl42 150 detik (2.036 window), xl13 157 detik, mdb 74 detik (2.079 window),
  mdb13 74 detik. `test.jsonl` tidak ada di Drive, jadi hanya validation yang diproses.
- Pip memberi peringatan konflik versi (`ydf` memerlukan protobuf < 7, `datasets` memerlukan huggingface-hub < 2);
  tidak memengaruhi notebook ini.

Skor validation per konfigurasi (threshold 0, n = 2003, `score` = (EM+F1)/2):

| Konfigurasi | Dijawab (%) | EM | F1 | EM answerable | F1 answerable | EM unanswerable | score |
|---|---|---|---|---|---|---|---|
| xl42 | 61,21 | 77,73 | 84,76 | 68,17 | 79,16 | 94,73 | 81,25 |
| xl13 | 61,06 | 77,58 | 84,70 | 67,86 | 78,97 | 94,87 | 81,14 |
| mdb | 63,01 | 76,04 | 83,12 | 67,08 | 78,15 | 91,96 | 79,58 |
| mdb13 | 62,71 | 75,79 | 82,97 | 66,30 | 77,52 | 92,65 | 79,38 |
| mdb + mdb13 | 62,46 | 76,44 | 83,38 | 67,16 | 78,01 | 92,93 | 79,91 |
| xl42 + xl13 | 61,06 | 77,78 | 84,74 | 68,25 | 79,13 | 94,73 | 81,26 |
| xl42 + mdb | 60,46 | 78,03 | 84,62 | 68,25 | 78,54 | 95,42 | 81,32 |
| xl13 + mdb | 60,66 | 78,38 | 84,74 | 68,64 | 78,57 | 95,70 | 81,56 |
| 3 model (xl42, xl13, mdb), mdb 0,2 | 61,26 | 78,08 | 84,98 | 68,72 | 79,50 | 94,73 | 81,53 |
| 3 model, mdb 0,25 | 61,16 | 78,08 | 84,98 | 68,64 | 79,41 | 94,87 | 81,53 |
| 3 model, mdb 0,4 | 60,76 | 78,33 | 85,01 | 68,64 | 79,07 | 95,56 | 81,67 |
| 3 model, mdb 0,5 | 60,86 | 78,43 | 84,91 | 68,72 | 78,84 | 95,70 | 81,67 |
| 3 model, sama rata | 60,86 | 78,43 | 85,27 | 68,80 | 79,48 | 95,56 | 81,85 |
| 3 model (xl42, xl13, mdb13) | 61,06 | 78,28 | 85,23 | 68,64 | 79,50 | 95,42 | 81,76 |
| 4 model, XLM-R 0,4 | 61,66 | 77,88 | 84,57 | 68,41 | 78,86 | 94,73 | 81,23 |
| 4 model, XLM-R 0,6 | 61,01 | 78,33 | 85,15 | 68,64 | 79,29 | 95,56 | 81,74 |
| **4 model, sama rata (final)** | 61,06 | **78,38** | **84,96** | 68,72 | 79,00 | 95,56 | **81,67** |

- Estimasi tanpa bias pemilihan konfigurasi (konfigurasi ensemble dipilih di fold latih, CV 5-fold per passage): EM
  77,98, F1 84,60, score 81,29. Konfigurasi terpilih per fold: 3 model sama rata; 3 model mdb 0,5 (dua fold); 4 model
  XLM-R 0,6; 4 model sama rata.
- 4 model sama rata dengan threshold dituning lewat CV 5-fold per passage: EM 78,18, F1 84,95, score 81,56; threshold per
  fold -0,4832; -0,4518; -0,0964; -0,0964; -0,0964.
- File submission validation 4 model (threshold 0): 2.003 baris, jawaban kosong 780 (38,94%), terisi 1.223 (61,06%);
  `evaluate`: EM 78,38, F1 84,96, score 81,67. ZIP `m2_ens_span_xl42_xl13_mdb_mdb13_thr0_validation.zip` berisi
  `submission.csv` (disalin ke Google Drive). Disubmit ke Codabench kemudian (lihat submission kelima).

### Pengamatan

- Pemeriksaan pipeline: baris model tunggal sama dengan run masing-masing (xl42 81,25; xl13 81,14; mdb 79,58) dan
  "3 model, sama rata" mereproduksi 81,85 dari catatan sebelumnya.
- Terbukti pada data ini: menambah anggota keempat **tidak menaikkan** skor. 4 model sama rata = 81,67, lebih rendah
  0,18 dari 3 model sama rata (81,85). Selisih ini di dalam variasi antar run (±0,5), sehingga tidak dapat dikatakan
  lebih baik maupun lebih buruk.
- Mengganti `mdb` dengan `mdb13` di ensemble 3 model memberi 81,76 (selisih -0,09 dari 81,85): kedua seed mDeBERTa setara
  dalam noise. Dua mDeBERTa saja (`mdb + mdb13`) 79,91, di atas keduanya sendiri (79,58 dan 79,38), kenaikan 0,33-0,53.
- Semua ensemble yang memuat kedua XLM-R large dan minimal satu mDeBERTa berada di 81,5-81,85, sehingga skor tampak
  mendatar di sekitar 81,7; menambah bobot mDeBERTa (model yang lebih lemah) tidak menaikkan skor (XLM-R 0,4: 81,23;
  XLM-R 0,6: 81,74).
- Dibanding 3 model sama rata, 4 model memiliki F1 answerable lebih rendah (79,00 vs 79,48) dengan EM unanswerable sama
  (95,56).
- Threshold yang dituning tidak membantu pada ensemble 4 model: CV 81,56 vs 81,67 pada threshold 0.
- Konfigurasi yang dipilih per fold berbeda-beda, jadi pemilihan konfigurasi ensemble di validation tidak stabil; estimasi
  jujur dengan pemilihan = 81,29.
- Hipotesis (belum diuji): ensemble sudah jenuh karena kesalahan XLM-R large dan mDeBERTa sebagian besar sama, sehingga
  anggota tambahan hanya menambah variasi kecil.

## 2026-12-07 — Codabench Validation Phase: submission kelima (ensemble span 4 model)

- File: `m2_ens_span_xl42_xl13_mdb_mdb13_thr0_validation.zip` (notebook 07, konfigurasi `4 model, sama rata`,
  threshold 0). Disubmit atas arahan asdos (asdos menyatakan boleh disubmit walaupun skor validation tidak lebih
  tinggi dari submission sebelumnya).
- Hasil Codabench: Exact Match 0,7838; Token F1 0,8496; Score 0,8167 (submission ID 1085478, 2026-12-07 01:38).
  Sama dengan `src/evaluate.py` (EM 78,38, F1 84,96, score 81,67).
- Dibanding submission keempat (3 model, 0,8185): -0,0018. Skor terbaik di Codabench tetap submission keempat.
- Peringkat leaderboard belum dicek setelah submission ini.

## 2026-12-05 — M3 persiapan: LLM few-shot prompting (belum ada skor validation)

- Kode: `src/m3_llm_4bit.py`; notebook GPU: `notebooks/08_m3_llm_4bit.ipynb` (Colab/Kaggle, T4).
- Pendekatan: LLM instruct open-weight tanpa fine-tuning (end-to-end). Default
  `Qwen/Qwen2.5-7B-Instruct`, kuantisasi 4-bit NF4 (bitsandbytes), greedy decoding,
  `max_new_tokens` 64 (p99 panjang jawaban gold = 29 kata).
- Prompt: instruksi sistem bahasa Indonesia (salin jawaban persis dari context, atau tulis `NULL`
  jika jawaban tidak ada) + 4 contoh few-shot dari train (2 answerable, 2 unanswerable, context
  <= 80 kata, seed 42, sama untuk semua soal) sebagai pasangan pesan user/assistant.
- Penanda no-answer `NULL`: satu token di tokenizer Qwen2.5 dan tidak ada jawaban gold train yang
  diawali token itu. Penanda awal "TIDAK ADA" diganti karena token pertamanya "T" juga mengawali
  44 dari 4.555 jawaban gold train, sehingga peluang token pertama tidak murni no-answer.
- Skor no-answer: `p_noans` = peluang token `NULL` pada langkah decoding pertama;
  `diff = log((1 - p_noans) / p_noans)` lalu threshold dituning dengan fungsi M2
  (`outcome_table`, `best_threshold`, `cv_threshold`). Threshold 0 = keputusan greedy LLM.
- Post-processing (`snap_to_context`): output dipaskan ke substring persis context: cocok persis
  sejajar batas kata -> tanpa beda huruf besar-kecil -> substring yang memotong kata (~1% jawaban
  gold validation memotong kata, mis. "704km" dari "704km2") -> jendela kata dengan token F1 >= 0,5
  -> kosong.
- Cek lokal tanpa GPU (`python -m src.m3_llm_4bit check`, jawaban gold dimasukkan sebagai output LLM):

| Variasi output | EM | F1 | bukan substring |
| --- | --- | --- | --- |
| gold apa adanya | 100,00 | 100,00 | 0 |
| huruf kecil | 100,00 | 100,00 | 0 |
| berkutip + awalan "Jawaban:" | 100,00 | 100,00 | 0 |
| tanda baca dihapus | 99,55 | 99,90 | 0 |

- Smoke test alur generasi di CPU dengan `Qwen/Qwen2.5-0.5B-Instruct` (16 soal validation, hanya
  untuk mengecek kode, skornya tidak bermakna): generasi batch, `p_noans`, snap, dan lanjut-dari-file
  (8 soal yang sudah ada dilewati) berjalan.
- Bug yang ditemukan smoke test lalu diperbaiki: output "Ya" sempat dipaskan ke potongan di dalam
  kata lain; sekarang kecocokan yang sejajar batas kata diutamakan.

## 2026-12-05 — M3 uji coba di Kaggle (100 soal validation pertama) dan aturan gaya span

- Kaggle, GPU T4 (x2, `device_map="auto"`), torch 2.11.0+cu130, transformers 5.25.1, python 3.13.
  Kode diambil dari dataset Kaggle privat `shofie/pbm-mrc-m3` (src/*.py + train/validation),
  notebook `08_m3_llm_4bit.ipynb` dengan `LIMIT = 100`. Run pertama tertahan di antrean
  (status QUEUED ~35 menit walaupun kuota GPU 30 jam masih penuh); push ulang langsung RUNNING.
- Token prompt validation: median 1.118, p95 1.348, maks 2.430. Generasi 100 soal: 3,2 menit
  (batch 8), jadi seluruh validation diperkirakan ~65 menit.
- Hasil (threshold 0, n = 100, terlalu kecil untuk kesimpulan kuat): EM 49,0, F1 64,28.
  Answerable EM 36,1 / F1 61,1; unanswerable EM 69,2. Unanswerable yang tetap dijawab 12/39;
  answerable yang dikosongkan 10/61.
- Pola kesalahan answerable: kebanyakan informasinya benar tetapi batas span beda gaya dengan
  gold, mis. "Pura adalah istilah ..." (gold: "istilah ..."), "Pada tahun 1903" (gold: "1903"),
  "Bahasa Inggris" (gold: "Inggris"), atau span terlalu panjang/pendek.
- Statistik gold **train** (4.491 answerable) untuk aturan pemotongan, supaya aturan tidak
  diturunkan dari validation: tidak ada gold diawali "adalah"/"ialah"/"pada tahun"; "merupakan" 2,
  "pada" 5, "tahun" 10; 547 gold dimulai tepat setelah "adalah " di context; " ialah " tidak
  pernah ada di dalam gold, " adalah " 32 (0,7%), " merupakan " 29.
- `trim_span` (dipanggil setelah snap): ambil bagian setelah " adalah "/" ialah " pertama, lalu
  buang awalan "adalah"/"ialah"/"merupakan"/"pada tahun" dan "pada"/"tahun" sebelum angka.
  Hasil tetap substring context.
- Efek ke gold sendiri: train 41/4.491 gold ikut berubah, validation 5/1.282 (batas atas cek
  lokal turun dari 100 ke 99,75 EM). Efek ke output uji coba (100 soal yang sama):

| Post-processing | EM | F1 | score |
| --- | --- | --- | --- |
| snap saja | 49,0 | 64,28 | 56,64 |
| snap + `trim_span` | 53,0 | 65,10 | 59,05 |

- Catatan: 100 soal ini juga dipakai untuk melihat pola kesalahan, jadi angka +4 EM di atas
  sedikit optimistis; aturan sendiri diturunkan dari statistik train.

## 2026-12-05 — M3: run validation lengkap (Kaggle) dan hasil

- Run 1 (Kaggle versi 3) berhenti dengan `CUDA out of memory` setelah 400 soal tersimpan: soal
  diurutkan per potongan 200 menurut panjang prompt, dan batch terakhir potongan ketiga berisi 8 prompt
  ~2.400 token (alokasi attention 4,92 GiB di GPU T4 14,56 GiB). Uji coba 100 soal tidak memuat prompt
  sepanjang itu.
- Perbaikan di `src/m3_llm_4bit.py`: `make_batches` membatasi batch dengan `MAX_BATCH_TOKENS = 10000`
  (jumlah soal x prompt terpanjang di batch) selain `batch_size = 8`; `_generate_batch` membelah batch
  jadi dua jika tetap OOM. Notebook menyetel `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  dan melanjutkan dari `raw_validation.jsonl` yang ada di dataset input (400 soal run 1 dipakai ulang,
  jadi generasi run 1 dan run 2 sama-sama greedy dengan prompt yang sama).
- Run 2 (Kaggle versi 4): 1.603 soal sisa, selesai tanpa OOM. Hasil mentah lengkap 2.003 soal.
- Skor dihitung ulang lokal dari `raw_validation.jsonl` (sama dengan CSV yang ditulis di Kaggle):

| Konfigurasi | dijawab % | EM | F1 | EM answerable | F1 answerable | EM unanswerable |
| --- | --- | --- | --- | --- | --- | --- |
| threshold 0, tanpa trim_span | 71,34 | 55,22 | 68,68 | 49,53 | 70,56 | 65,33 |
| threshold 0, trim_span | 71,34 | 57,56 | 69,19 | 53,20 | 71,37 | 65,33 |
| threshold 12,173 (dituning), trim_span | 55,17 | 60,26 | 70,83 | 46,57 | 63,08 | 84,60 |
| CV 5-fold per passage, trim_span | 57,31 | 59,36 | 70,03 | 47,04 | 63,71 | 81,28 |

- Threshold per fold CV: 11,429; 12,173; 11,926; 4,424; 12,173.
- Cara snap (trim_span aktif): exact 1.212, kosong 587, fuzzy 124, casefold 46, exact_partial 22,
  drop 11, casefold_partial 1.
- Submission: `m3_qwen7b_4shot_thr0_validation.zip` (kosong 598 = 29,86%) dan
  `m3_qwen7b_4shot_tuned_validation.zip` (kosong 901 = 44,98%), lolos `src.make_submission`.

### Pengamatan

- `trim_span` (aturan dari train) menaikkan EM +2,34 di seluruh validation (+3,67 di answerable),
  konsisten dengan uji coba 100 soal (+4,0).
- LLM terlalu sering menjawab: pada threshold 0, 34,7% soal unanswerable tetap dijawab. Threshold
  dituning sangat tinggi (12,17 = menjawab hanya jika p_noans < ~5e-6), artinya keyakinan token pertama
  masih memisahkan sebagian soal unanswerable. EM naik +2,70 tetapi EM answerable turun 6,63.
- Perkiraan tanpa bias (CV) 59,36 / 70,03, sekitar 0,9 EM di bawah angka dituning di seluruh validation.
  Threshold fold ke-4 (4,42) jauh dari fold lain, jadi threshold belum stabil.
- M3 jauh di bawah M2 (ensemble 78,43 / 85,27) dan di atas M1 (36,25 / 38,13). F1 answerable
  (71,4 pada threshold 0) lebih dekat ke M2 daripada EM-nya: banyak jawaban LLM benar isinya tetapi beda
  batas span dengan gold.

## 2026-12-06 — Codabench Validation Phase: submission M3 (LLM, threshold dituning)

- File: `m3_qwen7b_4shot_tuned_validation.zip` (threshold 12,173 dituning di validation).
- Hasil Codabench: Score 0,6554, sama dengan `src/evaluate.py` (EM 60,26, F1 70,83, score 65,54).
  ID submission, EM/F1 per metrik di Codabench, dan peringkat belum dicatat.
- Karena threshold dipilih di validation, skor ini sedikit optimistis; perkiraan tanpa bias (CV 5-fold)
  EM 59,36, F1 70,03.

## 2026-12-06 — M1: negatif sulit dan tuning hiperparameter HGB

- Kode: `src/m1_hard.py` (`tables`, `tune`, `final`). Retriever, kandidat (top-3 kalimat), dan 22 fitur
  sama dengan M1 sebelumnya; yang diubah hanya negatif latih dan hiperparameter HGB.
- Tuning tanpa validation: passage train dibelah 80/20 dengan hash md5 context (fit 6.373 soal,
  dev 1.669 soal / 664 passage, tanpa passage bersama). Model dilatih di fit, dipilih dengan EM top-1
  soal answerable dev. Model final dilatih ulang di seluruh train; validation dinilai sekali.
- Strategi negatif: `random` = 50 negatif acak per soal (sama dengan sebelumnya); `hard` = semua
  negatif yang beririsan dengan span gold + hingga 30 negatif lain di kalimat gold + 50 acak
  (fit: 841.491 baris vs 321.784; positif sama 3.591).
- Grid HGB: learning_rate {0,05; 0,1} x max_leaf_nodes {31; 63} x max_iter {200; 500} x
  min_samples_leaf {20; 100}, plus default. `max_iter` 200 dan 500 selalu identik (early stopping
  otomatis HGB untuk data > 10.000 baris).

Dev, EM / F1 top-1 soal answerable (rentang dari 17 konfigurasi):

| Negatif | default | terbaik | rentang EM |
| --- | --- | --- | --- |
| random | 18,22 / 35,17 | 20,87 / 38,64 (lr 0,05, leaf 31, min_leaf 100) | 17,48-20,87 |
| hard | 13,88 / 29,82 | 18,01 / 34,56 (lr 0,05, leaf 63, min_leaf 100) | 13,88-18,01 |

- Reproduksi M1 lama lewat `src/m1_hard.py` (negatif acak, HGB default, seluruh train): 406.048
  baris (catatan 29 Nov: 406.003), top-1 answerable validation EM 19,27 / F1 37,71 (catatan 1 Des:
  18,95 / 34,78). Selisih karena label dan skor kini memakai normalisasi kompetisi (perubahan 3 Des).
  Pembanding di bawah memakai reproduksi ini (`outputs/predictions/m1_hgb_default_repro_validation.csv`).

Validation (2.003 soal), konfigurasi terpilih (negatif acak, lr 0,05, max_leaf_nodes 31,
min_samples_leaf 100, max_iter 500):

| Model | top-1 EM answerable | tau | EM | F1 | CV 5-fold EM / F1 |
| --- | --- | --- | --- | --- | --- |
| baseline kosong | - | - | 36,00 | 36,00 | - |
| M1 HGB default (reproduksi) | 19,27 | 0,9098 | 36,15 | 37,50 | 35,55 / 36,53 |
| M1 HGB dituning | 21,61 | 0,7071 | 37,14 | 39,49 | 37,09 / 39,44 |

- tau per fold CV: default 0,9555 / 0,9049 / 0,972 / 0,9087 / 0,9098; dituning 0,7071 / 0,7071 /
  0,7071 / 0,7065 / 0,7071 (jauh lebih stabil). Dituning: dijawab 14,18%, EM answerable 7,49,
  EM unanswerable 89,88.
- Bootstrap per passage (5.000 sampel), selisih EM M1 dituning terhadap:
  reproduksi default +1,00 [0,00; +2,00] (menang 63, kalah 43); CSV M1 lama di repo +0,90
  [-0,05; +1,86]; baseline kosong +1,15 [+0,05; +2,32] (menang 96, kalah 73).
- Submission: `submissions/m1_hgb_tuned_validation.zip` (`outputs/predictions/m1_hgb_tuned_validation.csv`),
  lolos `src.make_submission`; kosong 1.719 (85,82%).

### Pengamatan

- Negatif sulit memperburuk ranker di semua konfigurasi (EM dev terbaik 18,01 vs 20,87). Dugaan
  (belum diuji): fitur saat ini hampir sama untuk span yang beririsan (mis. "Phillips" vs "oleh
  Phillips"), jadi ratusan negatif yang mirip positif hanya menambah noise dan memperparah
  ketidakseimbangan kelas (positif 0,43% vs 1,12%). Negatif sulit butuh fitur batas span yang lebih
  tajam dulu.
- Learning rate lebih kecil (0,05) konsisten lebih baik dari 0,1 untuk negatif acak.
- Untuk pertama kali estimasi CV M1 (37,09) berada di atas baseline kosong, dan interval bootstrap
  terhadap baseline kosong tidak memuat 0, walau batas bawahnya tipis (+0,05).
- Batas utama tetap sama: 64% soal answerable masih salah di top-1, jadi model menjawab hanya 14% soal.

## 2026-12-07 — M3: LLM instruct Qwen2.5-7B, zero-shot vs few-shot (Kaggle)

- Kode: `src/m3_llm.py` (prompt, contoh few-shot, parsing, alignment ke span context, skor);
  notebook `notebooks/08_m3_llm_kaggle.ipynb`. Prediksi: `outputs/predictions/m3_validation_zero-shot.csv`,
  `outputs/predictions/m3_validation_few-shot.csv` (dan `_raw.csv` berisi keluaran mentah per soal).
- Model: `Qwen/Qwen2.5-7B-Instruct` (Apache-2.0), tanpa training. Pendekatan: LLM; arsitektur: end-to-end
  (satu model langsung dari passage + pertanyaan ke jawaban).
- Lingkungan: Kaggle, GPU Tesla T4 x2 (tensor parallel 2); Python 3.13.16, torch 2.14.0+cu130,
  transformers 5.20.2, vLLM 0.34.0 (+ `nvidia-cutlass-dsl`). `dtype = float16` karena T4 tidak mendukung
  bfloat16 (vLLM memberi peringatan cast bfloat16 -> float16). Attention backend: TRITON_ATTN
  (FlashAttention 2 butuh compute capability >= 8).
- Prompt (bahasa Indonesia, `src/m3_llm.py`): system prompt "jawab hanya berdasarkan teks"; pesan user berisi
  teks, pertanyaan, dan tiga aturan: salin potongan teks PERSIS dan sesingkat mungkin, tanpa kalimat atau
  penjelasan, tulis `TIDAK ADA` jika jawaban tidak ada di teks.
- Decoding: greedy (`temperature = 0`), `max_tokens = 96`, `max_model_len = 8192`, seed 0.
- Few-shot: 5 contoh dari train sebagai giliran chat user/assistant (3 answerable + 2 unanswerable,
  passage <= 80 kata, passage berbeda, `random.Random(0)`), ditetapkan sebelum eksperimen:
  `qa_90e8d44403e5cde69be7`, `qa_9e306be01de66e0f4294`, `qa_0f76750dad7e50318592` (answerable),
  `qa_313aad725c0feb7f5abe`, `qa_cbbe575030873b89cb66` (unanswerable).
- Alignment keluaran ke context (`align`): baris pertama, buang awalan "Jawaban:" dan kutip/markdown di tepi;
  `TIDAK ADA` -> kosong; lalu berurutan cocok persis, persis setelah tanda baca ujung dibuang, cocok tanpa
  beda huruf besar/kecil, span context dengan F1 token >= 0,5 (panjang = jumlah kata keluaran ± 2);
  selain itu kosong. Jawaban akhir selalu kosong atau substring persis context.
- Protokol: konfigurasi final dipilih di **pilot train** (300 soal acak, seed 0, passage contoh few-shot
  dikeluarkan; 173 answerable, 127 unanswerable) dengan aturan score tertinggi, seri -> zero-shot.
  Validation dijalankan sekali untuk kedua konfigurasi setelah pilihan ditetapkan.

**Pilot train (n = 300)**

| Konfigurasi | Dijawab (%) | EM | F1 | Score | EM answerable | F1 answerable | EM unanswerable |
|---|---|---|---|---|---|---|---|
| zero-shot | 54,00 | 55,00 | 65,63 | 60,32 | 39,31 | 57,75 | 76,38 |
| few-shot | 62,00 | 53,67 | 66,96 | 60,31 | 42,77 | 65,83 | 68,50 |

Konfigurasi final (aturan protokol): **zero-shot**.

**Validation (n = 2003)**

| Konfigurasi | Dijawab (%) | EM | F1 | Score | EM answerable | F1 answerable | EM unanswerable |
|---|---|---|---|---|---|---|---|
| **zero-shot (final)** | 60,36 | 50,72 | 66,22 | 58,47 | 35,57 | 59,78 | 77,67 |
| few-shot | 69,20 | 50,02 | 66,39 | 58,21 | 40,72 | 66,28 | 66,57 |

Jenis alignment (jumlah soal):

| Jenis | Pilot zero-shot | Pilot few-shot | Val zero-shot | Val few-shot |
|---|---|---|---|---|
| persis | 149 | 167 | 1109 | 1271 |
| tidak_ada | 138 | 113 | 791 | 613 |
| beda_huruf | 5 | 4 | 39 | 36 |
| tanpa_tanda_baca | 0 | 0 | 3 | 2 |
| mirip | 8 | 15 | 58 | 77 |
| gagal | 0 | 1 | 3 | 4 |

Per kata tanya (validation, zero-shot; EM, F1, dan % dijawab):

| Kata tanya | Soal | EM | F1 | Dijawab (%) |
|---|---|---|---|---|
| apa | 679 | 43,30 | 64,70 | 65,98 |
| kapan | 387 | 50,13 | 64,90 | 50,65 |
| siapa | 329 | 64,44 | 72,91 | 58,36 |
| berapa | 317 | 59,31 | 71,89 | 64,35 |
| di mana | 154 | 35,71 | 53,12 | 62,99 |
| mana | 56 | 62,50 | 70,55 | 41,07 |
| mengapa | 26 | 57,69 | 61,04 | 38,46 |
| bagaimana | 24 | 33,33 | 46,22 | 62,50 |
| lainnya | 23 | 43,48 | 61,23 | 86,96 |
| dari mana | 8 | 62,50 | 72,50 | 50,00 |

Waktu dan panjang prompt (vLLM, 2 x T4):

| | Pilot zero-shot | Pilot few-shot | Val zero-shot | Val few-shot |
|---|---|---|---|---|
| Waktu inferensi (detik) | 54 | 112 | 307 | 616 |
| Token prompt median / maks | 343 / 1.995 | 1.753 / 3.405 | 337 / 1.649 | 1.747 / 3.059 |

- `evaluate`: zero-shot EM 50,72, F1 66,22, score 58,47; few-shot EM 50,02, F1 66,39, score 58,21.
  `make_submission`: kedua ZIP OK, 2003 baris; zero-shot kosong 794 (39,64%), terisi 1209 (60,36%);
  few-shot kosong 617 (30,80%), terisi 1386 (69,20%).

### Kendala teknis

- vLLM 0.34.0 gagal saat *kernel warmup* (`ModuleNotFoundError: No module named 'cutlass'`, dari modul warmup
  model lain, MiniMax-M3); model Qwen sudah termuat (7,16 GiB per GPU). Perbaikan: pasang `nvidia-cutlass-dsl`.
- `apply_chat_template(tokenize=True)` di transformers 5 mengembalikan dict, sehingga hitungan token prompt
  pada run pertama salah (tercetak 2). Diperbaiki dengan `count_tokens` (render teks lalu tokenisasi).
  Skor tidak terpengaruh; pilot yang dijalankan ulang setelah perbaikan memberi angka skor identik.

### Pengamatan

- Terbukti: dengan greedy decoding, pilot yang dijalankan ulang setelah restart sesi memberi skor dan jenis
  alignment yang sama persis, jadi hasil M3 dapat direproduksi pada lingkungan yang sama.
- Terbukti: zero-shot dan few-shot setara pada skor utama, baik di pilot (60,32 vs 60,31) maupun validation
  (58,47 vs 58,21, selisih 0,26). Selisih ini tidak dianggap nyata; tidak ada uji signifikansi.
- Terbukti: contoh few-shot mengubah **komposisi** kesalahan secara konsisten di pilot dan validation: model
  lebih sering menjawab (validation 60,36% -> 69,20% dijawab), sehingga soal answerable membaik (EM +5,15,
  F1 +6,50) tetapi soal unanswerable memburuk (EM -11,10). Keuntungan dan kerugian ini hampir saling meniadakan.
- Terbukti: LLM hampir selalu mematuhi format salinan. Di validation zero-shot, 1109 dari 1209 jawaban terisi
  sudah persis substring; hanya 3 dari 2003 soal gagal diselaraskan. Kelemahan M3 bukan di format keluaran.
- Terbukti: selisih F1 dan EM besar (66,22 vs 50,72; pada answerable 59,78 vs 35,57). Dari 10 contoh
  pilot yang diperiksa, dua jawaban memuat kata tambahan (`tahun 1442`, `dikatakan dapat melebihi 8.5 meter`).
  Hipotesis (belum diukur di seluruh data): kesalahan utama M3 adalah jawaban terlalu panjang dibanding
  konvensi anotasi; diuji di analisis kesalahan berikutnya.
- Terbukti: "di mana" adalah kata tanya terlemah di antara kata tanya dengan >= 100 soal (EM 35,71), sama dengan
  M2 (XLM-R large "di mana" EM 62,99).
- Hipotesis (belum diuji): contoh few-shot kedua memiliki jawaban panjang (12 kata) dan dua contoh unanswerable
  saja tidak cukup mengimbangi kecenderungan menjawab; pengaruh pilihan contoh tidak dipisahkan dalam run ini.
- Posisi antar model di validation (score): M1 39,81 < M3 58,47 < M2 XLM-R large 81,25 / ensemble 81,85.
  M3 tidak memakai data latih selain 5 contoh few-shot, sedangkan M2 di-fine-tune dengan 8.042 soal, jadi
  perbandingan ini tidak setara dari sisi data latih.

### Eksperimen berikutnya (belum dijalankan)

- Analisis kesalahan M3 dengan kategori yang sama seperti M2 (terlalu panjang/pendek, salah no-answer,
  salah total), per panjang jawaban gold, dan kesepakatan dengan M2 XLM-R large.
- Prompt v2 yang menekankan jawaban inti terpendek; dibandingkan dengan v1 pada pilot train seed baru,
  lalu validation sekali.

  ## 2026-12-07 — Codabench Validation Phase: submission ke-8 (M3 Qwen2.5-7B zero-shot)

- File: `m3_validation_zero-shot.zip` (notebook 08, konfigurasi final zero-shot yang dipilih di pilot train),
  sama isinya dengan `outputs/predictions/m3_qwen7b_v1_validation_zeroshot.csv`.
- Hasil Codabench: Exact Match 0,5072; Token F1 0,6622; Score 0,5847 (submission ID 1087204, 2026-12-07).
  Sama dengan `src/evaluate.py` (EM 50,72, F1 66,22, score 58,47).
- Tujuan: konfirmasi skor resmi M3, bukan menaikkan peringkat. Skor terbaik tim tetap submission keempat (0,8185).
- Posisi saat dicek: peringkat 53 dari 67 baris leaderboard validation (leaderboard menampilkan beberapa
  submission per tim).

## 2026-12-07 — M3: analisis kesalahan Qwen2.5-7B zero-shot vs M2 XLM-R large (validation)

- Kode: `src/m2_errors.py` (dipakai apa adanya; kategori sama dengan analisis M2 2026-12-03).
- Perintah: `python -m src.m2_errors data/raw/validation.jsonl outputs/predictions/m3_qwen7b_v1_validation_zeroshot.csv
  --compare outputs/predictions/m2_large_validation_thr0.csv --examples 3`.
- Data: validation, 2003 soal (1282 answerable, 721 unanswerable). Angka M2 diambil dari entri 2026-12-03.

| Kategori | M3 (soal) | M3 (%) | M2 XLM-R large (soal) |
|---|---|---|---|
| benar | 1016 | 50,72 | 1557 |
| unanswerable dijawab | 161 | 8,04 | 38 |
| answerable dikosongkan | 234 | 11,68 | 94 |
| jawaban terlalu panjang (memuat seluruh gold) | 429 | 21,42 | 91 |
| jawaban terlalu pendek (bagian dari gold) | 48 | 2,40 | 102 |
| beririsan lain | 46 | 2,30 | 45 |
| salah total (F1 = 0) | 69 | 3,44 | 76 |

M3, answerable per panjang jawaban gold (token):

| Panjang gold | Soal | EM | F1 | Dikosongkan (%) |
|---|---|---|---|---|
| 1 | 337 | 36,50 | 48,40 | 25,52 |
| 2-3 | 496 | 45,36 | 62,57 | 18,15 |
| 4-6 | 169 | 34,91 | 64,05 | 16,57 |
| 7-10 | 96 | 26,04 | 66,43 | 9,38 |
| >10 | 184 | 13,04 | 65,73 | 11,41 |

Kesepakatan EM M3 vs M2 XLM-R large: keduanya benar 954 (47,63%); hanya M3 benar 62 (3,10%); hanya M2 benar
603 (30,10%); keduanya salah 384 (19,17%). Batas atas oracle (bukan skor nyata): EM 80,83.

Contoh (random seed 42, 3 per kategori; tidak mewakili seluruh data):

- Terlalu panjang: gold `Pempek`, prediksi `Pempek atau empek-empek`; gold `1954`, prediksi `Setelah resmi menjadi
  prajurit TNI Angkatan Udara pada tahun 1954`; gold `garis khayal ...`, prediksi `sebuah garis khayal ...`.
- Unanswerable dijawab: "Siapa suami Teungku Bakthy?" -> `Tengku Ahmad Anuek Glee`; "Apa nama bandara Inggris?" ->
  `Sultan Iskandar Muda International Airport`.
- Salah total: "Dimana Partai Nazi didirikan?", gold `Jerman`, prediksi `München`; "Kapan negara Belize berdiri?",
  gold `21 September 1981`, prediksi kalimat tentang 1964 dan 1973.

### Pengamatan

- Terbukti: kesalahan terbesar M3 adalah jawaban **terlalu panjang**, 429 soal (21,42%), hampir 5 kali M2
  (91 soal). Hipotesis di entri M3 sebelumnya terkonfirmasi. Kesalahan batas jawaban M3 secara total
  (terlalu panjang + terlalu pendek + beririsan) = 523 soal (26,11%), dibanding M2 238 soal (11,88%).
- Terbukti: arah kesalahan batas berlawanan dengan M2. M2 lebih sering terlalu pendek (102) daripada terlalu panjang
  (91), sedangkan M3 hampir selalu terlalu panjang (429 vs 48).
- Terbukti: EM M3 turun tajam seiring panjang gold (2-3 token 45,36 -> >10 token 13,04), sedangkan F1 tetap
  62-66 untuk gold >= 2 token. Pada jawaban panjang, isi jawaban biasanya benar tetapi batasnya tidak persis.
- Terbukti: M3 juga lemah pada keputusan menjawab, di kedua arah: 22,33% soal unanswerable dijawab (161/721; M2 5,27%)
  dan 18,25% soal answerable dikosongkan (234/1282; M2 7,33%). Untuk gold 1 token, 25,52% dikosongkan.
- Terbukti: M3 hampir tidak punya keunggulan yang tidak dimiliki M2. Hanya 62 soal (3,10%) benar di M3 tetapi salah
  di M2, sedangkan 603 soal sebaliknya. Ensemble M2 + M3 paling banyak menaikkan EM 3,10 poin (oracle), dan
  skor nyata hampir pasti di bawah itu.
- Hipotesis (belum diuji): sebagian jawaban terlalu panjang berasal dari perbedaan konvensi, bukan salah paham.
  Model menambahkan kata pengantar (`sebuah`, `pada tahun`, `Setelah ...`) atau alternatif (`atau empek-empek`),
  sedangkan anotasi memakai frasa inti terpendek. Beberapa "salah total" juga tampak beda granularitas
  (`München` vs `Jerman`), bukan jawaban yang tidak relevan. Jumlah kasus seperti ini belum dihitung.
- Hipotesis (belum diuji): soal unanswerable yang dijawab M3 menyebut entitas yang memang ada di passage tetapi
  untuk relasi yang berbeda, sejalan dengan dugaan M1 bahwa soal unanswerable dibuat mirip soal answerable.

### Eksperimen berikutnya (belum dijalankan)

- Prompt v2 yang meminta frasa inti terpendek (tanpa kata pengantar, tanpa alternatif). Dibandingkan dengan v1 pada
  pilot train seed baru (seed 1), lalu validation sekali untuk konfigurasi terpilih.
- Pembanding tanpa GPU: pemangkasan kata pengantar di awal jawaban (mis. `sebuah`, `pada`, `tahun`) dengan aturan
  yang daftarnya disusun dari train saja, dievaluasi pada keluaran mentah yang sudah ada.

## 2026-12-07 — M3 langkah 1: Qwen3.5-2B zero-shot dan few-shot (Kaggle)

- Kode: `src/m3_qwen35.py` (nama awal `src/m3_llm.py`; diganti 2026-12-08 supaya tidak bentrok dengan M3 Qwen2.5-7B anggota
  lain yang memakai nama yang sama); notebook `notebooks/08_m3_llm.ipynb` (Kaggle, GPU T4, transformers 5.25.1). Tidak ada training;
  `train.jsonl` hanya sumber contoh few-shot. Ringkasan di `outputs/m3/step1_*`; keluaran per soal di
  `outputs/predictions/m3_*` (tidak di-commit).
- Model: `Qwen/Qwen3.5-2B`, dimuat dengan `AutoModelForCausalLM` -> `Qwen3_5ForCausalLM` (bagian teks saja; 1,88 miliar
  parameter, VRAM 3,5 GiB setelah dimuat). fp16 lolos cek logit finite, jadi fallback fp32 tidak dipakai.
- Kernel cepat untuk Gated DeltaNet tidak tersedia (`causal_conv1d` dan `flash-linear-attention` tidak terpasang);
  transformers memakai implementasi PyTorch referensi (benar tetapi lebih lambat, menurut pesan transformers).
- Decoding: greedy, maksimal 64 token baru, batch 8 (prompt diurutkan menurut panjang, padding kiri). Uji 6 soal: keluaran
  batch sama dengan satu per satu (6/6); 0,40 detik/soal (batch) vs 0,63 (satu per satu).
- Postprocessing (ditetapkan sebelum eksperimen, docstring `src/m3_qwen35.py`): penanda `TIDAK ADA` atau kosong -> kosong;
  substring persis -> dipakai; sama jika huruf besar/kecil diabaikan -> potongan asli context (`beda_huruf`); selain itu
  rentang kata context dengan F1 token tertinggi, panjang n-2..n+2 kata (`mirip`, jika F1 >= 0,5) atau kosong (`dibuang`).
- Prompt (ditetapkan sebelum melihat hasil): `zs` tanpa contoh; `fs2` = 1 contoh berjawaban + 1 tanpa jawaban;
  `fs3` = 2 berjawaban + 1 tanpa jawaban. Contoh dari train dengan seed 0, context <= 600 karakter
  (`qa_6e9c8bd6921f0c42bc05`, `qa_963e6cf137de94f90fb0`, `qa_23067d2f40da49498c67`). Panjang prompt (token) median/maks:
  zs 213/1.212, fs2 390/1.389, fs3 529/1.528.
- Aturan pilih (ditetapkan sebelumnya): score tertinggi di 300 soal validation acak (`sample_ids(2003, 300, seed=0)`), seri: EM.

Pemilihan prompt (300 soal validation; detik/soal = waktu generasi total / jumlah soal dengan batch 8):

| Prompt | EM | F1 | Score | EM answerable | F1 answerable | EM unanswerable | Dijawab (%) | Bukan substring persis (%) | Detik/soal |
|---|---|---|---|---|---|---|---|---|---|
| zs | 51,00 | 60,50 | 55,75 | 61,03 | 75,64 | 32,38 | 87,67 | 5,00 | 0,23 |
| **fs2 (terpilih)** | 55,00 | 64,54 | 59,77 | 54,36 | 69,03 | 56,19 | 76,33 | 3,33 | 0,30 |
| fs3 | 53,00 | 64,36 | 58,68 | 52,82 | 70,30 | 53,33 | 79,00 | 3,00 | 0,33 |

Jenis keluaran (% dari 300): zs kosong 12,00 / persis 83,00 / beda_huruf 2,00 / mirip 2,67 / dibuang 0,33; fs2 23,67 / 73,00 /
1,67 / 1,67 / 0,00; fs3 21,00 / 76,00 / 2,00 / 1,00 / 0,00.

Prompt `fs2` di seluruh validation (n = 2003; 604 detik generasi):

| Konfigurasi | EM | F1 | Score | EM answerable | F1 answerable | EM unanswerable | Dijawab (%) | Bukan substring persis (%) | Detik/soal |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-2B fs2, greedy | 51,87 | 64,37 | 58,12 | 50,70 | 70,24 | 53,95 | 77,23 | 5,04 | 0,30 |

- Jenis keluaran: kosong 22,32%, persis 72,64%, beda_huruf 1,80%, mirip 2,80%, dibuang 0,45%.
- `src.evaluate` pada `m3_validation_fs2.csv`: EM 51,87, F1 64,37, score 58,12 (sama dengan ringkasan); semua jawaban
  kosong atau substring persis context (assert lolos).

### Pengamatan

- Terbukti pada data ini: Qwen3.5-2B tanpa fine-tuning (58,12) jauh di atas M1 final (39,81) dan jawaban kosong (36,00),
  tetapi jauh di bawah M2 (ensemble 81,85; XLM-R large 81,25). Setara dengan XLM-R base zero-shot SQuAD 2.0 (58,91).
- Kelemahan terbesar adalah no-answer: model menjawab 77,23% soal padahal 36% soal unanswerable; EM unanswerable 53,95
  (M2 XLM-R large: 94,73). Di uji 6 soal, 4 dari 5 soal unanswerable dijawab dengan potongan context yang tampak masuk akal.
- Contoh few-shot menggeser model ke arah mengosongkan: dibanding zs, fs2 menaikkan EM unanswerable (32,38 -> 56,19) dan
  menurunkan EM answerable (61,03 -> 54,36) di subset yang sama.
- Selisih fs2 vs fs3 (1,09 score) berasal dari 300 soal (1 soal = 0,33 poin EM); belum bisa dianggap nyata. fs2 dipilih
  sesuai aturan, bukan karena terbukti lebih baik dari fs3.
- F1 answerable (70,24) jauh di atas EM answerable (50,70): banyak jawaban beririsan dengan gold tetapi batasnya berbeda.
  Contoh keluaran `beda_huruf` menunjukkan model kadang menyalin satu kalimat penuh. Hipotesis (belum dihitung): jawaban
  model cenderung lebih panjang dari gold.
- Postprocessing hanya mengubah 5,04% keluaran (beda_huruf + mirip + dibuang); 94,96% keluaran sudah substring persis atau
  penanda kosong. Contoh `mirip`: model menambah kata yang tidak ada di context ("Alkitab Kristen" -> "Alkitab") atau
  mengganti kata ("tidak memiliki" -> "tidak ada").
- Skor subset fs2 (59,77) dan seluruh validation (58,12) berbeda 1,65 poin; subset 300 soal cukup untuk memilih prompt
  tetapi bukan estimasi skor akhir.
- Kecepatan 0,30 detik/soal dengan batch 8 walaupun memakai jalur PyTorch referensi; seluruh validation sekitar 10 menit.

### Eksperimen berikutnya (langkah 2)

- Decoding pada subset 300 yang sama dengan prompt fs2: greedy vs beam search; constrained decoding (hanya potongan context
  atau `TIDAK ADA`); keputusan no-answer dari selisih log-prob jawaban terbaik vs `TIDAK ADA` dengan threshold dipilih lewat
  CV 5-fold per passage. Dugaan: threshold no-answer memberi kenaikan terbesar karena EM unanswerable paling rendah.

## 2026-12-08 — M3 langkah 2: strategi decoding Qwen3.5-2B (Kaggle)

- Notebook `notebooks/09_m3_decoding.ipynb` (Kaggle, GPU T4; Python 3.13.16, torch 2.11.0+cu130, transformers 5.25.1);
  kode `src/m3_qwen35.py`. Tanpa training. Prompt `fs2` dan subset 300 soal sama dengan langkah 1; fp16, batch 8, maksimal
  64 token baru. Ringkasan di `outputs/m3/step2_*`; keluaran per soal di `outputs/predictions/m3_step2_*` (tidak di-commit).
- Konfigurasi dan aturan pilih ditetapkan sebelum melihat hasil:
  - `greedy`: greedy bebas (= langkah 1);
  - `beam4`: beam search 4 berkas, bebas (`length_penalty` bawaan 1,0);
  - `cons_greedy` / `cons_beam4`: constrained decoding (`prefix_allowed_tokens_fn` + trie token): keluaran hanya boleh potongan
    context yang dimulai di awal kata (kata = `word_tokens`, sama dengan kandidat M1) dan berakhir di batas kata, atau `TIDAK ADA`;
  - `logprob`: span terbaik dari constrained greedy **tanpa** penanda, lalu diff = log p(span + EOS) − log p(`TIDAK ADA` + EOS)
    (jumlah log-prob token, teacher forcing); jawab jika diff > threshold. Threshold dengan fungsi M2 (`best_threshold`,
    `cv_threshold`, GroupKFold 5 per passage).
  - Pilih score tertinggi di subset; untuk `logprob` dipakai angka CV, bukan threshold yang dituning; seri: lebih cepat.
- Cek sebelum dijalankan (lokal, tokenizer Qwen3.5): 15.000 jalan acak di trie 300 soal semuanya substring persis context atau
  penanda; 191 dari 195 jawaban gold answerable di subset dapat dicapai lewat trie (sisanya gold yang mulai/berakhir di tengah
  kata, mis. "alah sebuah mesin ...", atau "1560" di "1519-1560)").
- Uji cepat 8 soal (notebook): beam search berjalan pada model hybrid; keluaran constrained semuanya substring persis atau
  penanda; log-prob `generate` vs `sequence_logprobs` −1,235 / −0,616 vs −1,236 / −0,610; padding kanan batch 8 vs satu per
  satu selisih maksimal 0,020 (fp16). Penanda `TIDAK ADA` = 4 token (`T`, `ID`, `AK`, ` ADA`).

Subset 300 soal (detik/soal = generasi + penilaian log-prob, batch 8):

| Konfigurasi | EM | F1 | Score | EM answerable | EM unanswerable | Dijawab (%) | Bukan substring persis (%) | Detik/soal | Threshold |
|---|---|---|---|---|---|---|---|---|---|
| greedy | 55,00 | 64,54 | 59,77 | 54,36 | 56,19 | 76,33 | 3,33 | 0,29 | - |
| beam4 | 49,67 | 60,61 | 55,14 | 49,74 | 49,52 | 79,67 | 3,00 | 1,19 | - |
| cons_greedy | 54,67 | 64,15 | 59,41 | 53,85 | 56,19 | 76,00 | 0,00 | 0,63 | - |
| cons_beam4 | 0,00 | 12,28 | 6,14 | 0,00 | 0,00 | 100,00 | 0,00 | 1,24 | - |
| logprob, threshold 0 | 55,67 | 64,72 | 60,19 | 53,85 | 59,05 | 73,00 | 0,00 | 0,89 | 0 |
| logprob, threshold dituning (optimistis) | 59,67 | 67,91 | 63,79 | 49,74 | 78,10 | 58,67 | 0,00 | 0,89 | 2,6087 |
| **logprob, CV 5-fold per passage (terpilih)** | 58,00 | 65,79 | **61,89** | 48,21 | 76,19 | 58,00 | 0,00 | 0,89 | per fold 4,371; 2,609; 4,371; 1,955; 2,609 |

- `greedy` mereproduksi langkah 1 (score 59,77).
- AUC diff (answerable vs unanswerable, subset): 0,852. Rata-rata diff: answerable 5,68 (median 6,74), unanswerable −2,73
  (median −1,36).

Seluruh validation, `logprob` (n = 2003; generasi constrained 1.196 detik + penilaian log-prob):

| Konfigurasi | EM | F1 | Score | EM answerable | F1 answerable | EM unanswerable | Dijawab (%) | Detik/soal | Threshold |
|---|---|---|---|---|---|---|---|---|---|
| logprob, threshold 0 | 52,67 | 64,08 | 58,37 | 49,14 | 66,96 | 58,95 | 72,74 | 0,89 | 0 |
| logprob, threshold dituning (optimistis) | 58,56 | 67,75 | 63,16 | 43,68 | 58,04 | 85,02 | 52,42 | 0,89 | 3,9196 |
| **logprob, CV 5-fold per passage** | 58,31 | 67,48 | **62,90** | 42,98 | 57,30 | 85,58 | 51,57 | 0,89 | per fold |

- Semua jawaban substring persis context atau kosong (bukan substring 0%; assert lolos).
- `evaluate` pada file prediksi: threshold 0 EM 52,67, F1 64,08, score 58,37 (sama). Threshold dituning: EM 58,51, F1 67,70,
  score 63,11, selisih 1 soal dari ringkasan (58,56 / 67,75 / 63,16). Penyebab: notebook membulatkan threshold ke 4 desimal
  (3,9196) sebelum menulis file prediksi, sedangkan ringkasan memakai threshold tanpa pembulatan. Diperbaiki setelah run ini
  (`notebooks/09_m3_decoding.ipynb` menyimpan threshold tanpa pembulatan); angka ringkasan di atas yang dipakai.

### Pengamatan

- Terbukti pada data ini: keputusan no-answer berbasis log-prob adalah satu-satunya strategi decoding yang menaikkan skor.
  Di seluruh validation, CV 62,90 vs greedy langkah 1 58,12 (+4,78); kenaikan berasal dari soal unanswerable
  (53,95 → 85,58), dengan EM answerable turun (50,70 → 42,98) karena lebih banyak soal dikosongkan.
- Selisih log-prob membedakan answerable dari unanswerable jauh lebih baik dari M1 (AUC 0,852 di subset vs 0,740 untuk
  classifier M1 di validation; beda data, hanya sebagai gambaran).
- Threshold terbaik positif (CV 1,96-4,37; seluruh validation 3,92): pada threshold 0 model masih memilih span untuk sebagian
  besar soal unanswerable. Dengan threshold 0, `logprob` setara greedy (58,37 vs 58,12).
- Constrained decoding saja tidak menaikkan skor (59,41 vs 59,77, beda sekitar 1 soal): postprocessing langkah 1 sudah
  memetakan hampir semua keluaran yang bukan substring. Nilainya ada pada jaminan substring dan sebagai cara mencari span
  terbaik untuk `logprob`.
- Beam search bebas lebih buruk dari greedy (55,14 vs 59,77): pada uji cepat jawaban beam lebih panjang (contoh "40 tahun 6
  bulan dan 8 hari" vs greedy "40 tahun 6 bulan"), dan EM unanswerable turun (49,52).
- `cons_beam4` gagal (score 6,14; EM 0, semua soal dijawab, tidak pernah memilih penanda). Dicek dari keluaran per soal:
  jawaban sangat panjang (median 35 kata, rata-rata 32,0; 67,3% jawaban >= 30 kata, yaitu terpotong batas 64 token), contoh
  "40 tahun 6 bulan dan 8 hari ketika ayat pertama sekaligus pengangkatannya ...". Pembanding (jawaban tidak kosong):
  greedy median 2 / rata-rata 4,3 kata; cons_greedy 2 / 4,2; beam4 3 / 7,5 (4,3% >= 30 kata); logprob 2 / 4,8.
  Hipotesis penyebab (belum diuji, mis. dengan `length_penalty` 0): skor beam = rata-rata log-prob per token
  (`length_penalty` 1,0), dan menyalin context token demi token hampir tanpa biaya, sehingga berkas terpanjang selalu menang.
  Beam bebas memperlihatkan kecenderungan yang sama dalam bentuk lebih ringan.
- Biaya: `logprob` 0,89 detik/soal, sekitar 3 kali greedy (0,29), karena constrained decoding memakai fungsi Python per langkah
  dan ada satu forward pass tambahan per soal. Beam 4 sekitar 4 kali greedy.
- Pembanding dalam tim (M3 Qwen2.5-7B-Instruct 4-bit, 4-shot, threshold dari peluang token `NULL` pertama; dicatat anggota lain):
  dituning 65,54, CV EM 59,36 / F1 70,03. Qwen3.5-2B `logprob` CV 62,90 dengan model lebih kecil (2B vs 7B), fp16, tanpa
  aturan pemotongan jawaban. Prompt, contoh few-shot, dan postprocessing berbeda, jadi ini bukan perbandingan terkontrol.

### Eksperimen berikutnya (langkah 3)

- LoRA pada Qwen3.5-2B dengan `train.jsonl` saja, dievaluasi dengan decoding terpilih (`logprob`, threshold lewat CV per passage)
  dan greedy sebagai pembanding.

## 2026-12-12 — M1 Fase 1: validitas CV dan analisis soal vs passage (protokol, ditulis sebelum eksperimen dijalankan)

Bagian ini hanya berisi verifikasi baseline dari file hasil yang sudah ada, pengamatan dari catatan lama, dan protokol.
Belum ada angka hasil baru. Perubahan protokol setelah eksperimen berjalan dicatat sebagai revisi bertanggal.
Kode: `src/m1_diag.py`, `src/paired_bootstrap.py` (modul baru; kode M1 lama tidak diubah). Notebook:
`notebooks/02o_m1_cv_validity_probe.ipynb` (langkah 1 dan 2; dijalankan lokal). Langkah 3-5 dikerjakan di notebook 02p setelah
hasil 02o (langkah 3 bergantung pada langkah 2). Keluaran: `outputs/m1_cvcheck/` (nama baru; tidak ada file lama yang ditimpa).

### Verifikasi baseline dari file asli (tanpa menjalankan ulang)

Sumber: `outputs/m1_ablation/validation_final.csv`, `noans_results.csv`, dan catatan E7-E9 di atas.

| besaran | nilai tercatat |
|---|---|
| validation: final 26 + classifier D | EM 38,54; F1 41,07; score **39,81**; AUC 0,740 |
| validation: baseline 22 + classifier D | score 39,71; AUC 0,741 |
| validation: jawaban kosong semua soal | 36,00 |
| CV train: EM top-1 answerable, baseline 22 / final 26 (seed 0 / 1 / 2) | 18,88 / 19,80 / 19,53 dan 25,96 / 25,90 / 25,01 |
| CV train: score classifier D, baseline 22 / final 26 (seed 0) | 46,40 dan 46,85; AUC 0,741 / 0,742 (rata-rata 3 seed) |
| CV train: jawaban kosong semua soal | 44,16 |
| validation: EM top-1 answerable (tanpa keputusan no-answer), baseline 22 / final 26 | 19,03 dan 22,54 |

AUC 0,742 pada permintaan adalah AUC CV train classifier D (final 26); AUC di validation 0,740. Score pembanding validation 39,81
cocok dengan file hasil. Tidak ada perbedaan antara permintaan dan file asli.

### Pengamatan dari catatan lama (bukan hasil baru)

1. **CV E0-E9 sudah GroupKFold per passage**: `m1_cv.fold_assignments` (grup = string `context`) untuk ranker, dan CV bersarang
   `classifier_cv` juga `GroupKFold` per passage. Kebocoran "passage yang sama di fold latih dan uji" tidak terjadi pada angka E0-E9.
2. **25,96 dan angka validation tidak sejenis jika dibandingkan dengan EM keseluruhan.** 25,96 = EM top-1 pada soal answerable di
   CV train; pembanding sejenis di validation = 22,54 (bukan EM 38,54, yang memasukkan 36% soal unanswerable). Selisihnya 3,42.
3. **Kesenjangan hanya muncul pada ranker 26 fitur**: baseline 22 fitur CV 18,88 vs validation 19,03 (selisih -0,15), sedangkan
   kenaikan oleh 4 fitur kapitalisasi +7,08 di CV vs +3,51 di validation (selisih dihitung dari angka tercatat).
4. **Classifier no-answer tidak menunjukkan kenaikan semu**: kenaikan atas jawaban kosong +2,69 di CV (46,85 - 44,16) vs +3,81
   di validation (39,81 - 36,00); AUC 0,742 vs 0,740.

HIPOTESIS penyebab kesenjangan ranker 26 fitur (belum diuji): H1 seleksi fitur dilakukan di CV yang sama (sudah dicatat di E7
sebagai optimisme); H2 kebocoran lewat passage berbeda dari artikel yang sama (data tidak punya id artikel); H3 pergeseran
distribusi train-validation. Langkah 1 menguji H2 (dan sekaligus mengukur seberapa besar kebocoran jika grup per passage
dilepas). H1 dan H3 tidak diuji langkah ini.

### Langkah 1: validitas CV (notebook 02o, bagian 1-4)

Skema fold (5 fold, semua tetap `GroupKFold` kecuali `per_soal`):

| skema | definisi | fungsi |
|---|---|---|
| `per_soal` | `KFold` acak per soal (seed 0); passage yang sama bisa di fold latih dan uji | pembanding atas (bocor sengaja) |
| `per_passage` | grup = passage (skema E0-E9) | pembanding |
| `per_klaster` | grup = klaster passage: dua passage terhubung jika cosine TF-IDF kata (IDF dari passage train) >= **0,3**; klaster = komponen terhubung | pendekatan "artikel sama" |

Ambang 0,3 ditetapkan sebelum eksperimen (0,2 dan 0,5 hanya dilaporkan sebagai sensitivitas: jumlah klaster dan ukuran terbesar).

Yang diukur:

- Ranker: EM top-1 answerable (OOF) untuk baseline 22 dan final 26, seed sampling negatif 0, 1, 2 (HGB default; resep E0).
- Classifier no-answer D (hiperparameter E8; tau lewat CV bersarang dengan grup sesuai skema) dan threshold saja: score, AUC.
- Kedekatan data uji ke data latih: untuk tiap soal, cosine maksimum passage-nya ke passage di fold latih; pembanding: cosine
  maksimum tiap passage validation ke seluruh passage train. Dilaporkan median, p90, dan porsi >= 0,2 / 0,3 / 0,5.
- Selisih `per_soal` dan `per_klaster` terhadap `per_passage` per seed: paired bootstrap 1000x (resample soal), interval 95%.
  Noise untuk verdict: ranker 0,91 poin EM (E0); no-answer 0,25 poin score (rentang tiga seed classifier D final 26 di E8).
  "Tidak terbukti" jika |selisih| <= noise atau interval memuat 0.
- Reproduksi: `per_passage` seed 0 harus memberi EM 18,88 dan 25,96 serta score classifier D 46,40 dan 46,85 (assert di notebook).

Aturan baca dan keputusan (ditetapkan sekarang):

- `per_soal` lebih tinggi dari `per_passage` melewati noise dan interval > 0 -> kebocoran lewat passage memang menaikkan CV
  (artinya pengelompokan per passage perlu dan sudah dipakai); bukan bukti bahwa E0-E9 bocor.
- `per_klaster` lebih rendah dari `per_passage` melewati noise dan interval < 0 di mayoritas putaran -> ada kebocoran lewat passage
  mirip (H2 terdukung); skema `per_klaster` dipakai untuk eksperimen M1 berikutnya. Jika tidak terdukung, `per_passage`
  dipertahankan supaya sebanding dengan E0-E9.
- Median kedekatan `per_passage` dibanding validation: jika kedekatan fold uji ke fold latih (porsi >= 0,3) lebih tinggi dari
  validation ke train, CV lebih mudah daripada validation (mendukung H2); jika tidak, tidak mendukung.
- Tidak ada penyetelan di validation: tau berasal dari train (CV), validation hanya dibaca untuk kedekatan passage dan di langkah 2.

Perkiraan waktu notebook 02o: sekitar 20-25 menit (18 putaran ranker sekitar 30 detik, classifier 8-16 detik per putaran, memuat
fitur beberapa menit; dari waktu 02m). Di bawah 1 jam.

### Langkah 2: analisis soal vs passage (notebook 02o, bagian 5-8)

Definisi (ditetapkan sekarang; `src/m1_diag.py`):

- **Tebakan bahasa** teks: `en` jika jumlah kata fungsi Inggris > Indonesia dan >= 2; `id` jika kata fungsi Indonesia >= Inggris
  dan >= 1; selain itu `unk`. Ini heuristik daftar kata fungsi buatan sendiri, bukan detektor bahasa; soal pendek (median 5 kata)
  sering `unk`. `beda_bahasa` = tepat satu dari soal/passage bertebakan `en`, atau soal/passage > 30% huruf non-Latin.
- **overlap** = porsi kata isi soal (kata tanya dibuang) yang ada di passage (= 1 - `q_miss_frac`). "Hampir tidak ada kata
  sama" = overlap <= 0,2; overlap = 0 dilaporkan terpisah.
- **zero_score** = skor TF-IDF kalimat teratas = 0. Kata soal yang tidak ada di kosakata train tidak dihitung, jadi soal dengan
  semua kata OOV juga zero_score. Saat semua skor 0, retriever mengurutkan kalimat menurut posisi (urutan stabil).

Yang dilaporkan: jumlah dan persen per split dan label untuk beda_bahasa, overlap <= 0,2, overlap = 0, zero_score; tebakan bahasa
soal x passage; untuk soal answerable, persen kalimat gold di top-1 dan top-3 pada zero_score vs lainnya; contoh nyata (5 per
kategori, diambil acak seed 0 dari train, bukan dipilih).

**HIPOTESIS langkah 5** (diuji di bagian 8 notebook 02o dengan jawaban yang sudah ada): TF-IDF tidak dapat mencocokkan soal dan
passage lintas bahasa/ejaan, sedangkan model multibahasa (XLM-R) dapat. Uji: pada validation, per soal EM M2 (XLM-R large, thr 0)
minus EM M1 final; selisih rata-rata di kelompok bertanda (`beda_bahasa`, `overlap_rendah`, `zero_score`) dikurangi di soal tidak
bertanda, per label, dengan bootstrap. Hipotesis hanya dianggap didukung jika kelompok >= 30 soal dan interval selisih-ganda tidak
memuat 0. Jika kelompok `beda_bahasa` hampir kosong, hipotesis lintas bahasa tidak punya cukup kasus untuk diuji dan dicatat
begitu.

### Catatan untuk langkah 3-5 (dirinci di notebook 02p setelah hasil 02o)

Beberapa fitur yang diminta sudah ada di 14 fitur level soal E8, sehingga bukan fitur baru: similarity maksimum soal ke kalimat
= `sent_tfidf` (TF-IDF kalimat teratas); selisih top-1 dan top-2 = `sent_gap`; porsi kata soal yang ada di passage = 1 -
`q_miss_frac` (juga `overlap_top`, `overlap_max`). Yang benar-benar baru dan akan diuji: kemiripan n-gram karakter (3-5)
soal-kalimat beserta selisih top-1/top-2 (tidak terpengaruh ejaan dan imbuhan), cosine soal-seluruh passage, porsi kata soal yang
di luar kosakata train, dan penanda beda bahasa jika langkah 2 menunjukkan ada kasusnya. Pembanding: (i) aturan "similarity < t"
dengan t dipilih di train; (ii) classifier D 14 fitur; (iii) classifier D + fitur baru. Metrik: AUC (acuan 0,742 CV train dan
0,740 validation) dan score validation (acuan 39,81), tau dari train (jadi tidak ada penyetelan di validation), beberapa seed,
paired bootstrap terhadap 39,81.

### Hasil langkah 1-2 (notebook 02o, dijalankan lokal 2026-12-12; keluaran `outputs/m1_cvcheck/`)

Reproduksi: assert `per_passage` seed 0 lolos (EM top-1 answerable 18,88 dan 25,96; score classifier D 46,40 dan 46,85).
Total 18 putaran CV sekitar 8,2 menit.

**Cacat pada 02o (ditemukan saat membaca hasil).** Vektor EM per soal untuk bootstrap disimpan sebagai 0/1 (pecahan), padahal
label kolom "(poin)" dan noise 0,91 memakai skala persen. Akibatnya kolom "EM top-1 answerable" di `cv_schemes_bootstrap.csv`
100x terlalu kecil (mis. per_soal vs per_passage seed 0 baseline 22 tertulis +0,01, padahal selisih nyata 20,00 - 18,88 = +1,12)
dan semua verdict EM di file itu **tidak sah**. Verdict score classifier D tidak terpengaruh (vektor score sudah dalam persen;
selisih bootstrap cocok dengan selisih rata-rata di `cv_schemes_summary.csv`). Perbaikan: notebook
`notebooks/02o2_m1_cv_bootstrap_koreksi.ipynb` (bagian 1-4 02o dengan `em_vec = 100 * em_a[~imp]`, keluaran
`outputs/m1_cvcheck_r2/`, file 02o tidak ditimpa). Verdict EM di bawah sementara dibaca dari rata-rata per seed di
`cv_schemes_summary.csv` dan harus diganti oleh hasil 02o2.

**Kedekatan data uji ke data latih** (cosine TF-IDF passage maksimum; `leak_similarity.csv`):

| skema | median | p90 | >= 0,2 | >= 0,3 | >= 0,5 |
|---|---|---|---|---|---|
| per_soal | 1,000 | 1,000 | 90,8% | 85,3% | 82,9% |
| per_passage | 0,197 | 0,343 | 48,9% | 17,5% | 1,0% |
| per_klaster (theta 0,3) | 0,186 | 0,269 | 42,7% | 0,0% | 0,0% |
| validation -> seluruh train | 0,232 | 0,383 | 65,5% | 27,6% | 2,2% |

Klaster passage (`cluster_info.csv`; 3271 passage unik): theta 0,2 -> 1894 klaster, 50,2% passage di klaster > 1, terbesar 638
(rantai terlalu longgar); theta 0,3 -> 2891 klaster, 17,7%, terbesar 46; theta 0,5 -> 3238 klaster, 2,0%, terbesar 3.

**Perbandingan skema (rata-rata 3 seed; `cv_schemes_summary.csv`)**:

| skema | EM top-1 ans baseline 22 | EM top-1 ans final 26 | score cls D (22 / 26) | AUC cls D (22 / 26) | threshold saja |
|---|---|---|---|---|---|
| per_soal | 20,07 | 26,29 | 46,51 / 47,05 | 0,739 / 0,739 | 44,19 / 44,16 |
| per_passage | 19,40 | 25,62 | 46,47 / 46,91 | 0,741 / 0,742 | 43,96 / 44,16 |
| per_klaster | 19,46 | 24,76 | 46,47 / 47,04 | 0,741 / 0,741 | 44,11 / 44,12 |

Selisih terhadap `per_passage` (rata-rata 3 seed; selisih per seed dalam kurung):

| pembanding | ranker | selisih EM top-1 | noise | catatan |
|---|---|---|---|---|
| per_soal | baseline 22 | +0,67 (+1,12; +0,71; +0,18) | 0,91 | di bawah noise rata-rata; seed 0 di atas |
| per_soal | final 26 | +0,67 (+0,29; +0,98; +0,73) | 0,91 | di bawah noise rata-rata; seed 1 di atas |
| per_klaster | baseline 22 | +0,06 (-0,22; -0,21; +0,60) | 0,91 | tidak ada selisih |
| per_klaster | final 26 | -0,86 (-1,02; -1,14; -0,43) | 0,91 | arah sama di 3 seed, besar mendekati noise; **tunggu 02o2** |

Untuk score classifier D, 12 paired bootstrap (valid) semuanya "tidak terbukti berbeda": selisih terhadap `per_passage` antara
-0,14 dan +0,27 (noise 0,25), semua interval memuat 0 (mis. per_klaster final 26 seed 1: +0,27 [-0,07; +0,62]). Skema fold
tidak mengubah score maupun AUC classifier no-answer.

Kesenjangan CV-validation ranker (EM top-1 answerable, rata-rata 3 seed vs validation 19,03 / 22,54):

| ranker | per_passage | per_klaster | validation | CV - validation (per_passage) | (per_klaster) |
|---|---|---|---|---|---|
| baseline 22 | 19,40 | 19,46 | 19,03 | +0,37 | +0,43 |
| final 26 | 25,62 | 24,76 | 22,54 | +3,08 | +2,22 |

Kenaikan classifier D atas jawaban kosong: CV per_passage +2,32 (baseline 22) dan +2,76 (final 26), validation +3,71 dan +3,81;
AUC CV 0,741 / 0,742, validation 0,741 / 0,740.

**Pembacaan terhadap aturan yang ditetapkan sebelumnya:**

1. `per_soal` (bocor sengaja) hanya +0,67 EM di atas `per_passage` untuk kedua ranker dan tidak mengubah classifier D. Kebocoran
   lewat passage yang sama menaikkan CV ranker paling banyak sekitar 0,7 poin; pengelompokan per passage tetap benar dipakai,
   tetapi dampak lepasnya tidak besar. Verdict resmi menunggu 02o2.
2. **H2 (kebocoran lewat passage berbeda dari artikel yang sama) tidak terdukung oleh ukuran kedekatan**: validation justru lebih
   dekat ke train (porsi >= 0,3: 27,6%; median 0,232) daripada fold uji `per_passage` ke fold latih (17,5%; 0,197). Jadi
   CV `per_passage` bukan lebih mudah daripada validation menurut kemiripan passage. Pada ranker final 26, `per_klaster` memang
   turun 0,86 (tiga seed searah), tetapi (a) besarnya di bawah noise 0,91, dan (b) bila nyata pun hanya menjelaskan sekitar 28% dari
   kesenjangan 3,08 (0,86 / 3,08). HIPOTESIS: sisa kesenjangan berasal dari H1 (seleksi 4 fitur kapitalisasi di CV yang sama) dan
   atau H3 (pergeseran distribusi); keduanya tidak diuji di sini.
3. Keputusan skema: `per_passage` dipertahankan untuk semua eksperimen M1 berikutnya (sebanding dengan E0-E9). Syarat pindah ke
   `per_klaster` (interval < 0 di mayoritas putaran setelah koreksi satuan) dinilai ulang dari 02o2; sampai itu, belum pindah.
4. Classifier no-answer D tidak menunjukkan optimisme CV: selisih antar skema <= 0,14 poin score, AUC 0,739-0,742. Kenaikan di
   validation (+3,81) justru lebih besar daripada di CV (+2,76).
5. Skor `threshold saja` (s1) = 44,16 sama dengan jawaban kosong (44,16) di `per_passage`; AUC s1 sendirian 0,57. Jadi aturan
   sederhana "similarity < t" sudah diperkirakan tidak lebih baik daripada menjawab kosong (diuji resmi di langkah 4).

**Analisis soal vs passage** (`probe_summary.csv`, `retrieval_no_match.csv`; heuristik bahasa dari daftar kata fungsi, bukan
detektor bahasa):

| split | label | soal | beda_bahasa | overlap = 0 | overlap <= 0,2 | zero_score |
|---|---|---|---|---|---|---|
| train | answerable | 4491 | 18 (0,40%) | 94 | 190 (4,23%) | 84 (1,87%) |
| train | unanswerable | 3551 | 10 (0,28%) | 180 | 316 (8,90%) | 143 (4,03%) |
| validation | answerable | 1282 | 6 (0,47%) | 32 | 61 (4,76%) | 73 (5,69%) |
| validation | unanswerable | 721 | 3 (0,42%) | 47 | 68 (9,43%) | 57 (7,91%) |

Median overlap: answerable 0,667, unanswerable 0,500 (train dan validation sama). Tebakan bahasa di train (8042 soal): passage
bertebakan `en` hanya 4 soal, soal bertebakan `en` 24 soal, soal `unk` 1053 (soal pendek); sisanya soal dan passage `id`.

Pengamatan:

- **Ketidakcocokan bahasa praktis tidak ada**: 28 soal di train (0,35%) dan 9 di validation (0,45%). Contoh nyata yang muncul
  adalah judul berbahasa Inggris dalam soal Indonesia ("The Fast and the Furious", "Avatar: The Legend of Aang") dan sisa templat
  wiki berbahasa Inggris dalam passage ("All {{zh-xx}} templates have been merged ..."). Bukan soal Inggris pada passage Indonesia.
  Fitur penanda beda bahasa di langkah 3 hanya akan aktif pada 28 soal train: **tidak diuji** (terlalu kecil untuk dilatih).
- **Soal unanswerable dengan sedikit kata sama lebih sering daripada answerable** (overlap <= 0,2: 8,9% vs 4,2% di train; 9,4%
  vs 4,8% di validation; zero_score 4,0% vs 1,9% di train), tetapi tetap minoritas: 316 dari 3551 unanswerable train (8,9%). Contoh
  acak (seed 0): "Berapa jumlah cabang dalam klan Miranda?" dengan passage tentang klan Minamoto (21 percabangan) - pertanyaan
  tentang entitas lain yang namanya mirip; "Siapa suami George Anthony dieer née Monroe?" dengan passage tentang tokoh lain.
  Artinya sebagian soal unanswerable dibuat dengan mengganti entitas, bukan dengan topik berbeda.
- **Saat tidak ada kalimat yang cocok (zero_score), retrieval tidak gagal**: untuk soal answerable, kalimat gold ada di top-1
  pada 66,7% (train, 84 soal) dan 72,6% (validation, 73 soal), lebih tinggi daripada soal dengan skor > 0 (50,8% dan 54,2%); di
  top-3 95,2% dan 89,0% (semua answerable: 88,9% dan 89,4%). HIPOTESIS (belum diuji): saat semua skor 0, urutan jatuh ke posisi,
  dan jawaban sering di kalimat pertama (definisi); passage zero_score juga lebih pendek (median 3-4 kalimat), jadi top-3 sudah
  mencakup hampir seluruhnya. Contoh zero_score: "Apa itu stalakmit?" (ejaan soal "stalakmit" vs "Stalagmit" di passage).
- Contoh `zero_score` di atas menunjukkan jenis ketidakcocokan yang nyata: **ejaan/imbuhan**, bukan bahasa.

**Hipotesis langkah 5 (TF-IDF tidak bisa mencocokkan lintas bahasa, XLM-R bisa), uji pada validation** (`m1_vs_m2_flagged.csv`;
M1 = `m1_validation_final.csv`, M2 = `m2_large_validation_thr0.csv`; selisih (M2 - M1) kelompok bertanda dikurangi tidak bertanda):

| kelompok | label | n bertanda | EM M1 bertanda / lain | EM M2 bertanda / lain | selisih-ganda [interval 95%] | verdict |
|---|---|---|---|---|---|---|
| beda_bahasa | answerable | 6 | 0,0 / 6,03 | 66,67 / 68,18 | - | kelompok < 30 |
| beda_bahasa | unanswerable | 3 | 100,0 / 96,38 | 66,67 / 94,85 | - | kelompok < 30 |
| overlap_rendah | answerable | 61 | 0,0 / 6,31 | 68,85 / 68,14 | +7,02 [-6,25; +18,93] | tidak terbukti |
| overlap_rendah | unanswerable | 68 | 100,0 / 96,02 | 89,71 / 95,25 | -9,53 [-18,06; -2,56] | berlawanan arah |
| zero_score | answerable | 73 | 0,0 / 6,37 | 65,75 / 68,32 | +3,80 [-8,95; +14,85] | tidak terbukti |
| zero_score | unanswerable | 57 | 100,0 / 96,08 | 91,23 / 95,03 | -7,72 [-16,22; -0,85] | berlawanan arah |

- Hipotesis lintas bahasa **tidak dapat diuji**: kelompok `beda_bahasa` hanya 9 soal di validation (< 30).
- Hipotesis versi "ejaan/overlap rendah": pada soal answerable, M2 tidak lebih buruk di kelompok bertanda (68,85 vs 68,14;
  65,75 vs 68,32), tetapi M1 di kelompok bertanda 0,0 EM. Itu **bukan bukti kelemahan TF-IDF**: M1 hampir selalu menjawab
  kosong (EM answerable keseluruhan hanya sekitar 6%), dan semua soal bertanda dijawab kosong. Selisih-ganda answerable memuat 0:
  **tidak terbukti**.
- Temuan tak terduga: pada soal **unanswerable** dengan overlap rendah / zero_score, M1 benar 100% (classifier D menjawab kosong
  untuk semua soal bertanda) sedangkan M2 lebih sering salah di kelompok bertanda (89,7% dan 91,2% vs sekitar 95% di soal lain); selisih-ganda -9,5
  dan -7,7 dengan interval < 0. Soal dengan sedikit kata sama justru lebih sulit bagi M2 untuk ditolak, sementara sinyal overlap
  M1 memisahkannya dengan bersih. HIPOTESIS: fitur overlap/kemiripan leksikal M1 menambah informasi di luar skor no-answer M2;
  diuji di Fase 5 (stacking) dan **bukan** disimpulkan di sini. Catatan: kelompok bertanda kecil (57-68 soal) dan interval
  bootstrap per soal cenderung sedikit terlalu sempit.

**Ringkasan Fase 1, langkah 1-2.**

- Yang dijalankan: 18 putaran CV (3 skema x 2 ranker x 3 seed) dan probe 10.045 soal.
- Angka utama: classifier D score 46,47 / 46,91 (per_passage) vs 46,51 / 47,05 (per_soal) vs 46,47 / 47,04 (per_klaster); AUC
  0,739-0,742; EM top-1 final 26: 25,62 (per_passage), 26,29 (per_soal), 24,76 (per_klaster).
- Selisih terhadap baseline (`per_passage`): classifier D tidak berbeda (<= 0,14, noise 0,25; 12 bootstrap, semua memuat 0).
  Ranker: per_soal +0,67 dan per_klaster -0,86 (final 26), di bawah noise 0,91; verdict resmi menunggu 02o2.
- Verdict: CV `per_passage` tidak terbukti bocor lewat passage mirip (H2 tidak terdukung; validation bahkan lebih dekat ke
  train); no-answer classifier tidak optimistis di CV. `per_passage` dipertahankan. Hipotesis lintas bahasa tidak teruji (9
  soal); ketidakcocokan bahasa hampir tidak ada; masalah nyata adalah soal unanswerable dengan sedikit kata sama (sekitar 9%).
- Alasan (HIPOTESIS): kesenjangan CV-validation 3,08 poin pada ranker 26 fitur sebagian kecil dijelaskan H2 (maksimum sekitar
  28%); sisanya H1/H3, tidak diuji.
- Dibatalkan/tidak dijalankan: fitur penanda beda bahasa (28 kasus train).

### Protokol langkah 3-5 (ditetapkan sebelum notebook 02p dijalankan)

Kode: `src/m1_nafeat.py` (baru), `src/paired_bootstrap.py` (+ `auc_diff_bootstrap`). Notebook: `notebooks/02p_m1_noanswer_features.ipynb`
(lokal, CPU; sekitar 10 menit; keluaran `outputs/m1_nafeat/`, nama baru). Tidak ada kode M1 lama yang diubah.

**Fitur baru** (`NEW_QF`; model teks dilatih dari passage train saja): `cng_max` dan `cng_gap` (cosine TF-IDF n-gram karakter 3-5
soal vs kalimat terbaik, dan selisih kalimat 1-2), `cng_pass` (soal vs seluruh passage, n-gram karakter), `w_pass` (soal vs
seluruh passage, kata), `q_oov` (porsi kata soal di luar kosakata passage train), `q_soft_miss` (porsi kata soal >= 4 huruf tanpa
kata passage berawalan 4 huruf sama; mencerminkan temuan langkah 2 bahwa ketidakcocokan utama adalah ejaan/imbuhan). Penanda beda
bahasa **tidak dibuat** (28 soal train, langkah 2). Similarity maksimum, selisih top-1/top-2, dan porsi kata soal di passage sudah
ada di classifier D (`sent_tfidf`, `sent_gap`, `q_miss_frac`) dan bukan fitur baru.

Catatan jujur: saat menguji modul fitur, AUC univariat enam fitur baru sempat dicetak untuk train dan validation (sanity check).
Himpunan enam fitur tidak diubah setelah itu; tidak ada fitur yang dibuang atau dipilih berdasarkan validation.

**Varian yang dibandingkan** (ranker final 26; seed sampling negatif 0, 1, 2; semua latih di train, tau dari train):

| kode | keputusan no-answer |
|---|---|
| `D` | classifier D, 14 fitur (baseline; seed 0 harus memberi score validation 39,81 dan AUC 0,740: assert) |
| `D+baru` | classifier D + 6 fitur baru (20 fitur) |
| `aturan <ukuran>` | jawab jika ukuran >= t; ukuran: `s1` (skor ranker), `sent_tfidf`, `cng_max`, `cng_pass`, `w_pass`, `1 - q_soft_miss`; t dipilih di train (EM-maksimum, pada skor OOF seluruh train, seperti tau E9) |

Metrik: AUC (answerable positif) di CV train (per_passage, OOF) dan validation; score validation (EM+F1)/2; score CV train.
Pembanding utama: `D+baru` vs `D` (seed sama). Pembanding sekunder: tiap `aturan` vs `D` dan vs jawaban kosong (36,00).

**Aturan baca (ditetapkan sekarang):**

- Paired bootstrap 1000x (resample soal validation) untuk selisih score per seed; noise score 0,25 (rentang antar seed classifier D, E8).
  Untuk AUC: bootstrap selisih AUC; noise AUC 0,003 (rentang AUC antar seed 0,741-0,743 di E8, dibulatkan ke atas).
- `D+baru` dinyatakan **terbukti lebih baik** hanya jika di sedikitnya 2 dari 3 seed selisih score > 0,25 dan interval > 0, dan
  rata-rata selisih AUC > 0,003 dengan interval > 0. Selain itu: "tidak terbukti lebih baik". Selisih negatif beyond noise dan
  interval < 0 ditulis "terbukti lebih buruk".
- Aturan "similarity < t" dinyatakan lebih baik daripada jawaban kosong hanya jika interval score terhadap kosong > 0.
- Tidak ada penyetelan di validation (tau dari train; hiperparameter classifier tetap seperti E8; validation hanya dibaca satu kali
  per varian).
- Pembacaan tambahan (deskriptif, bukan uji): AUC univariat tiap ukuran pada subkelompok overlap <= 0,2 (q_miss_frac >= 0,8)
  untuk menjawab HIPOTESIS langkah 5 versi ejaan: ukuran n-gram karakter memisahkan answerable vs unanswerable lebih baik daripada
  TF-IDF kata pada soal dengan sedikit kata sama.

Keluaran tambahan untuk Fase 5: probabilitas answerable M1 pada validation per soal dan seed (`m1_val_noans_probs.csv`), hanya
dilatih di train.

### Hasil koreksi satuan (notebook 02o2, dijalankan lokal 2026-12-12; keluaran `outputs/m1_cvcheck_r2/`)

Angka CV, kedekatan passage, dan klaster identik dengan 02o (proses deterministik; assert reproduksi E7/E8 lolos). Yang berubah hanya
kolom bootstrap EM, sekarang dalam poin. Bagian "Hasil langkah 1-2" di atas yang bertanda "tunggu 02o2" digantikan oleh tabel ini
(catatan bertanggal; teks lama tidak dihapus).

Selisih EM top-1 answerable terhadap `per_passage`, paired bootstrap 1000x per seed (noise ranker 0,91; verdict tidak sah untuk
verdict lama):

| pembanding | ranker | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| per_soal | baseline 22 | +1,11 [+0,13; +2,14] **lebih baik** | +0,71 [-0,27; +1,71] | +0,18 [-0,82; +1,20] |
| per_soal | final 26 | +0,29 [-0,85; +1,38] | +0,98 [+0,00; +2,03] | +0,73 [-0,42; +1,83] |
| per_klaster | baseline 22 | -0,22 [-1,31; +0,76] | -0,20 [-1,14; +0,74] | +0,60 [-0,40; +1,63] |
| per_klaster | final 26 | -1,02 [-2,09; +0,07] | -1,14 [-2,21; -0,11] **lebih buruk** | -0,42 [-1,49; +0,62] |

Hitungan verdict (6 putaran = 2 ranker x 3 seed): per_soal EM 5 tidak terbukti + 1 lebih baik; per_klaster EM 5 tidak terbukti + 1
lebih buruk; score classifier D (kedua skema) 6 dari 6 tidak terbukti.

Pembacaan terhadap aturan yang ditetapkan sebelumnya:

- **H2 tidak terdukung.** Aturan: `per_klaster` di bawah `per_passage` melewati noise dengan interval < 0 di mayoritas putaran. Hasil: 1
  dari 6 putaran (final 26 seed 1, -1,14 [-2,21; -0,11]); pada final 26 arahnya negatif di ketiga seed tetapi dua interval memuat 0
  dan rata-rata (-0,86) di bawah noise 0,91. Skema fold **tetap `per_passage`**.
- Kebocoran lewat passage yang sama (`per_soal`, bocor sengaja) paling banyak menaikkan EM sekitar 0,7 poin dan hanya terbukti di 1 dari 6
  putaran: pengelompokan per passage benar dipakai, tetapi dampak lepasnya kecil.
- Kesimpulan tentang kesenjangan CV-validation ranker 26 fitur (3,08 poin): H2 paling banyak menjelaskan 0,86 (sekitar 28%), dan itu pun
  tidak terbukti; **sisa penyebab tetap HIPOTESIS** (H1 seleksi fitur di CV yang sama, H3 pergeseran distribusi) dan tidak diuji.
- Catatan: soal dari passage yang sama berkorelasi sehingga interval bootstrap per soal cenderung sedikit terlalu sempit; verdict
  "tidak terbukti" karena itu lebih kokoh daripada "terbukti".

### Hasil langkah 3-5 (notebook 02p, dijalankan lokal 2026-12-12; keluaran `outputs/m1_nafeat/`)

Reproduksi: `D` seed 0 memberi score validation 39,81 dan AUC 0,740 (assert lolos). Total 1,9 menit untuk 3 seed (cache fitur
memuat 40 detik).

**AUC univariat** (answerable positif; `new_features_univariate_auc.csv`):

| ukuran | AUC train | AUC validation | AUC train, overlap <= 0,2 (n=506) | AUC validation, overlap <= 0,2 (n=129) |
|---|---|---|---|---|
| sent_tfidf (kata, sudah ada) | 0,618 | 0,574 | 0,528 | 0,553 |
| 1 - q_miss_frac (sudah ada) | 0,637 | 0,629 | 0,541 | 0,602 |
| cng_max | 0,618 | 0,601 | 0,513 | 0,585 |
| cng_gap | 0,537 | 0,532 | 0,462 | 0,493 |
| cng_pass | 0,623 | 0,608 | 0,528 | 0,597 |
| w_pass | 0,625 | 0,582 | 0,532 | 0,582 |
| 1 - q_oov | 0,541 | 0,519 | 0,525 | 0,507 |
| 1 - q_soft_miss | 0,637 | 0,626 | 0,540 | 0,543 |

**Varian (rata-rata 3 seed; `variants_summary.csv`; kosong validation = 36,00)**:

| varian | AUC CV train | score CV train | AUC validation | score validation (min-maks) | selisih vs kosong |
|---|---|---|---|---|---|
| `D` (baseline) | 0,742 | 46,91 | 0,740 | 39,90 (39,66-40,24) | +3,91 |
| `D+baru` | 0,747 | 47,68 | 0,749 | 40,12 (39,99-40,24) | +4,12 |
| aturan s1 (ranker) | 0,571 | 44,16 | 0,567 | 35,94 | -0,06 |
| aturan sent_tfidf | 0,618 | 44,14 | 0,574 | 36,05 | +0,06 |
| aturan cng_max | 0,618 | 44,13 | 0,601 | 36,00 | +0,01 |
| aturan cng_pass | 0,623 | 44,11 | 0,608 | 36,08 | +0,09 |
| aturan w_pass | 0,625 | 44,15 | 0,582 | 36,30 | +0,30 |
| aturan 1 - q_soft_miss | 0,637 | 46,06 | 0,626 | 38,47 | +2,47 |

Score validation per seed (0/1/2): `D` 39,81 / 40,24 / 39,66; `D+baru` 40,24 / 40,12 / 39,99.

**Paired bootstrap, `D+baru` vs `D` (validation, 1000x, seed sama)**:

| seed | selisih score [interval 95%] | verdict score (noise 0,25) | selisih AUC [interval 95%] | verdict AUC (noise 0,003) |
|---|---|---|---|---|
| 0 | +0,44 [-0,13; +1,03] | tidak terbukti | +0,0086 [+0,0023; +0,0155] | terbukti lebih baik |
| 1 | -0,12 [-0,62; +0,41] | tidak terbukti | +0,0081 [+0,0016; +0,0151] | terbukti lebih baik |
| 2 | +0,33 [-0,24; +0,83] | tidak terbukti | +0,0079 [+0,0005; +0,0155] | terbukti lebih baik |

Aturan similarity: terhadap `D`, semua enam aturan **terbukti lebih buruk** di ketiga seed (selisih -1,38 sampai -4,24, interval < 0). Terhadap
jawaban kosong: `1 - q_soft_miss` terbukti lebih baik di 3 seed (+2,41 [+1,25; +3,48], +2,87 [+1,71; +4,03], +2,14 [+1,06; +3,20]);
`w_pass` terbukti lebih baik hanya di seed 0 (+0,32 [+0,07; +0,61]); seed 1 (+0,23 [+0,00; +0,49]) dan seed 2 (+0,34
[-0,51; +1,24]) tidak, jadi secara keseluruhan tidak terbukti; `s1`, `sent_tfidf`, `cng_max`, `cng_pass` tidak terbukti berbeda dari kosong (tau memilih nyaris tidak
pernah menjawab: 0-1,6% answerable dijawab).

**Pembacaan terhadap aturan yang ditetapkan sebelumnya:**

1. **`D+baru` terbukti lebih baik pada AUC** (+0,008, di atas noise 0,003, interval > 0 di 3 seed; AUC CV train juga naik 0,742 ->
   0,747), **tetapi tidak terbukti lebih baik pada Score**: selisih rata-rata +0,22 (di bawah noise 0,25), interval memuat 0 di
   ketiga seed. Syarat "terbukti lebih baik" (score dan AUC) tidak terpenuhi, jadi untuk Score: **tidak terbukti lebih baik**.
   Seed 0 menunjukkan 40,24 vs 39,81 (+0,43), tetapi seed 1 turun (-0,12). Catatan: ketiga seed memakai soal validation yang sama,
   sehingga bukan tiga bukti independen.
2. Kenaikan di CV train (score +0,77, 46,91 -> 47,68) lebih besar daripada di validation (+0,22). HIPOTESIS (tidak diuji): pergeseran
   proporsi unanswerable (train 44,2%, validation 36,0%) atau kejenuhan classifier; tidak disimpulkan.
3. **Aturan "similarity < t" tidak lebih baik dari menjawab kosong untuk ukuran berbasis TF-IDF** (kata maupun karakter), dan tidak
   lebih baik dari classifier D untuk ukuran mana pun. Satu-satunya aturan yang jelas lebih baik dari kosong adalah porsi kata soal yang
   punya padanan berawalan sama di passage (`1 - q_soft_miss`): +2,47 (63% dari kenaikan `D` +3,91), tetapi tetap -1,40 sampai -1,52
   di bawah `D`. Catatan: ukuran lama `1 - q_miss_frac` punya AUC univariat sama (0,637 train) dan **tidak dijalankan sebagai aturan**;
   jadi tidak bisa dikatakan bahwa kecocokan awalan lebih baik daripada kecocokan kata persis. HIPOTESIS: ukuran overlap leksikal
   tidak berbobot IDF memisahkan soal unanswerable (entitas diganti) lebih baik daripada kemiripan berbobot IDF; belum diuji.
4. **HIPOTESIS langkah 5 versi ejaan tidak terdukung secara konsisten**: pada soal overlap <= 0,2, AUC `cng_max` lebih tinggi daripada
   `sent_tfidf` di validation (0,585 vs 0,553, n=129) tetapi lebih rendah di train (0,513 vs 0,528, n=506); semuanya 0,46-0,60,
   mendekati acak. Ukuran n-gram karakter tidak terbukti memisahkan lebih baik pada soal dengan sedikit kata sama.
5. Fitur `cng_gap` (AUC 0,53) dan `1 - q_oov` (0,52-0,54) hampir tidak informatif secara univariat; tidak dilakukan ablasi per fitur
   (tidak dalam protokol), jadi tidak diketahui fitur mana yang menyumbang kenaikan AUC `D+baru`.

**Ringkasan Fase 1 (M1, lokal).**

- Yang dijalankan: validitas CV (3 skema x 2 ranker x 3 seed, bootstrap), probe data 10.045 soal, 6 fitur no-answer baru, 8 varian
  keputusan x 3 seed, dengan bootstrap 1000x.
- Angka utama: CV `per_passage` tidak bocor lewat passage mirip (1 dari 6 putaran memenuhi); classifier D score validation 39,90 (rata-rata
  3 seed; 39,81 seed 0); `D+baru` 40,12; aturan terbaik (`1 - q_soft_miss`) 38,47; jawaban kosong 36,00.
- Selisih terhadap baseline: `D+baru` vs `D` Score +0,22 (tidak terbukti), AUC +0,008 (terbukti); aturan similarity -1,40 sampai
  -4,24 vs `D` (terbukti lebih buruk).
- Verdict: **tidak ada perbaikan Score M1 yang terbukti**; baseline M1 final (final 26 + classifier D, 39,81) dipertahankan. `D+baru`
  hanya memperbaiki AUC kecil; probabilitasnya disimpan (`m1_val_noans_probs.csv`) untuk Fase 5 sebagai kandidat fitur stacking.
- Alasan (HIPOTESIS): sinyal no-answer yang bisa diambil M1 dari kemiripan leksikal sudah hampir habis di 14 fitur; tambahan
  n-gram karakter menambah informasi sedikit (AUC) tetapi tidak cukup mengubah keputusan menjawab/kosong.
- Tidak dijalankan: penanda beda bahasa (28 soal), uji lintas bahasa (kelompok < 30), ablasi per fitur baru, aturan `1 - q_miss_frac`,
  uji H1 dan H3.

## 2026-12-12 — Test dan skrip penilaian resmi tersedia; M2 Fase 2/4: inferensi validation + test (protokol)

### File baru di `data/raw/` (diabaikan Git)

- `test.jsonl`: 1.935 soal, 1.326 passage unik, kolom hanya `id`, `context`, `question` (tanpa label). Tidak ada id maupun passage
  yang sama dengan train atau validation.
- `scoring_script.py`: skrip evaluasi resmi. Format submission: CSV `id,answer` (sama dengan yang kita pakai).

**Perbandingan `src/evaluate.py` dengan skrip resmi** pada CSV validation yang sudah ada. Normalisasi resmi berbeda: NFKC, buang
karakter tak terlihat, titik ribuan digabung ("1.500" = "1500"), tanda baca **dan simbol** jadi spasi.

| prediksi | score `src/evaluate.py` | score skrip resmi |
|---|---|---|
| kosong | 36,00 | 36,00 |
| M1 final | 39,81 | 39,78 |
| M2 XLM-R base thr0 | 76,43 | 76,42 |
| M2 XLM-R large thr0 | 81,25 | 81,23 |
| M3 fs2 greedy | 58,12 | 58,17 |
| M3 logprob thr0 / tuned | 58,37 / 63,11 | 58,41 / 63,14 |

Selisih paling besar 0,05 poin, di bawah noise. `src/evaluate.py` tidak diubah (angka lama tetap sebanding); notebook baru
melaporkan keduanya. Catatan: skor Codabench validation sebelumnya cocok dengan `src/evaluate.py` (mis. 0,8125 = 81,25), bukan
81,23; apakah leaderboard test memakai skrip ini tidak bisa diverifikasi dari sini.

### Protokol (ditetapkan sebelum notebook 10 dijalankan)

- Notebook: `notebooks/10_m2_infer_test_kaggle.ipynb` (Kaggle GPU T4; inferensi saja, tidak ada training).
- Anggota dari Hugging Face `bddaax/*`: `xl42`, `xl13`, `mdb`, `mdb13` (run yang sama dengan notebook 07).
- **Konfigurasi submission test: 3 model (`xl42`, `xl13`, `mdb`), bobot sama, threshold 0.** Ini konfigurasi dengan skor validation
  tertinggi (81,85; Codabench validation 0,8185), ditetapkan 2026-12-04, sebelum test ada. Tidak ada keputusan yang diambil dari test.
- Reproduksi validation (toleransi 0,1 poin): xl42 81,25; xl13 81,14; mdb 79,58; mdb13 79,38; 3 model 81,85; 4 model 81,67. ZIP test
  hanya dibuat jika ensemble 3 model cocok.
- Disimpan untuk eksperimen Fase 2 lanjutan (tanpa GPU): logit start/end per window, `example_idx` dan offset (`.npz`), dan kandidat
  span per model, untuk validation dan test.
- Perubahan dari rencana Fase 2/4 semula: rekonstruksi pickle yang hilang dan pipeline test digabung dalam satu run.

### Hasil inferensi validation + test (`notebooks/10_m2_infer_test_kaggle.ipynb`, Kaggle T4)

Reproduksi pada validation (threshold 0):

| Konfigurasi | EM | F1 | Score | Tercatat | Selisih | Kosong % | Score skrip resmi |
|---|---|---|---|---|---|---|---|
| xl42 | 77.73 | 84.76 | 81.25 | 81.25 | 0.00 | 38.79 | 81.23 |
| xl13 | 77.58 | 84.70 | 81.14 | 81.14 | 0.00 | 38.94 | 81.12 |
| mdb | 76.04 | 83.12 | 79.58 | 79.58 | 0.00 | 36.99 | 79.56 |
| mdb13 | 75.79 | 82.97 | 79.38 | 79.38 | 0.00 | 37.29 | 79.35 |
| **3 model** | 78.43 | 85.27 | **81.85** | 81.85 | 0.00 | 39.14 | 81.83 |
| 4 model | 78.38 | 84.96 | 81.67 | 81.67 | 0.00 | 38.94 | 81.66 |

- Semua konfigurasi mereproduksi angka tercatat (selisih 0.00).
- Jumlah window (validation/test): XLM-R 2036/1964, mDeBERTa 2079/2079. Angka mDeBERTa yang kembar
  diperiksa ulang secara lokal dengan tokenizer yang sama (transformers 5.25.1): hasilnya identik dan
  semua soal tiap split tercakup, jadi kebetulan, bukan kesalahan data.
- Prediksi test ensemble 3 model: 1935 baris, 652 kosong (33.70%). Pada validation 784 kosong (39.14%),
  sedangkan proporsi soal tanpa jawaban di validation 36.00%.
- Test tidak berlabel, jadi penyebab selisih persentase kosong tidak bisa dipastikan. HIPOTESIS: proporsi
  soal tanpa jawaban di test lebih kecil, atau model lebih sering menjawab pada passage test.
  Threshold tidak diubah berdasarkan angka ini.
- File submission: `m2_ens_span_xl42_xl13_mdb_thr0_test.zip`.

## 2026-12-18 — Hasil test Codabench: ensemble M2 3 model + diagnosis pergeseran distribusi

**Hasil resmi test** (submission ID 1130559, ensemble 3 model xl42+xl13+mdb, bobot sama, threshold 0;
submission pertama ID 1104285 dibatalkan sebelum selesai):

| Set | EM | F1 | Score |
|---|---|---|---|
| validation (Codabench = lokal) | 78.43 | 85.27 | 81.85 |
| **test (Codabench)** | **63.98** | **72.09** | **68.03** |
| selisih | −14.45 | −13.18 | −13.82 |

Pada saat dicatat tim berada di urutan 25 papan peringkat test (jumlah peserta tidak diketahui).
Konfigurasi dipilih sebelum test ada (2026-12-04) dan tidak diubah sesudah melihat skor test.

### Diagnosis pergeseran distribusi (hanya memakai teks soal/passage test, tanpa label)

| Statistik | train | validation | test |
|---|---|---|---|
| jumlah soal | 8042 | 2003 | 1935 |
| passage unik | 3271 | 968 | 1326 |
| soal per passage | 2.46 | 2.07 | 1.46 |
| panjang context, median (kata) | 68 | 68 | **104** |
| panjang context, rata-rata / persentil 90 | 79 / 132 | 81 / 140 | **107 / 177** |
| panjang soal, median (kata) | 5 | 6 | **9** |
| panjang soal, rata-rata | 5.8 | 5.9 | **9.7** |
| fraksi kata soal yang ada di context | 0.486 | 0.494 | **0.572** |
| soal tanpa jawaban (gold) | 44.2% | 36.0% | tidak diketahui |
| jawaban kosong (prediksi 3 model) | — | 39.14% | 33.70% |

- Sebaran kata tanya berbeda: "kapan" 16.3% → 8.2%, "apakah" 14.3% → 7.2%, "berapakah" 5.2% → 1.6%
  (validation → test).
- Persentase prediksi kosong per kata tanya turun di test (mis. "apa" 39.6 → 26.6, "siapa" 56.3 → 40.4,
  "di" 80.2 → 51.4), tetapi tanpa label tidak bisa dipastikan apakah itu benar atau model terlalu sering menjawab.
- Panjang jawaban terisi sama (median 2 kata, rata-rata 4.6 vs 4.4).

Skor validation per panjang context / soal (ensemble 3 model, skrip resmi, per soal):

| Panjang context (kata) | n | Skor | Skor soal berjawaban | Skor soal tanpa jawaban |
|---|---|---|---|---|
| < 50 | 567 | 83.4 | 77.5 | 95.2 |
| 50–79 | 622 | 82.8 | 76.4 | 93.9 |
| 80–109 | 395 | 82.5 | 73.6 | 97.3 |
| 110–149 | 255 | 79.1 | 68.4 | 96.9 |
| ≥ 150 | 164 | 75.2 | 63.2 | 96.6 |

| Panjang soal (kata) | n | Skor | Skor soal berjawaban |
|---|---|---|---|
| < 5 | 488 | 86.8 | 82.2 |
| 5–6 | 929 | 80.4 | 73.0 |
| 7–8 | 413 | 79.2 | 68.4 |
| 9–11 | 143 | 82.8 | 66.2 |
| ≥ 12 | 30 | 78.1 | 70.7 |

**Temuan (fakta):** test berbeda dari train dan validation (passage ±50% lebih panjang, soal ±60% lebih
panjang, tumpang-tindih kata soal–context lebih tinggi, campuran kata tanya berbeda). Di validation,
skor menurun untuk context panjang dan, pada soal berjawaban, untuk soal panjang.

**Kesimpulan:** skor validation (81.85) tidak mewakili skor test (68.03); validation dan train tampaknya
berasal dari distribusi yang sama sedangkan test tidak. Tren panjang di validation hanya menjelaskan
sebagian kecil penurunan (context 110–149 kata ±79 dan ≥150 kata ±75, masih jauh di atas 68).

**HIPOTESIS (belum terbukti, tidak ada label test):**
1. Sisa penurunan berasal dari proses pembuatan soal test yang berbeda (soal lebih panjang dan lebih
   mirip passage, sehingga lebih sulit dibedakan dari jawaban sebenarnya).
2. Proporsi soal tanpa jawaban di test berbeda dari validation sehingga threshold 0 tidak lagi pas.
3. Model lebih sering menjawab pada soal test yang tak berjawaban karena kata soal banyak muncul di context.

**Dampak pada rencana:** perbaikan Fase 2 yang dituning di validation (bobot, threshold, stacking) hanya
bisa dipercaya sejauh validation mewakili test; perlu validasi yang menyerupai test (mis. subset
validation dengan context/soal panjang) dan perbedaan harus dibandingkan terhadap noise M2 (~0.5).

## 2026-12-20 — Aturan submission dan protokol Fase 2 langkah 3a-3b (bobot, threshold, rata-rata logit)

**Aturan submission (konfirmasi pengguna dari halaman Codabench, 2026-12-20):** batas 5 submission per hari di Test Phase;
untuk peringkat akhir yang dihitung submission terbaik dan yang dipilih (bukan yang terakhir). Halaman Codabench menampilkan fase
berakhir 24 Des 12.00 WIB, Timeline menulis 23 Des; dipakai 23 Des sebagai batas aman. Hanya konfigurasi yang terdokumentasi di
catatan ini yang boleh disubmit. Stacking (3d, Fase 5) ditahan sampai ada kepastian bahwa label validation boleh dipakai melatih
meta-model; bila dijalankan, laporan harus menyebut meta-model memakai label validation. Pemakaian AI wajib dideklarasikan di laporan.

**Protokol (`notebooks/11_m2_combo_weights_logitavg.ipynb`, lokal CPU, hanya validation, tanpa label test):**
- Pembanding: 3 model (xl42, xl13, mdb), bobot sama, threshold 0 = Score 81,85 (dicek ulang di notebook; 4 model 81,67).
- Varian: 3a-1 threshold saja; 3a-2 bobot saja (grid bilangan bulat 0-2 untuk xl42, xl13, mdb, mdb13, duplikat kelipatan dibuang, thr 0);
  3a-3 bobot + threshold; 3b-1 rata-rata logit start/end xl42+xl13 per token sebelum memilih span (xlavg), digabung dengan mdb
  berbobot 2:1 (bobot total setara pembanding), thr 0; 3b-2 sama + threshold; 3b-3 grid bobot (xlavg, mdb, mdb13) 0-2 + threshold.
- Tuning: validation dibelah per passage menjadi dua separuh; bobot/threshold dipilih di satu separuh (Score tertinggi, seri ->
  threshold terdekat 0), dinilai di separuh lainnya, lalu dibalik; tiap soal dinilai oleh konfigurasi dari separuh yang tidak
  memuatnya. Seed belahan 0 utama (ditetapkan sebelum run); seed 1-4 cek ketahanan.
- Statistik: paired bootstrap 1000x (resample soal) pada selisih Score per soal terhadap 81,85; verdict "tidak terbukti" bila
  interval memuat 0 atau |selisih| <= noise 0,5.
- Kolom laporan (bukan dasar memilih): subset passage >= 100 kata (mirip karakter test, lihat diagnosis 2026-12-18).
- Pemeriksaan: kandidat xl42 dari logit tersimpan harus sama dengan pickle notebook 10; 81,85 dan 81,67 harus tereproduksi.
- Model soup (3c) memerlukan Kaggle (notebook terpisah); stacking (3d) tidak dijalankan (lihat aturan di atas).

### Hasil Fase 2 langkah 3a-3b (`notebooks/11_m2_combo_weights_logitavg.ipynb`, lokal, 2026-12-20)

Pemeriksaan lolos: kandidat xl42 dari logit tersimpan identik dengan pickle notebook 10 (0 soal berbeda); pembanding 81,85 dan
4 model 81,67 tereproduksi. 84 konfigurasi bobot dihitung. Skor di bawah = out-of-sample (tuning di separuh validation per passage,
dinilai di separuh lainnya, dibalik, seed belahan 0), selisih terhadap pembanding 81,85, paired bootstrap 1000x.

| Varian | Score | Selisih vs 81,85 | Interval 95% | Selisih tiap seed 0-4 | Subset passage >= 100 kata (n=508): Score / selisih | Verdict |
|---|---|---|---|---|---|---|
| Pembanding: 3 model sama rata, thr 0 | 81,85 | - | - | - | 77,57 / - | - |
| 3a-1 threshold saja (bobot sama) | 81,45 | -0,39 | [-0,88; +0,08] | -0,39 +0,13 -0,18 -0,18 +0,10 | 77,37 / -0,20 | tidak terbukti berbeda |
| 3a-2 bobot saja (thr 0) | 80,89 | -0,96 | [-1,66; -0,29] | -0,96 -0,91 -0,03 -0,13 -0,55 | 76,12 / -1,45 | terbukti lebih buruk |
| 3a-3 bobot + threshold | 81,15 | -0,70 | [-1,42; -0,02] | -0,70 -0,87 -0,45 -0,34 -0,39 | 76,47 / -1,09 | terbukti lebih buruk |
| 3b-1 rata-rata logit xl42+xl13 (xlavg:mdb 2:1, thr 0) | 81,54 | -0,31 | [-0,72; +0,08] | -0,31 (tetap; tanpa tuning) | 77,20 / -0,37 | tidak terbukti berbeda |
| 3b-2 xlavg:mdb 2:1 + threshold | 81,67 | -0,18 | [-0,70; +0,30] | -0,18 +0,04 -0,17 -0,22 +0,29 | 77,59 / +0,03 | tidak terbukti berbeda |
| 3b-3 grid bobot (xlavg, mdb, mdb13) + threshold | 81,67 | -0,18 | [-0,70; +0,30] | -0,18 +0,04 -0,61 -0,29 +0,08 | 77,59 / +0,03 | tidak terbukti berbeda |

(3b-3 memilih konfigurasi yang sama dengan 3b-2 pada seed 0, sehingga angkanya identik.)

Angka in-sample (tuning dan evaluasi di seluruh validation; optimistis, bukan hasil): 3 model + threshold -0,719 = 82,15;
bobot saja (xl42:xl13:mdb:mdb13 = 2:1:1:1) = 81,93; xlavg:mdb 2:1 + threshold -0,835 = 82,21. Selisih in-sample (+0,08 s.d. +0,36
terhadap 81,85) menghilang atau berbalik saat dinilai di separuh yang tidak dipakai menuning.

**Temuan (fakta):**
- Tidak ada variasi 3a-3b yang terbukti lebih baik dari 81,85. Dua varian bobot terbukti lebih buruk (bobot dipilih di separuh
  validation tidak bertahan di separuh lainnya).
- Konfigurasi terpilih tidak stabil antar belahan: bobot xl42:xl13:mdb:mdb13 terpilih berbeda total (mis. 0:2:0:1 vs 0:2:2:1);
  threshold terpilih berbeda tanda (3 model: +0,355 vs -0,817; xlavg: +0,509 vs -0,865).
- Rata-rata logit xl42+xl13 sebelum memilih span: -0,31 [-0,72; +0,08], tidak terbukti lebih baik dari rata-rata probabilitas span
  yang sudah dipakai (ensemble 3 model).
- Pada subset passage >= 100 kata tidak ada varian yang lebih baik dari pembanding (selisih -1,45 s.d. +0,03).

**HIPOTESIS (belum terbukti):** permukaan Score terhadap threshold/bobot datar di sekitar 0 dan sama rata, sehingga optimum di separuh
validation (~1000 soal) lebih banyak mengikuti noise sampel daripada sifat model; ini sejalan dengan optimum yang berbeda tanda antar
belahan, tetapi belum diuji dengan jumlah soal lebih besar.

**Verdict:** pertahankan ensemble 3 model, bobot sama, threshold 0. Tidak ada alasan menyubmit varian 3a-3b ke test.
Berkas: `outputs/m2_combo/m2_combo_3ab_{results,chosen,insample}.csv`.

### Protokol Fase 2 langkah 3c: model soup dua XLM-R large (2026-12-20)

- **Notebook 12** (`12_m2_soup_kaggle.ipynb`, Kaggle T4, sekitar 12-18 menit): rata-rata bobot uniform (alpha 0,5, tidak dituning)
  `xl42` dan `xl13` (keduanya dari `deepset/xlm-roberta-large-squad2`, beda seed) menjadi satu model; inferensi validation dan test;
  logit dan kandidat disimpan di `m2_soup_logits_cands.zip`. Pemeriksaan: kunci/bentuk tensor identik, tensor non-float identik,
  kedua induk benar-benar berbeda.
- **Notebook 13** (`13_m2_soup_compare_local.ipynb`, lokal, sekitar 2 menit): semua varian threshold 0 dan bobot tetap (tanpa tuning,
  tanpa belahan validation); paired bootstrap 1000x. Varian: 3c-1 soup sendiri vs xl42 sendiri (81,25) dan vs 3 model (81,85);
  3c-2 soup:mdb = 2:1 vs 81,85; 3c-3 soup:mdb:mdb13 = 2:1:1 vs 81,85. Verdict: "tidak terbukti" bila interval memuat 0 atau
  |selisih| <= 0,5. Kolom subset passage >= 100 kata hanya laporan.
- Soup hanya dipertimbangkan untuk submission test bila terbukti lebih baik dari 81,85 di validation; run test hanya inferensi.

### Hasil notebook 12 (Kaggle T4, 2026-12-20): model soup xl42 + xl13

- Pemeriksaan lolos: 391 tensor float dirata-rata, 0 tensor non-float, selisih bobot maksimum antar induk 0,003572 (kedua induk berbeda
  tetapi sangat dekat, sama-sama berasal dari `deepset/xlm-roberta-large-squad2`).
- Inferensi: validation 2036 window (145 detik), test 1964 window (147 detik); VRAM puncak 2,6 GiB.
- Soup sendiri di validation, thr 0: EM 77,73, F1 84,76, **Score 81,25**, dijawab 61,5%.
  Pembanding tercatat: xl42 81,25 (dijawab 61,21%), xl13 81,14, 3 model 81,85.
- Catatan: EM dan F1 soup sama dengan xl42 sampai dua desimal, tetapi persen dijawab berbeda (61,5% vs 61,21%), jadi soup bukan salinan
  xl42; kesamaan skor kemungkinan kebetulan. Perbandingan dengan bootstrap menunggu notebook 13.

### Hasil Fase 2 langkah 3c (`notebooks/13_m2_soup_compare_local.ipynb`, lokal, 2026-12-20)

Pemeriksaan lolos (3 model = 81,85; xl42 sendiri = 81,25). Semua varian thr 0, bobot tetap, tanpa tuning; paired bootstrap 1000x.

| Varian | Pembanding | Score | Dijawab % | Selisih | Interval 95% | Subset >= 100 kata: Score / selisih | Verdict |
|---|---|---|---|---|---|---|---|
| 3c-1 soup sendiri | xl42 sendiri (81,25) | 81,25 | 61,5 | +0,00 | [-0,75; +0,72] | 76,55 / -0,45 | tidak terbukti berbeda |
| 3c-1b soup sendiri | 3 model (81,85) | 81,25 | 61,5 | -0,60 | [-1,26; +0,04] | 76,55 / -1,01 | tidak terbukti berbeda |
| 3c-2 soup:mdb = 2:1 | 3 model (81,85) | 81,56 | 61,2 | -0,29 | [-0,79; +0,20] | 77,74 / +0,18 | tidak terbukti berbeda |
| 3c-3 soup:mdb:mdb13 = 2:1:1 | 3 model (81,85) | 81,55 | 61,0 | -0,30 | [-0,86; +0,27] | 77,67 / +0,10 | tidak terbukti berbeda |

Berkas: `outputs/m2_soup/m2_soup_3c_results.csv`.

**Temuan (fakta):** soup tidak lebih baik dari xl42 sendiri (selisih +0,00) maupun dari ensemble 3 model (selisih -0,29 s.d. -0,60,
semua interval memuat 0).

**HIPOTESIS (belum terbukti):** kedua induk berasal dari checkpoint yang sama dan sangat dekat di ruang bobot (selisih bobot maksimum
0,0036), sehingga rata-rata bobot nyaris tidak menambah keragaman dibanding satu model; keragaman yang menguntungkan ensemble 3 model
kemungkinan datang dari mDeBERTa (arsitektur dan tokenizer berbeda), bukan dari seed XLM-R.

### Ringkasan Fase 2 (M2, penggabungan model)

- **Dijalankan:** reproduksi 6 konfigurasi (selisih 0,00 dari catatan); 3a threshold dan bobot (out-of-sample per belahan passage);
  3b rata-rata logit xl42+xl13; 3c model soup xl42+xl13. Tidak dijalankan: 3d stacking (ditahan, lihat aturan 2026-12-20).
- **Angka utama:** pembanding 81,85. Terbaik di antara variasi: soup:mdb 2:1 = 81,56 (-0,29) dan logit-avg + threshold = 81,67 (-0,18).
- **Verdict:** tidak ada variasi yang terbukti lebih baik dari 81,85; dua varian bobot terbukti lebih buruk (-0,96 dan -0,70).
- **Alasan:** lihat HIPOTESIS di atas dan di 3a-3b (permukaan skor datar, optimum di separuh validation mengikuti noise, ensemble sudah
  menangkap keragaman utama lewat mDeBERTa).
- **Konfigurasi M2 untuk test tetap:** 3 model, bobot sama, threshold 0 (test 68,03). Soup dan varian lain tidak layak disubmit.

## 2026-12-20 — M3 Fase 3 langkah 1-2: pemilihan kandidat dan protokol perbandingan model terbuka kecil

**Verifikasi ID, lisensi, ukuran (API Hugging Face, 2026-12-20; tidak menebak nama):**

| Model | ID | Lisensi | Gated | Parameter total (safetensors) | Catatan |
|---|---|---|---|---|---|
| Pembanding | `Qwen/Qwen3.5-2B` | Apache-2.0 | tidak | 2.274.069.824 | dipakai di Fase M3 sebelumnya |
| Gemma 4 E2B | `google/gemma-4-E2B-it` | Apache-2.0 | tidak | 5.123.178.051 | kartu model: 2,3 miliar parameter "efektif", 5,1 miliar dengan embedding; ada encoder vision (~150 jt) dan audio (~300 jt) |
| Gemma lebih kecil | `google/gemma-3-1b-it` | Gemma | ya (manual) | 999.885.952 | perlu menyetujui lisensi di akun pemilik `HF_TOKEN` |
| Lain 1 | `Qwen/Qwen3-1.7B` | Apache-2.0 | tidak | 2.031.739.904 | model hybrid thinking; `enable_thinking=False` lewat chat template |
| Lain 2 | `ibm-granite/granite-4.0-1b` | Apache-2.0 | tidak | 1.631.750.144 | arsitektur `GraniteMoeHybridForCausalLM` |

Tidak dipilih: `meta-llama/Llama-3.2-1B-Instruct` (lisensi Llama 3.2, gated), `HuggingFaceTB/SmolLM2-1.7B-Instruct` dan `LiquidAI/LFM2-1.2B`
(lisensi "other"). Kartu model tidak menyebut bahasa Indonesia secara eksplisit untuk kandidat mana pun yang dapat dibaca; dukungan bahasa
Indonesia tidak diasumsikan dan hanya diukur lewat hasil.

**Temuan awal dari config (fakta):** "lebih kecil" tidak berarti lebih ringan. `gemma-4-E2B-it` memiliki tabel embedding per-layer
berukuran vocab 262.144 x (35 layer x 256) = 2.348.810.240 parameter (`vocab_size_per_layer_input` 262144,
`hidden_size_per_layer_input` 256), ditambah embedding utama 262.144 x 1.536 = 402.653.184 parameter, sehingga total 5,1 miliar
dan berat bf16 sekitar 10,2 GB walaupun komputasi per token setara model 2,3 miliar. KV-cache Gemma 4 E2B: 35 layer, 1 kepala KV,
head_dim 256 (batas atas penuh 35 x 2 x 1 x 256 x 2 byte = 35 KB/token), jauh lebih kecil dari Qwen3-1.7B (28 layer, 8 kepala KV,
head_dim 128: 112 KB/token). Angka VRAM aktual diukur di notebook 14.

**Protokol (`notebooks/14_m3_phase3_models_kaggle.ipynb`, Kaggle T4, sekitar 25-35 menit; di bawah batas 1 jam):**
- Prompt `fs2` yang sama (1 answerable + 1 unanswerable dari train, seed 0), decoding greedy bebas, 300 soal validation yang sama
  (`sample_ids(seed=0)`), postprocessing `to_context_span` yang sama. Pembanding: Qwen3.5-2B diulang di notebook, harus 59,77
  (langkah 2 `greedy`); bila berbeda dilaporkan.
- Dicatat per model: EM, F1, Score, persen dijawab, EM answerable/unanswerable, persen bukan substring persis, VRAM setelah muat dan VRAM puncak,
  detik per soal, jumlah parameter total dan embedding, lima tensor terbesar, dtype (fp16; bila logit tidak finite -> bf16, dicatat).
- Paired bootstrap 1000x terhadap Qwen3.5-2B pada 300 soal yang sama; "tidak terbukti" bila interval memuat 0 atau |selisih| <= 0,5.
  Dengan 300 soal interval lebar; ini seleksi eksplorasi.
- Model terbaik (Score tertinggi di 300 soal) kemudian dijalankan di seluruh validation di notebook terpisah, dibandingkan dengan 58,12
  (Qwen3.5-2B fs2 greedy di validation penuh). Bila terbaiknya Qwen3.5-2B sendiri, tidak ada run baru.
- Langkah 3 (menjawab terlalu sering): hasil langkah M3 sebelumnya (log-prob threshold, constrained decoding, beam, subset 300 dan
  validation penuh) akan dirangkum dalam satu tabel dengan bootstrap terhadap 58,12 dari berkas baris yang sudah ada, tanpa komputasi baru.
  LoRA/QLoRA: hanya ditulis konfigurasi dan estimasi waktunya, dijalankan setelah persetujuan pengguna.

### Hasil Fase 3 langkah 1-2 (`notebooks/14_m3_phase3_models_kaggle.ipynb`, Kaggle T4, 2026-12-21, commit 8c3c308)

Pembanding tereproduksi: Qwen3.5-2B greedy fs2 di 300 soal = 59,77 (sama dengan langkah 2). Paired bootstrap 1000x terhadap pembanding.

| Model | Parameter dimuat (juta) | Embedding (juta) | dtype | EM | F1 | Score | Dijawab % | EM ans | EM unans | Bukan substring % | VRAM muat / puncak (GiB) | detik/soal | Selisih vs Qwen3.5-2B | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-2B | 1882 | 509 | fp16 | 55,00 | 64,54 | 59,77 | 76,33 | 54,36 | 56,19 | 3,33 | 3,51 / 4,39 | 0,27 | - | pembanding |
| Gemma 4 E2B | 5104 | 2771 | fp16 | 39,67 | 40,94 | 40,30 | 11,00 | 9,74 | 95,24 | 1,67 | 9,53 / 10,14 | 0,62 | -19,47 [-27,10; -12,04] | **belum sah, lihat catatan** |
| Gemma 3 1B | 1000 | 302 | fp16 | 42,67 | 50,71 | 46,69 | 88,00 | 52,82 | 23,81 | 32,33 | 1,92 / 2,36 | 0,17 | -13,08 [-18,45; -7,44] | terbukti lebih buruk |
| Qwen3-1.7B | 1721 | 311 | fp16 | 60,33 | 67,98 | **64,16** | 54,67 | 46,15 | 86,67 | 7,33 | 3,21 / 4,38 | 0,25 | +4,39 [-1,31; +9,96] | tidak terbukti berbeda |
| Granite 4.0 1B | 1632 | 206 | bf16 | 46,00 | 54,17 | 50,09 | 84,00 | 52,82 | 33,33 | 10,33 | 3,05 / 5,80 | 1,05 | -9,68 [-15,71; -3,87] | terbukti lebih buruk |

- **Catatan Gemma 4 E2B:** keluaran sering berupa string kosong (bukan penanda `TIDAK ADA`; 3 keluaran pertama semuanya kosong). Ini
  kemungkinan artefak pipeline (dtype fp16 untuk model bf16, padding batch, atau token khusus yang dibuang saat decode), bukan kemampuan
  model, sehingga angkanya **belum dipakai** untuk menilai model. Diperiksa di notebook 15.
- Granite 4.0 1B: logit tidak finite di fp16, dijalankan di bf16 (T4 tanpa bf16 asli; 1,05 detik/soal).
- Parameter dimuat lebih kecil dari angka safetensors API untuk model Qwen (bagian vision Qwen3.5 tidak dimuat oleh kelas causal LM;
  pada Qwen3-1.7B bobot embedding dan lm_head terikat sehingga API menghitungnya dua kali: selisih 311 juta = tabel embedding).

**Model "lebih kecil" yang lebih berat di memori (diukur):** Gemma 4 E2B (2,3 miliar parameter "efektif") memakai VRAM muat 9,53 GiB,
2,7x Qwen3.5-2B (3,51 GiB). Penyebab (dari data): tabel `embed_tokens_per_layer` 2.349 juta parameter (= 4,4 GiB di fp16) ditambah
`embed_tokens` 403 juta; embedding 54,3% dari seluruh parameter. 5.104 juta x 2 byte = 9,5 GiB, cocok dengan VRAM terukur.

**Temuan:** dari model yang hasilnya sah, hanya Qwen3-1.7B yang skornya di atas pembanding (+4,39), tetapi interval memuat 0 pada 300
soal. Perbedaan perilaku: Qwen3-1.7B menjawab 54,67% soal (Qwen3.5-2B 76,33%), EM unanswerable 86,67 vs 56,19, EM answerable 46,15 vs
54,36. HIPOTESIS: keunggulannya terutama dari lebih sering menulis `TIDAK ADA`, bukan dari ekstraksi yang lebih tepat.

### Protokol Fase 3 lanjutan (`notebooks/15_m3_gemma4_check_and_full_kaggle.ipynb`, Kaggle T4, sekitar 25 menit)

- **Cek Gemma 4:** 8 soal pertama, empat kombinasi (fp16/bf16 x batch 8/1), keluaran mentah termasuk token khusus. Aturan yang ditetapkan
  sebelum run: kombinasi dengan keluaran tak-kosong terbanyak dipakai (seri: fp16 batch 8, lalu urutan di atas); bila bukan fp16 batch 8,
  300 soal diulang dengan kombinasi itu. Bila semua kombinasi kosong, Gemma 4 dicatat "tidak dapat dievaluasi dengan pipeline ini".
- **Model terbaik di validation penuh:** Qwen3-1.7B (Score tertinggi di 300 soal), prompt dan decoding sama, dibandingkan dengan 58,12
  (Qwen3.5-2B fs2 greedy, validation penuh) dengan paired bootstrap di lokal; juga dilaporkan pada 1.703 soal di luar subset pemilihan.

### Fase 3 langkah 3 — rangkuman upaya mengatasi menjawab terlalu sering (dari berkas baris M3 yang sudah ada, tanpa komputasi baru, 2026-12-21)

Skor per soal dihitung ulang dengan `src/evaluate.py`; paired bootstrap 1000x. Berkas: `outputs/m3/phase3_step3_table.csv`.

| Set | Varian (Qwen3.5-2B) | Score | Dijawab % | Selisih | Interval 95% | Verdict |
|---|---|---|---|---|---|---|
| validation 2003 | fs2 greedy (pembanding) | 58,12 | 77,23 | - | - | - |
| validation 2003 | log-prob, threshold 0 | 58,37 | 72,74 | +0,25 | [-0,50; +1,05] | tidak terbukti berbeda |
| validation 2003 | log-prob, threshold dituning (optimistis) | 63,11 | 52,47 | +4,98 | [+3,27; +6,77] | terbukti lebih baik |
| validation 2003 | log-prob, CV 5-fold per passage | **62,89** | 51,22 | **+4,77** | [+3,01; +6,60] | **terbukti lebih baik** |
| subset 300 | fs2 greedy (pembanding) | 59,77 | 76,33 | - | - | - |
| subset 300 | zero-shot | 55,75 | 87,67 | -4,02 | [-8,36; +0,42] | tidak terbukti berbeda |
| subset 300 | few-shot 3 contoh | 58,68 | 79,00 | -1,09 | [-3,26; +1,19] | tidak terbukti berbeda |
| subset 300 | beam 4 | 55,14 | 79,67 | -4,63 | [-7,46; -1,90] | terbukti lebih buruk |
| subset 300 | constrained greedy | 59,41 | 76,00 | -0,36 | [-1,70; +0,82] | tidak terbukti berbeda |
| subset 300 | constrained beam 4 | 6,14 | 100,00 | -53,63 | [-58,74; -48,16] | terbukti lebih buruk (keluaran rusak) |
| subset 300 | ganti model: Qwen3-1.7B | 64,16 | 54,67 | +4,39 | [-1,31; +9,96] | tidak terbukti berbeda |

**Temuan:** satu-satunya perbaikan yang terbukti adalah kalibrasi threshold log-prob (CV per passage: +4,77), yang menurunkan porsi
dijawab dari 77% ke 51%. Constraint ekstraktif dan variasi prompt ringan tidak terbukti membantu; beam search merugikan.
Threshold CV dipilih dari label validation (di luar fold yang dinilai), jadi angkanya perkiraan jujur tetapi tetap memakai label validation.

**LoRA/QLoRA (langkah 3d): BELUM DIJALANKAN, menunggu persetujuan.** Rencana bila disetujui: LoRA (tanpa kuantisasi; model 2B muat di T4)
pada Qwen3-1.7B, hanya `train.jsonl` (8.042 soal, target = `answers[0]` atau `TIDAK ADA`), r=16, alpha=32, dropout 0,05, target modul
atensi dan MLP, 2 epoch, batch efektif 16, lr 2e-4, lalu evaluasi greedy di validation penuh. Perkiraan kasar 1-2 jam di T4 (belum
diukur), di atas batas 1 jam sehingga perlu persetujuan.

### Hasil Fase 3 lanjutan (`notebooks/15_m3_gemma4_check_and_full_kaggle.ipynb`, Kaggle T4, 2026-12-21)

**Penyebab keluaran kosong Gemma 4 E2B (8 soal):**

| Kombinasi | Keluaran tak-kosong | Isi keluaran mentah |
|---|---|---|
| fp16, batch 8 | 1/8 | 7 soal hanya berisi token `<pad>` |
| fp16, batch 1 | 8/8 | jawaban normal diakhiri `<turn\|>` |
| bf16, batch 8 | 8/8 | normal |
| bf16, batch 1 | 8/8 | normal |

Kegagalan hanya terjadi pada kombinasi fp16 + batch dengan padding (model aslinya bf16). HIPOTESIS: overflow atau NaN di fp16 pada
posisi padding; tidak diperiksa lebih jauh. Dugaan awal bahwa mode thinking aktif **tidak benar** (0 keluaran diawali `thought`
setelah diperbaiki). Angka Gemma 4 di notebook 14 (40,30) **tidak sah** dan diganti angka berikut.

**Gemma 4 E2B, 300 soal, fp16 batch 1 (aturan pemilihan ditetapkan sebelum run):** EM 51,00, F1 61,74, Score 56,37, dijawab 87,67%,
EM answerable 61,03, EM unanswerable 32,38, bukan substring 2,33%, 0,69 detik/soal, VRAM puncak 9,68 GiB.
vs Qwen3.5-2B: -3,40 [-8,44; +1,60], tidak terbukti berbeda. vs Qwen3-1.7B: -7,79 [-13,82; -0,93], terbukti lebih buruk.

**Qwen3-1.7B, validation penuh (2003 soal), fs2 greedy:** EM 58,56, F1 68,29, **Score 63,43**, dijawab 55,62%, EM answerable 44,07,
EM unanswerable 84,33, bukan substring 9,24%, 0,26 detik/soal, VRAM puncak 4,66 GiB.

| Perbandingan dengan Qwen3.5-2B fs2 greedy | Qwen3-1.7B | Qwen3.5-2B | Selisih | Interval 95% | Verdict |
|---|---|---|---|---|---|
| seluruh validation (2003) | 63,43 | 58,12 | +5,30 | [+3,10; +7,58] | terbukti lebih baik |
| di luar 300 soal pemilihan (1703) | 63,29 | 57,83 | +5,46 | [+2,94; +7,88] | terbukti lebih baik |

### Ringkasan Fase 3 (M3)

- **Dijalankan:** 5 model terbuka (prompt fs2 sama, 300 soal sama), cek kegagalan Gemma 4, model terbaik di validation penuh, rangkuman
  upaya mengatasi menjawab terlalu sering.
- **Angka utama:** baseline 58,12. Qwen3-1.7B 63,43 (+5,30, terbukti). Qwen3.5-2B + threshold log-prob CV 62,89 (+4,77, terbukti).
- **Model:** di 300 soal Qwen3-1.7B 64,16 > Qwen3.5-2B 59,77 > Gemma 4 E2B 56,37 > Granite 4.0 1B 50,09 > Gemma 3 1B 46,69.
- **"Lebih kecil" tetapi lebih berat:** Gemma 4 E2B 9,53 GiB (muat) karena tabel embedding per-layer 2.349 juta parameter.
- **Alasan:** Qwen3-1.7B lebih sering menulis `TIDAK ADA` (dijawab 55,6% vs 77,2%), EM unanswerable 84,33; EM answerable justru lebih
  rendah. HIPOTESIS: keunggulannya terutama dari keputusan menolak, bukan ekstraksi yang lebih tepat.
- **Belum dijalankan:** LoRA/QLoRA (menunggu persetujuan); threshold log-prob pada Qwen3-1.7B.

### Protokol Fase 5 langkah 2: M3 sebagai "juri kedua" untuk keputusan no-answer M2 yang tipis (2026-12-21, HIPOTESIS)

`notebooks/16_m2_m3_judge_local.ipynb` (lokal, CPU, < 2 menit). M2 = ensemble 3 model (81,85). Juri = Qwen3-1.7B fs2 greedy (kosong =
"tidak ada jawaban"). Soal "tipis" = |diff M2| <= delta, delta dari {0; 0,25; 0,5; 1; 2; 3; 4}. Varian: (a) juri memutuskan jawab/kosong
pada soal tipis; (b) veto saja (juri kosong -> kosongkan); (c) selamatkan saja (juri menjawab -> pakai span terbaik M2). Teks jawaban
selalu dari M2. delta dipilih di separuh validation (per passage), dinilai di separuh lainnya, lalu dibalik; seed 0 utama, seed 1-4 cek
ketahanan; paired bootstrap 1000x terhadap 81,85; "tidak terbukti" bila interval memuat 0 atau |selisih| <= 0,5.
Langkah 5.1 (classifier no-answer M1 + skor M2 sebagai fitur stacking) tidak dijalankan: termasuk stacking yang ditahan.

### Hasil Fase 5 langkah 2 (`notebooks/16_m2_m3_judge_local.ipynb`, lokal, 2026-12-21)

Pembanding 81,85 tereproduksi; juri (Qwen3-1.7B) sepakat dengan keputusan jawab/kosong M2 pada 81,0% soal. Skor out-of-sample (delta
dipilih di separuh validation, dinilai di separuh lainnya), seed 0, paired bootstrap 1000x.

| Varian | Score | Selisih vs 81,85 | Interval 95% | Selisih seed 0-4 | delta terpilih (A->B / B->A) | Verdict |
|---|---|---|---|---|---|---|
| juri memutuskan | 81,72 | -0,13 | [-0,71; +0,43] | -0,13 -0,10 -0,19 -0,42 +0,11 | 1,0 / 0,25 | tidak terbukti berbeda |
| veto saja | 81,65 | -0,20 | [-0,44; +0,02] | -0,20 -0,15 -0,29 -0,27 -0,11 | 0,5 / 0 | tidak terbukti berbeda |
| selamatkan saja | 81,93 | +0,08 | [-0,45; +0,65] | +0,08 +0,07 +0,12 -0,01 +0,25 | 1,0 / 2,0 | tidak terbukti berbeda |

Angka in-sample tertinggi (optimistis, bukan hasil): selamatkan saja, delta 1,0 = 82,10 (119 soal tipis).
**Verdict:** M3 sebagai juri kedua tidak terbukti memperbaiki M2; selisih terbesar +0,08, di bawah noise 0,5. Tidak dipakai untuk submission.
Berkas: `outputs/m2_m3_judge/`.

## 2026-12-21 — Codabench Test Phase: M1 final (ranker 26 fitur + classifier D)

- Kode: `src/m1_predict.py` (konfigurasi sama dengan `notebooks/02n_m1_final_validation.ipynb`: ranker 26 fitur,
  classifier no-answer D, tau = 0,75 dari train; dilatih di train saja, test tidak dipakai untuk memilih apa pun).
  Perintah: `python -m src.m1_predict`.
- Cek reproduksi sebelum memprediksi test: EM top-1 answerable OOF train 25,96 (E8: 25,96), tau 0,75 (02n: 0,750),
  validation EM 38,54 / F1 41,07 / score 39,81 (02n: sama). Jalur skor tanpa gold untuk test (`score_unlabeled`)
  diverifikasi memberi skor dan span top-1 identik dengan `score_questions` di validation.
- Test: 1.935 soal (1.326 passage, tidak ada passage yang sama dengan train/validation); 1.218.019 kandidat;
  kategori tak dikenal 0. Prediksi `outputs/predictions/m1_final_test.csv`; `make_submission` OK, kosong 1.785
  (92,25%), terisi 150 (7,75%). ZIP `submissions/m1_final_test.zip`.
- Hasil Codabench (test phase): Score 0,2349. EM/F1 per metrik dan ID submission belum dicatat.

### Pengamatan

- Score test (23,49) jauh di bawah validation (39,81) dan di bawah baseline kosong validation (36,00).
- M1 menjawab jauh lebih sedikit soal di test (7,75%) dibanding validation (15,78%). Karena 92,25% jawaban kosong,
  hampir seluruh score berasal dari soal unanswerable yang dikosongkan; score rendah ini konsisten dengan proporsi
  unanswerable test yang jauh lebih kecil daripada validation (36,0%) dan train (44,2%). Hipotesis (belum dapat
  dicek sampai gold test dirilis): proporsi unanswerable test sekitar 20-25%.
- Jika hipotesis itu benar, keputusan no-answer M1 yang sangat konservatif (dipilih untuk komposisi train 44%
  unanswerable) merugikan di test. Tidak ada penyesuaian yang dilakukan berdasarkan test.

## 2026-12-21 — Fase 6: rekap eksperimen Fase 1-5

Baseline tiap model (validation): M1 final 26 fitur + classifier D = 39,81; M2 ensemble 3 model = 81,85; M3 Qwen3.5-2B fs2 greedy =
58,12 (seluruh validation) atau 59,77 (300 soal). Interval = paired bootstrap 95%, 1000x. Skor per soal = (EM + F1) / 2.

| Eksperimen | Alternatif yang dibandingkan | Score | Selisih vs baseline | Interval bootstrap | Verdict | Alasan singkat |
|---|---|---|---|---|---|---|
| M1: validitas CV | fold per soal / per klaster vs per passage (EM ranker) | - | -1,14 s.d. +1,11 (EM) | mayoritas memuat 0 | `per_passage` dipertahankan | kebocoran lewat passage mirip tidak terbukti |
| M1: `D+baru` (+6 fitur) | vs classifier D, seed 0 | 40,24 | +0,44 | [-0,13; +1,03] | tidak terbukti (Score); AUC +0,0086 terbukti | tambahan informasi kecil, keputusan hampir tidak berubah |
| M1: aturan `1 - q_soft_miss < t` | vs classifier D (39,90 rata-rata 3 seed) | 38,47 | -1,40 s.d. -1,52 | < 0 | terbukti lebih buruk (tetapi di atas kosong 36,00) | satu sinyal leksikal hanya menangkap sebagian |
| M1: 5 aturan similarity lain | vs classifier D | 35,94-36,30 | -1,38 s.d. -4,24 | < 0 | terbukti lebih buruk | hampir tidak pernah menjawab |
| M2 3a-1: threshold | vs 81,85 | 81,45 | -0,39 | [-0,88; +0,08] | tidak terbukti | threshold optimum tidak stabil antar belahan |
| M2 3a-2: bobot | vs 81,85 | 80,89 | -0,96 | [-1,66; -0,29] | terbukti lebih buruk | bobot mengikuti separuh tuning |
| M2 3a-3: bobot + threshold | vs 81,85 | 81,15 | -0,70 | [-1,42; -0,02] | terbukti lebih buruk | idem |
| M2 3b-1: rata-rata logit xl42+xl13 | vs 81,85 | 81,54 | -0,31 | [-0,72; +0,08] | tidak terbukti | tidak lebih baik dari rata-rata probabilitas span |
| M2 3b-2/3: logit + threshold | vs 81,85 | 81,67 | -0,18 | [-0,70; +0,30] | tidak terbukti | idem |
| M2 3c-1b: soup sendiri | vs 81,85 | 81,25 | -0,60 | [-1,26; +0,04] | tidak terbukti | setara satu model (vs xl42: +0,00) |
| M2 3c-2: soup:mdb 2:1 | vs 81,85 | 81,56 | -0,29 | [-0,79; +0,20] | tidak terbukti | soup tidak menambah keragaman |
| M2 3c-3: soup:mdb:mdb13 | vs 81,85 | 81,55 | -0,30 | [-0,86; +0,27] | tidak terbukti | idem |
| Fase 5.2: M3 memutuskan soal tipis | vs 81,85 | 81,72 | -0,13 | [-0,71; +0,43] | tidak terbukti | juri sepakat dengan M2 81,0% |
| Fase 5.2: veto saja | vs 81,85 | 81,65 | -0,20 | [-0,44; +0,02] | tidak terbukti | idem |
| Fase 5.2: selamatkan saja | vs 81,85 | 81,93 | +0,08 | [-0,45; +0,65] | tidak terbukti | di bawah noise 0,5 |
| M3: log-prob, threshold 0 | vs 58,12 | 58,37 | +0,25 | [-0,50; +1,05] | tidak terbukti | tanpa kalibrasi hampir sama |
| M3: log-prob, threshold CV | vs 58,12 | 62,89 | +4,77 | [+3,01; +6,60] | **terbukti lebih baik** | porsi dijawab turun 77% -> 51% |
| M3: constrained greedy (300) | vs 59,77 | 59,41 | -0,36 | [-1,70; +0,82] | tidak terbukti | keluaran sudah hampir selalu substring |
| M3: zero-shot / fs3 (300) | vs 59,77 | 55,75 / 58,68 | -4,02 / -1,09 | memuat 0 | tidak terbukti | - |
| M3: beam 4 (300) | vs 59,77 | 55,14 | -4,63 | [-7,46; -1,90] | terbukti lebih buruk | - |
| M3: constrained beam 4 (300) | vs 59,77 | 6,14 | -53,63 | [-58,74; -48,16] | terbukti lebih buruk | keluaran rusak |
| M3: Gemma 4 E2B (300) | vs 59,77 | 56,37 | -3,40 | [-8,44; +1,60] | tidak terbukti | fp16 batch 1; berat karena embedding per-layer |
| M3: Granite 4.0 1B (300) | vs 59,77 | 50,09 | -9,68 | [-15,71; -3,87] | terbukti lebih buruk | terlalu sering menjawab (84%) |
| M3: Gemma 3 1B (300) | vs 59,77 | 46,69 | -13,08 | [-18,45; -7,44] | terbukti lebih buruk | menjawab 88%, sering berupa kalimat |
| M3: Qwen3-1.7B (300) | vs 59,77 | 64,16 | +4,39 | [-1,31; +9,96] | tidak terbukti | dipilih untuk validation penuh |
| M3: Qwen3-1.7B (2003) | vs 58,12 | 63,43 | +5,30 | [+3,10; +7,58] | **terbukti lebih baik** | lebih sering menolak (dijawab 56%) |

**Hasil test (bukan perbandingan):** ensemble M2 3 model = 68,03 (validation 81,85). Lihat diagnosis 2026-12-18.

**Catatan pembacaan:** banyak perbandingan dilakukan pada validation yang sama, sehingga satu-dua "terbukti" bisa terjadi kebetulan;
dua perbaikan M3 yang terbukti selisihnya besar (+4,8 dan +5,3). Skor validation juga terbukti tidak mewakili skor test.

### HIPOTESIS yang belum terbukti

1. M1: kesenjangan CV-validation ranker (3,08 poin) paling banyak sekitar 28% dijelaskan passage mirip (H2); H1 dan H3 tidak diuji.
2. M1: sinyal no-answer dari kemiripan leksikal sudah hampir habis di 14 fitur; kenaikan CV > validation karena proporsi unanswerable beda.
3. M1: overlap tanpa bobot IDF memisahkan unanswerable lebih baik daripada kemiripan berbobot IDF.
4. M1 -> M2: fitur overlap M1 menambah informasi di luar skor no-answer M2 (perlu stacking; tidak dijalankan).
5. M2: permukaan Score terhadap bobot/threshold datar sehingga tuning di separuh validation mengikuti noise.
6. M2: soup tidak membantu karena induk sangat dekat; keragaman ensemble terutama dari mDeBERTa.
7. Test: penurunan 13,8 poin karena soal test dibuat berbeda, proporsi unanswerable berbeda, atau model terlalu sering menjawab.
8. M3: keunggulan Qwen3-1.7B terutama dari keputusan menolak, bukan ekstraksi.
9. M3: keluaran kosong Gemma 4 pada fp16 + batch karena overflow/NaN di posisi padding.

### BELUM DIJALANKAN

| Item | Alasan |
|---|---|
| Stacking M2 (3d) dan Fase 5.1 (fitur M1 + skor M2) | ditahan: belum ada kepastian label validation boleh melatih meta-model |
| LoRA/QLoRA M3 | perkiraan > 1 jam, jadi perlu persetujuan; sudah ditanyakan dan belum disetujui; M3 tidak menentukan peringkat test |
| Threshold log-prob pada Qwen3-1.7B | belum dijalankan; kandidat perbaikan M3 berikutnya |
| Uji lintas bahasa M1 dan fitur penanda beda bahasa | kasus terlalu sedikit (9 soal validation, 28 soal train) |
| Ablasi per fitur `D+baru`, uji H1 dan H3 | di luar protokol |
| Prediksi test M1 dan M3 | tidak diminta untuk peringkat |

### Rekomendasi konfigurasi akhir (hanya yang terbukti)

- **Submission test: ensemble M2 3 model (xl42, xl13, mdb), bobot sama, threshold 0** (sudah disubmit, ID 1130559, test 68,03). Tidak ada
  varian yang terbukti lebih baik, jadi tidak ada submission baru yang direkomendasikan.
- **M1:** ranker final 26 fitur + classifier D (39,81).
- **M3:** Qwen3-1.7B fs2 greedy (63,43). Qwen3.5-2B + threshold log-prob (62,89) sebagai hasil eksplorasi kalibrasi.

## 2026-12-21 — Fase 7 (tambahan): dua XLM-R large baru untuk ensemble — augmentasi passage panjang (A) dan span head multi-lapisan (B)

Permintaan pengguna setelah hasil test: memperkuat model. Halaman Codabench menampilkan fase test berakhir 24 Des 12.00 WIB (Timeline:
23 Des, label test dirilis 23 Des; label test tidak boleh dibuka atau dipakai sebelum submission terakhir).

**Motivasi dari validation (ensemble 81,85):** galat batas span (terlalu pendek 4,8%, terlalu panjang 4,4%, tumpang tindih 2,0%) adalah
kelompok galat terbesar (11,3%); dikosongkan padahal ada jawaban 4,7%; menjawab padahal tak ada jawaban hanya 1,6%. Pada passage >= 100
kata (n=508) "span salah total" naik dari 3,9% ke 6,7% dan skor turun seiring panjang passage (83,4 -> 75,2). Catatan: passage test juga
lebih panjang (diketahui dari teks test tanpa label); motivasi utama tetap analisis validation.

**Protokol (`notebooks/17_m2_variants_train_kaggle.ipynb`, Kaggle T4, sekitar 2 jam, disetujui pengguna):** keduanya dari
`deepset/xlm-roberta-large-squad2`, hanya `train.jsonl`, setelan sama dengan `xl42` (LR 1,5e-5, 3 epoch, batch 4 x akumulasi 8, fp16,
seed 42, epoch terbaik menurut EM validation thr 0).

- **A (`xlaug`), perubahan di data:** dengan peluang 0,5 per soal train, passage asli disambung passage train lain (pengecoh) sampai
  100-180 kata (maks 220), urutan diacak (seed 42), `answer_start` digeser dan diperiksa. Soal tanpa jawaban tetap tanpa jawaban.
  Peluang itu hanya berlaku untuk soal yang passagenya < 100 kata. Statistik data latih (dihitung sebelum training): 3072 dari 8042
  soal diaugmentasi; median passage 68 -> 122 kata; porsi >= 100 kata 24,2% -> 62,4%. Karena sebagian besar passage validation pendek,
  kenaikan skor validation keseluruhan bisa kecil meskipun membantu passage panjang.
- **B (`xlpool`), perubahan di arsitektur:** span head membaca jumlah berbobot 4 lapisan encoder terakhir (bobot softmax yang dipelajari,
  awal [0,04; 0,04; 0,04; 0,87]; parameter diskala 200 agar bisa bergerak pada LR 1,5e-5). Pemeriksaan sebelum training: gradien dengan
  dan tanpa gradient checkpointing harus sama (bila tidak: checkpointing dimatikan, batch 2 x akumulasi 16). HIPOTESIS: lapisan bawah
  menyimpan informasi posisi yang membantu batas span.

**Perbandingan (`notebooks/18_m2_variants_compare_local.ipynb`, lokal), ditetapkan sebelum run:** semua threshold 0, bobot sama, tanpa
tuning; paired bootstrap 1000x; "tidak terbukti" bila interval memuat 0 atau |selisih| <= 0,5.
A sendiri dan B sendiri vs `xl42` (81,25); ensemble {3 model + A}, {3 model + B}, {3 model + A + B} vs 81,85.

**Submission test tambahan, ditetapkan sekarang (sebelum ada hasil):** maksimal dua, yaitu {3 model + A} dan {3 model + A + B}, disubmit
apa pun hasil validationnya selama tidak "terbukti lebih buruk" dari 81,85; semua skor test dilaporkan. Tidak ada konfigurasi lain yang
disubmit berdasarkan skor test.

**Hasil training (notebook 17, Kaggle T4, output dipaste pengguna; checkpoint privat di Hugging Face):**

Pemeriksaan model B lulus: loss dan gradien dengan/tanpa checkpointing sama (beda relatif 0), muat ulang selisih logit 0.

| model (threshold 0, validation) | EM | F1 | Score | dijawab | training |
|---|---|---|---|---|---|
| `xl42` (pembanding) | | | 81,25 | | |
| A `xlaug` | 77,28 | 84,45 | 80,87 | 62,6% | 37,6 menit, 8252 window |
| B `xlpool` | 77,78 | 84,88 | 81,33 | 61,8% | 37,5 menit, 8223 window |

EM per epoch: A 75,24 / 76,64 / 77,28; B 76,54 / 77,68 / 77,88.
Bobot lapisan B setelah training (lapisan -4..-1): 0,040 / 0,040 / 0,040 / 0,880 (awal 0,043 / 0,043 / 0,043 / 0,870). Bobot hampir
tidak bergerak, jadi B praktis tetap dekat model asli. HIPOTESIS (belum diuji): lapisan terakhir memang paling berguna, atau skala
parameter 200 masih terlalu kecil pada LR ini; data ini tidak bisa membedakan keduanya.
Signifikansi dan ensemble: notebook 18.

**Hasil perbandingan (notebook 18, lokal; `outputs/m2_variants/variants_results.csv`, paired bootstrap 1000x, threshold 0, bobot sama):**

| varian | Score | pembanding | selisih | interval 95% | putusan |
|---|---|---|---|---|---|
| A sendiri | 80,87 | `xl42` 81,25 | -0,38 | [-1,28; +0,51] | tidak terbukti berbeda |
| B sendiri | 81,33 | `xl42` 81,25 | +0,08 | [-0,66; +0,82] | tidak terbukti berbeda |
| 3 model + A | 81,51 | 3 model 81,85 | -0,34 | [-0,84; +0,17] | tidak terbukti berbeda |
| 3 model + B | 81,44 | 3 model 81,85 | -0,41 | [-0,93; +0,13] | tidak terbukti berbeda |
| 3 model + A + B | 81,31 | 3 model 81,85 | -0,54 | [-1,09; +0,01] | tidak terbukti berbeda |

**Kesimpulan:** hasil negatif. Tidak ada varian yang terbukti lebih baik; ketiga ensemble baru sedikit di bawah 81,85. Konfigurasi utama
tetap ensemble 3 model.

Passage >= 100 kata (n=508, angka titik tanpa uji signifikansi): A sendiri 78,41, yaitu +1,41 dari `xl42`; dari selisih keseluruhan
berarti sekitar -1,0 pada passage < 100 kata. Jadi A menukar passage pendek dengan passage panjang. Keuntungan itu tidak muncul di
ensemble (3 model + A pada passage panjang: -0,27).

Jenis galat (`variants_error_types.csv`), dibanding `xl42`: A lebih jarang mengosongkan padahal ada jawaban (81 vs 94) tetapi lebih
sering menjawab padahal tak ada (53 vs 38). B: mengosongkan 85 vs 94, "terlalu panjang" 97 vs 89. Galat batas span tidak berkurang
berarti pada keduanya, padahal itu sasaran B.

HIPOTESIS (belum diuji) mengapa ensemble tidak naik: model baru berasal dari pretrained yang sama dengan `xl42` sehingga galatnya
berkorelasi, dan menambah XLM-R large mengecilkan porsi mDeBERTa (1/3 -> 1/4 -> 1/5).

**Submission test:** sesuai protokol, {3 model + A} dan {3 model + A + B} disubmit karena tidak "terbukti lebih buruk". Berbeda dari
submission 68,03 pada 75 dan 93 dari 1935 jawaban (`submissions/m2_ens4_xlaug_thr0_test.zip`, `m2_ens5_xlaug_xlpool_thr0_test.zip`).
Skor test: menunggu.

## 2026-12-22 — Fase 8: apakah M1, M2, M3 saling melengkapi? (validation, tanpa training)

**Protokol (ditulis sebelum dihitung; `notebooks/19_m1_m2_m3_complement_local.ipynb`, lokal, < 1 menit).** M1 = 26 fitur + classifier D
(39,81), M2 = ensemble 3 model (81,85), M3 = Qwen3-1.7B fs2 greedy (63,43).
1. Diagnostik: jumlah soal yang salah di M2 tetapi benar di M1/M3; skor per jenis pertanyaan, per bisa/tidak bisa dijawab, per panjang
   passage. "Oracle" (pilih jawaban terbaik per soal memakai label) hanya sebagai batas atas, bukan hasil.
2. Aturan gabung tanpa parameter, dibandingkan dengan M2 (paired bootstrap 1000x, noise 0,5), dipakai bila M1 dan M3 sama (setelah
   normalisasi) tetapi berbeda dari M2: (a) voting mayoritas: ikuti mereka; (b) hanya bila mereka menjawab; (c) hanya bila mereka kosong.

### Hasil Fase 8 (2026-12-22; kode notebook 19 dijalankan sebagai skrip dari CSV prediksi)

Skor tereproduksi: M1 39,81, M2 81,85, M3 63,43. Dari 432 soal yang tidak persis benar di M2: M1 persis benar 34, M3 84, salah satunya
98. Sebaliknya M2 benar sementara M1 salah 833, M3 salah 482. Batas atas oracle (memakai label, tidak bisa dicapai): M2+M1 83,58;
M2+M3 85,99; ketiganya 86,69.

| aturan (M1 = M3, berbeda dari M2) | soal diubah | lebih baik / lebih buruk | Score | selisih vs 81,85 | interval 95% | putusan |
|---|---|---|---|---|---|---|
| (a) voting mayoritas | 216 | 22 / 177 | 75,58 | -6,27 | [-7,54; -5,06] | terbukti lebih buruk |
| (b) hanya bila M1=M3 menjawab | 8 | 7 / 1 | 82,02 | +0,17 | [-0,02; +0,39] | tidak terbukti berbeda |
| (c) hanya bila M1=M3 kosong | 208 | 15 / 176 | 75,41 | -6,44 | [-7,68; -5,29] | terbukti lebih buruk |

Per jenis pertanyaan M2 tertinggi di semua kelompok kecuali "mengapa" (M3 73,1 vs M2 71,7; n=26), terlalu kecil untuk dijadikan aturan.
Pada soal tak terjawab M1 96,4 vs M2 95,6, tetapi M1 hanya 8,0 pada soal terjawab (hampir selalu kosong), sehingga "M1 dan M3 sama-sama
kosong" bukan pengecekan yang berarti. Kesimpulan: M1/M3 kadang benar saat M2 salah, tetapi tanpa label tidak ada aturan sederhana yang
memanfaatkannya secara terbukti. Aturan (b) tidak diterapkan ke test (hanya 8 dari 2003 soal; butuh inferensi M1 dan M3 di test).

### Hasil test Fase 7 (Codabench, output dipaste pengguna, 2026-12-22)

| submission | ID | EM | F1 | Score | selisih vs 68,03 |
|---|---|---|---|---|---|
| 3 model + A (`m2_ens4_xlaug_thr0_test.zip`) | 1141143 | 63,67 | 71,97 | 67,82 | -0,21 |
| 3 model + A + B | | menunggu | | | |

Arah sama dengan validation (-0,34). Skor terbaik tetap 68,03. Di papan peringkat saat itu skor teratas 83,9, beberapa tim di 77-82 dan
beberapa lain di 68-71. Cara tim lain mencapai skor tinggi tidak diketahui.

## 2026-12-22 — Fase 9: data eksternal (pemeriksaan kebocoran dan SQuAD terjemahan Indonesia)

**Aturan:** dokumen Proyek Akhir bagian 5 mengizinkan "dataset eksternal ... selama penggunaannya didokumentasikan"; gold answer test
dilarang dipakai. Dokumen bagian 4.3 juga menyebut **skor terakhir** saat leaderboard ditutup yang dikonversi, sedangkan halaman
Codabench menyebut terbaik dan yang dipilih; aman untuk keduanya: submission terakhir = model terbaik.

**Temuan kebocoran (hanya teks passage dan soal; jawaban data publik tidak dibandingkan dengan test dan tidak dipakai).**
Normalisasi huruf kecil tanpa tanda baca. Revisi: `rifkiaputri/idk-mrc` 6c6b552 (CC BY 4.0), `google-research-datasets/tydiqa`
da78f23 secondary_task bahasa Indonesia (Apache-2.0).
- **891 dari 1935 soal test (46%) ada persis (passage + soal) di IDK-MRC/TyDiQA**, yang jawabannya publik. Median soal 5 kata, passage 66.
- 1044 soal lainnya: median soal 13 kata, passage 126 kata; contoh menyebut kejadian 2026. HIPOTESIS: ditulis baru untuk kompetisi ini.
- Train/validation proyek juga berasal dari data yang sama. Setelah dibuang yang sudah ada di proyek dan yang bersinggungan dengan
  test/validation (8 kata berurutan atau soal sama), data IDK-MRC + TyDiQA yang benar-benar baru hanya **7 soal**. Keduanya tidak dipakai.
- Model yang sudah disubmit hanya dilatih di `train.jsonl`, sehingga tidak terpengaruh.

**SQuAD-ID:** `rahmanfadhil/squad_v2_id` e4cd8ce (terjemahan SQuAD 2.0; lisensi terjemahan tidak disebut, SQuAD asli CC BY-SA 4.0).
Cacat: semua 130.318 soal berisi jawaban, termasuk yang aslinya tanpa jawaban. Dipulihkan lewat id dari `rajpurkar/squad_v2` 3ffb306
(semua id cocok; 43.497 = 33,4% tanpa jawaban). 74 soal bersinggungan dengan test/validation dibuang.

**Protokol (ditetapkan sebelum training; `notebooks/20_m2_squadid_train_kaggle.ipynb`, T4, perkiraan sekitar 2 jam):** XLM-R large
`deepset` SQuAD2. Tahap 1: sampel acak 40.000 soal SQuAD-ID bersih (seed 42), 1 epoch. Tahap 2: `train.jsonl`, 3 epoch, setelan sama
dengan `xl42`, epoch terbaik menurut EM validation. Model = `xlsq`.
**Perbandingan (`notebooks/21_m2_squadid_compare_local.ipynb`):** threshold 0, bobot sama, paired bootstrap; `xlsq` vs `xl42` 81,25 dan
{xl42, xl13, mdb, xlsq} vs 81,85. File submission test dibuat bila Score ensemble baru > 81,85. Catatan: validation berisi soal pendek
gaya IDK-MRC sehingga tidak mewakili 1044 soal test yang baru.

### Hasil training Fase 9 (notebook 20, Kaggle T4; output dipaste pengguna; checkpoint privat di Hugging Face)

Pemeriksaan kebocoran di Kaggle sama dengan lokal: 891 dari 1935 soal test ada persis di IDK-MRC/TyDiQA (median soal 5 kata, passage 66);
1044 sisanya median soal 13 kata, passage 126. SQuAD-ID: 130.318 soal, dibuang 74 (bersinggungan dengan test/validation) dan 15
(kosong/soal terlalu panjang), bersih 130.229, dipakai 40.000 (33,3% tanpa jawaban, median passage 99 kata, soal 8 kata).

| tahap | window | waktu | validation (threshold 0) |
|---|---|---|---|
| 1: SQuAD-ID 40.000 soal, 1 epoch | 40.546 | 59,5 menit | EM 62,41, F1 71,23 (Score 66,82) |
| 2: `train.jsonl`, epoch 1 / 2 / 3 | 8.223 | 37,7 menit | EM 76,19 / 76,73 / 76,88 |
| `xlsq` (epoch 3) | | | EM 76,88, F1 83,90, **Score 80,39**, dijawab 60,8% |

`xlsq` sendiri 80,39 vs `xl42` 81,25 (-0,86): lebih rendah. Perbandingan bootstrap dan ensemble: notebook 21.

### Hasil perbandingan Fase 9 (notebook 21, lokal; paired bootstrap 1000x, threshold 0, bobot sama)

| varian | Score | pembanding | selisih | interval 95% | putusan | >= 100 kata: Score / selisih |
|---|---|---|---|---|---|---|
| `xlsq` sendiri | 80,39 | `xl42` 81,25 | -0,85 | [-1,71; +0,01] | tidak terbukti berbeda | 77,14 / +0,13 |
| 3 model + `xlsq` | 81,54 | 3 model 81,85 | -0,31 | [-0,87; +0,24] | tidak terbukti berbeda | 77,85 / +0,28 |

Jenis galat (`outputs/m2_squadid/variants_error_types.csv`): `xlsq` sendiri lebih sering mengosongkan padahal ada jawaban (105 vs 94 di
`xl42`) dan lebih sedikit benar persis (860 vs 874). Ensemble baru tidak mengurangi galat batas span (terlalu pendek 99 vs 97).
Karena ensemble 81,54 tidak di atas 81,85, file submission test **tidak dibuat** sesuai protokol.

**Kesimpulan Fase 9:** hasil negatif. Data eksternal yang tersedia untuk bahasa Indonesia dan aman dari kebocoran (SQuAD-ID) tidak
menaikkan skor validation, dan pada passage >= 100 kata selisihnya kecil (+0,13 dan +0,28; tanpa uji signifikansi). Penyebab
(terjemahan mesin kasar, atau validation tidak mewakili 1044 soal test yang baru) tidak dapat dibedakan dengan data ini: HIPOTESIS.
Seluruh Fase 7-9 tidak menghasilkan konfigurasi yang lebih baik dari ensemble 3 model (validation 81,85; test 68,03).

## 2026-12-23 — Codabench Test Phase: M3-b (Qwen2.5-7B-Instruct 4-bit, 4-shot, threshold dituning)

- Notebook: `notebooks/08b_m3_llm_4bit_test.ipynb` (prediksi test saja; kode `src/m3_llm_4bit.py`, sama dengan run
  validation 2026-12-05 di luar docstring). Dijalankan di Kaggle (GPU T4), dataset `shofie/pbm-mrc-m3-test`.
- Konfigurasi dikunci dari validation sebelum test diprediksi: 4 contoh few-shot sama (qa_8672aeb5b42864536cbd,
  qa_0c5b72a8abf02543dc9c, qa_f0f4d811aa1c9c23d83c, qa_2812d7d82cb6ac77af65), threshold NULL 12,172932706056898.
  Cek reproduksi: `raw_validation.jsonl` run 2026-12-05 dengan kode sekarang memberi thr0 63,38 dan tuned 65,54.
- Test 1.935 soal; `make_submission` OK untuk kedua ZIP:
  - tuned (`m3_qwen2.5-7b-instruct_4shot_tuned_test.zip`): kosong 637 (32,92%), terisi 1.298; semua jawaban
    terisi adalah substring context.
  - thr0 (`m3_qwen2.5-7b-instruct_4shot_thr0_test.zip`): kosong 370 (19,12%). Tidak disubmit sebagai hasil utama.
- Hasil Codabench (test phase), tuned: Score 0,6581. EM/F1 per metrik dan ID submission belum dicatat.

### Pengamatan

- Score test (65,81) setara dengan validation (65,54; +0,27), berbeda dengan M2 (81,85 → 68,03) dan M1
  (39,81 → 23,49). Selisih M2 − M3 menyempit dari 16,31 (validation) menjadi 2,22 (test).
- Porsi jawaban kosong M3 turun dari 44,98% (validation) ke 32,92% (test), pola yang mirip M2 (39,14% → 33,70%).
- Dugaan (belum diuji): M1/M2 dilatih pada distribusi train sehingga lebih peka terhadap soal dan passage test yang
  lebih panjang, sedangkan M3 hanya memakai 4 contoh. Hanya satu submission; tanpa label test interval
  kepercayaan tidak bisa dihitung. Tidak ada penyesuaian yang dilakukan berdasarkan test.

## 2026-12-23 — M3-ft: QLoRA fine-tuning Qwen2.5-7B-Instruct di train (protokol, ditulis sebelum run)

**Motivasi.** M3-b (few-shot, tanpa training) 65,54 di validation; analisis galat: jawaban terlalu panjang dibanding
konvensi anotasi dan terlalu sering menjawab. Keduanya konvensi format dan kalibrasi yang bisa dipelajari dari
8.042 contoh train, sedangkan 4 contoh few-shot tidak cukup. LoRA/QLoRA M3 ada di daftar "belum dijalankan" Fase 6.
Di test M3-b tidak turun (65,81) sementara M2 turun 13,8; HIPOTESIS: fine-tuning di train bisa menaikkan validation
tetapi mengurangi ketahanan itu, karena model belajar gaya soal train.

**Kode.** `src/m3_qlora.py` (training; prompt, `NULL`, generasi, post-processing dari `src/m3_llm_4bit.py`),
`notebooks/22_m3_qlora_kaggle.ipynb` (Kaggle T4). Cek CPU dengan Qwen2.5-0.5B-Instruct (`python -m src.m3_qlora smoke`):
label = token target persis, logit `logits_to_keep` = logit penuh (selisih 0), loss turun saat overfit satu batch,
adapter tersimpan, generasi zero-shot + `p_noans` jalan. Simulasi CPU bagian evaluasi/submission notebook dengan
output palsu: 4 ZIP lolos `make_submission`.

**Setelan (dikunci sekarang).**
- Data latih: `train.jsonl` saja. Prompt = prompt M3-b tanpa contoh few-shot; target = teks gold pertama atau `NULL`,
  diakhiri `<|im_end|>`; loss hanya di token target. Contoh > 2048 token dibuang (dengan tokenizer Qwen2.5: 0).
  Token per contoh median 424, p95 636; total 3,57 juta token.
- Qwen2.5-7B-Instruct 4-bit NF4 (fp16 compute), LoRA r 16, alpha 32, dropout 0,05, semua proyeksi linear
  (q, k, v, o, gate, up, down); adapter fp32; gradient checkpointing.
- 1 epoch, AdamW LR 2e-4 (warmup 3% lalu cosine), weight decay 0, clip 1,0, batch efektif >= 16 soal
  (micro-batch berpanjang mirip, <= 4096 token), seed 42; sekitar 415 step.
- Batas waktu training 3 jam: kecepatan diukur pada 10 step pertama; bila 1 epoch diperkirakan > 3 jam, step dipotong
  agar muat (step sudah diacak, jadi yang dibuang subset acak) dan porsi data dicatat.
- Inferensi: zero-shot, greedy, `max_new_tokens` 64, `p_noans` dari token pertama, `snap_to_context`.
  Versi utama **tanpa** `trim_span` (model belajar gaya gold); dengan `trim_span` sebagai ablation.
- Threshold: `best_threshold` di validation penuh (sama dengan M3-b); CV 5-fold per passage dilaporkan sebagai
  perkiraan tanpa bias tuning.

**Perbandingan (lokal, setelah run).** Paired bootstrap 1000x (`src/paired_bootstrap.py`), noise 0,5:
M3-ft (threshold dituning) vs M3-b dituning (65,54) dan vs Qwen3-1.7B (63,43); juga skor passage >= 100 kata.

**Aturan submission test (dikunci sekarang).** ZIP M3-ft *tuned* disubmit sekali sebagai entri M3 hanya jika
M3-ft terbukti lebih baik dari M3-b di validation; skor test dilaporkan apa pun hasilnya. ZIP thr0 tidak disubmit.
Submission **terakhir** sebelum fase ditutup tetap ensemble M2 3 model (ID 1130559, test 68,03), kecuali ada
konfigurasi yang terbukti lebih baik dari 81,85 di validation. Tidak ada pilihan yang dibuat dari skor test.

### Hasil M3-ft (Kaggle T4, kernel `shofie/22-m3-qlora-kaggle` v1, selesai 2026-12-23 07:02)

- Training: 8.034 contoh (8 dibuang > 2048 token), 40,4 juta parameter LoRA. Perkiraan 1 epoch 3,83 jam > batas 3 jam,
  jadi step dipotong 417 -> 326 (sesuai protokol): **6.284 soal = 78% train**, 177,9 menit. Loss 0,40 (step 10) ->
  sekitar 0,08-0,14 di akhir; tidak ada step dengan loss tak hingga; memori GPU puncak 6,5 GB.
- Inferensi validation dan test masing-masing sekitar 33 menit (batch 16, zero-shot).
- Skor dihitung ulang lokal dari `raw_validation.jsonl` (CSV kernel = hasil hitung ulang).

| konfigurasi (validation) | EM | F1 | Score | EM answerable | EM unanswerable | dijawab |
|---|---|---|---|---|---|---|
| tanpa trim, threshold 0 | 76,14 | 82,89 | 79,51 | 66,61 | 93,07 | 62,3% |
| **tanpa trim, threshold 0,454 (dituning; utama)** | 76,39 | 83,12 | **79,75** | 66,15 | 94,59 | 59,5% |
| tanpa trim, CV 5-fold (perkiraan jujur) | 76,29 | 83,04 | 79,66 | 66,15 | 94,31 | 59,7% |
| dengan `trim_span`, dituning (ablation) | 76,29 | 83,05 | 79,67 | 65,99 | 94,59 | 59,5% |

Paired bootstrap 1000x (M3-ft dituning dikurangi pembanding; noise 0,5):

| pembanding | Score | selisih | interval 95% | putusan |
|---|---|---|---|---|
| M3-b dituning | 65,54 | +14,21 | [+12,47; +16,08] | **terbukti lebih baik** |
| M3-b threshold 0 | 63,38 | +16,37 | [+14,42; +18,19] | terbukti lebih baik |
| Qwen3-1.7B fs2 | 63,43 | +16,32 | [+14,46; +18,20] | terbukti lebih baik |
| M2 XLM-R large `xl42` (tunggal) | 81,25 | -1,50 | [-2,86; +0,00] | tidak terbukti berbeda |

Per panjang passage (angka titik, tanpa uji): < 50 kata 80,74 (M3-b 67,69; `xl42` 83,63); 50-99 80,33 (65,08; 82,11);
100-149 76,74 (65,02; 78,44); >= 150 kata (n=164) 79,36 (61,81; 74,01). Median panjang jawaban = gold (2 kata).

**Test.** `make_submission` OK; kosong 742 (38,35%), semua jawaban terisi substring context; berbeda dari ZIP M3-b test
pada 772 dari 1.935 soal. Sesuai protokol, M3-ft terbukti lebih baik dari M3-b, jadi ZIP
`m3ft_qwen2.5-7b-instruct_qlora_tuned_test.zip` memenuhi syarat untuk disubmit sebagai entri M3. Disubmit 2026-12-23.
- Hasil Codabench (test phase): **Score 0,6829**. EM/F1 per metrik dan ID submission belum dicatat.

### Pengamatan

- Fine-tuning menutup sebagian besar jarak M3 ke M2: 65,54 -> 79,75 (M2 ensemble 81,85; `xl42` 81,25), padahal hanya
  78% train dan 1 epoch. Kenaikan terbesar ada di soal answerable (konvensi batas span) dan unanswerable (kalibrasi).
- Threshold hampir tidak berpengaruh (0,454; +0,24 vs threshold 0): model hasil fine-tuning sudah terkalibrasi untuk
  keputusan menjawab, berbeda dengan M3-b (threshold 12,17; +2,16).
- `trim_span` tidak lagi membantu (-0,08), sesuai dugaan bahwa model sudah belajar gaya span gold.
- Pada passage >= 150 kata M3-ft di atas `xl42` (79,36 vs 74,01; n=164, tanpa uji signifikansi). HIPOTESIS: LLM
  dengan konteks penuh tidak terganggu pemotongan window/stride seperti model encoder.
- Test: M3-ft 68,29 vs validation 79,75 (-11,46). M3-ft ikut turun di test seperti M2 (81,85 -> 68,03, -13,82), berbeda
  dengan M3-b yang tidak turun (65,54 -> 65,81). Ini sesuai hipotesis di protokol: fine-tuning di train menaikkan skor
  (test +2,48 dari M3-b) tetapi mengurangi ketahanan terhadap pergeseran distribusi. HIPOTESIS, belum diuji tanpa label.
- M3-ft 68,29 vs M2 ensemble 68,03: +0,26 di test. Satu submission per model dan tanpa label test, jadi selisih ini
  tidak bisa diuji dan kemungkinan di bawah noise; di validation M2 lebih tinggi (81,85 vs 79,75).

## 2026-12-23 — M2: cek pemotongan window dan saling-melengkapi M2 x M3-ft (lokal, tanpa training)

**1. Apakah input test lebih sering terpotong window M2 (max_length 384, stride 128)?** Token (soal + context):

| tokenizer | split | median | p90 | > 384 token | > 512 token |
|---|---|---|---|---|---|
| XLM-R (`deepset/xlm-roberta-large-squad2`) | train / validation / test | 120 / 122 / 178 | 225 / 236 / 287 | 1,2% / 1,3% / 1,4% | 0,4% / 0,5% / 0,1% |
| mDeBERTa-v3-base | train / validation / test | 142 / 145 / 218 | 268 / 278 / 357 | 2,6% / 2,9% / 7,4% | 0,8% / 0,8% / 0,9% |

Kesimpulan: input test memang lebih panjang (median +46% token untuk XLM-R), tetapi hanya 1,4% yang melebihi window
XLM-R. Pemotongan window **tidak** menjelaskan penurunan M2 di test (-13,8); menaikkan max_length tidak dicoba.

**2. M2 `xl42` (81,25) x M3-ft (79,75) di validation.** Hanya `xl42` yang prediksinya ada di repo (ensemble 3 model tidak).
Setuju (setelah normalisasi) 80,7% soal, skor saat setuju 89,41. Batas atas oracle (memakai label) 86,57.
Saat berbeda (n=386): `xl42` 47,05 vs M3-ft 39,29. M2 kosong & M3 menjawab n=58 (43,10 vs 40,04); M2 menjawab & M3
kosong n=109 (50,00 vs 22,02); keduanya menjawab beda n=219 (46,64 vs 47,68).

| aturan gabung (tanpa parameter) | Score | selisih vs `xl42` | interval 95% | putusan |
|---|---|---|---|---|
| (a) M2 kosong & M3 menjawab -> M3 | 81,16 | -0,09 | [-0,71; +0,57] | tidak terbukti berbeda |
| (b) M2 menjawab & M3 kosong -> kosong | 79,72 | -1,52 | [-2,28; -0,69] | terbukti lebih buruk |
| (c) keduanya menjawab beda -> M3 | 81,36 | +0,11 | [-0,72; +1,11] | tidak terbukti berbeda |

Kesimpulan: sama dengan Fase 8, ruang oracle besar (+5,3) tetapi aturan berbasis teks jawaban saja tidak memanfaatkannya.
Pemilih yang memakai skor keyakinan (prob span M2, `p_noans` M3-ft) belum dicoba karena skor M2 tidak ada di repo dan
butuh meta-model yang dilatih di validation.

## 2026-12-23 — M3-ft14: QLoRA Qwen2.5-14B-Instruct (protokol, ditulis sebelum run)

**Motivasi.** Pada run 7B, loss turun 0,40 -> 0,14 dalam 40 step pertama (~640 soal) lalu datar 0,08-0,14 sampai step 326:
konvensi span dan keputusan `NULL` terserap dari sedikit contoh. HIPOTESIS: sisa galat lebih banyak soal pemahaman bacaan,
sehingga model lebih besar dengan data lebih sedikit bisa lebih baik dari 7B dengan 78% train.

**Setelan.** Sama dengan M3-ft 7B (kode `src/m3_qlora.py`, notebook `notebooks/23_m3_qlora14b_kaggle.ipynb`), kecuali:
model `Qwen/Qwen2.5-14B-Instruct` (4-bit NF4); batas waktu training **2,5 jam** (perkiraan 1 epoch ~7,5 jam di T4, jadi
diperkirakan hanya ~30% train, subset acak sesuai aturan potong step); micro-batch training <= 2048 token (batch efektif
tetap >= 16 soal, ~454 step direncanakan); batch generasi 8. Threshold, `trim_span` (mati), dan evaluasi sama.

**Perbandingan.** Paired bootstrap 1000x, noise 0,5: M3-ft14 dituning vs M3-ft 7B dituning (79,75).

**Aturan submission test (dikunci sekarang).** ZIP M3-ft14 *tuned* disubmit hanya jika terbukti lebih baik dari M3-ft 7B
di validation. Keputusan submission terakhir tidak dibuat dari skor test M3-ft14.

## 2026-12-23 — M3-ft14: hasil (Kaggle T4, kernel `shofie/23-m3-qlora14b-kaggle` v1)

**Training.** 156 dari 454 step direncanakan (2756 dari 8034 soal train, 34%), 159,3 menit, memori GPU puncak 8,7 GB,
0 step loss tak hingga. Loss sekitar 0,09-0,21 dari step 50 sampai akhir (7B: 0,08-0,14). Inference ~65 menit per split.

**Validation (n = 2003).**

| Konfigurasi | Threshold | EM | F1 | Score | Score answerable | Score unanswerable |
|---|---|---|---|---|---|---|
| M3-ft14 thr0 | 0 | 74,09 | 81,45 | 77,77 | 68,08 | 95,01 |
| M3-ft14 dituning | 0,244 | 74,24 | 81,60 | 77,92 | 67,92 | 95,70 |
| M3-ft 7B dituning (pembanding) | 0,454 | 76,39 | 83,12 | 79,75 | 71,40 | 94,59 |

Threshold per fold CV: [0,346; 0,244; 0,228; 0,244; 0,286]. Passage >= 100 kata (n = 508): 76,14 (dituning).

**Bootstrap (1000x, noise 0,5).** M3-ft14 dituning vs M3-ft 7B dituning: −1,83 [−3,11; −0,57], **terbukti lebih buruk**.
M3-ft14 thr0 vs 7B: −1,98 [−3,26; −0,76], terbukti lebih buruk.

**Kesimpulan.** HIPOTESIS ditolak: 14B dengan 34% data tidak mengalahkan 7B dengan 78% data. Penurunan seluruhnya di soal
answerable (−3,5 poin), sedangkan unanswerable sedikit naik. Dugaan (belum diuji): ketepatan batas span masih bertambah
dengan data, jadi penghematan data tidak terbayar oleh model yang lebih besar dalam batas waktu T4. Sesuai aturan yang dikunci,
ZIP test M3-ft14 **tidak disubmit**. M3 final tetap M3-ft 7B (validation 79,75, test 68,29). Test M3-ft14 dituning:
734 kosong dari 1935 (37,93%), disimpan di scratch saja, tidak dipakai.

**Penyimpangan dari aturan submission (dicatat 2026-12-23).** Atas keputusan Shofie, ZIP test M3-ft14 dituning tetap
disubmit ke Codabench walaupun di validation terbukti lebih buruk dari 7B. Karena Codabench memakai submission terakhir
tiap anggota, jika skor test M3-ft14 di bawah 68,29 ZIP M3-ft 7B disubmit ulang. Skor test ini bukan dasar pemilihan
model.

## 2026-12-23 — M3-ft14c: lanjutan training M3-ft14 di soal yang belum dilihat (protokol, ditulis sebelum run)

**Motivasi.** M3-ft14 hanya melihat 34% train, dan seluruh penurunan vs 7B ada di soal answerable. HIPOTESIS: dengan
tambahan data, 14B menyusul atau melewati 7B.

**Setelan.** Kode `src/m3_qlora.py` (parameter baru `init_adapter` di `load_for_training` dan `start_step` di `train`),
notebook `notebooks/24_m3_qlora14b_cont_kaggle.ipynb`. Adapter M3-ft14 dimuat dan dilatih lagi. Rencana step dibuat ulang
dengan seed dan micro-batch yang sama; 156 step pertama (2756 soal yang sudah dilihat, dicek dengan assert) dilewati,
jadi lanjutan hanya memakai soal baru. Jadwal LR baru: LR 1e-4 (setengah dari run awal, karena adapter sudah terlatih),
warmup 3% + cosine, batas waktu 2,5 jam (perkiraan ~150 step lagi, total ~68% train). Lainnya sama dengan M3-ft14.

**Perbandingan.** Paired bootstrap 1000x, noise 0,5: M3-ft14c dituning vs M3-ft 7B dituning (79,75), dan vs M3-ft14
dituning (77,92).

**Aturan submission test (dikunci sekarang).** ZIP M3-ft14c dituning disarankan disubmit hanya jika terbukti lebih baik
dari M3-ft 7B di validation.

## 2026-12-23 — M2-tv: ensemble 3 model dilatih di train + validation (protokol, ditulis sebelum run)

**Bukti awal (run 2026-12-05 yang belum tercatat; kernel `shofie/pbm-m2-trainval-ab`).** Validation dibelah dua per passage
(`src/m2_trainval.py`). XLM-R large (resep `xl42`, model akhir epoch 3) dilatih di train + belahan A (9018 soal) dan dinilai di
belahan B (n = 1027), dibandingkan dengan `xl42` (train saja) di belahan yang sama:

| model | EM | F1 | Score | passage >= 100 kata (n = 248) |
|---|---|---|---|---|
| train + A | 77,90 | 85,00 | 81,45 | 76,23 |
| `xl42` (train saja) | 77,22 | 84,05 | 80,63 | 74,22 |

Paired bootstrap 1000x: Score +0,81 [-0,40; +2,04], EM +0,68 [-0,68; +1,95], **tidak terbukti berbeda**. Catatan: epoch `xl42`
dipilih memakai seluruh validation (termasuk B), jadi pembanding sedikit diuntungkan.

**Setelan.** `src/m2_full.py`, `notebooks/25_m2_trainval_kaggle.ipynb` (Kaggle T4 x2). Tiga anggota ensemble yang sama (`xl42`, `xl13`,
`mdb`) dengan resep yang sama, dilatih ulang di train + seluruh validation (10.045 soal), model akhir epoch 3, bobot sama rata,
threshold 0. Tidak ada yang dituning.

**Keterbatasan.** Validation ikut dilatih, jadi konfigurasi ini tidak punya skor validation yang sah. HIPOTESIS: tambahan 25% data
menaikkan skor test sedikit; penyebab utama penurunan test (pergeseran distribusi) tidak ditangani.

**Aturan submission test (dikunci sekarang).** Hanya {`xl42`, `xl13`, `mdb`} M2-tv yang menjadi kandidat, disubmit paling banyak satu
kali; skor test dilaporkan apa pun hasilnya. Varian `xl2` (tanpa mDeBERTa) hanya cadangan bila `mdb` gagal dilatih.

### Hasil M2-tv (Kaggle T4 x2, kernel `shofie/25-m2-trainval-kaggle` v1, selesai 2026-12-23 22:20)

- Training 10.045 soal, 3 epoch: `xl42` 43,3 menit, `xl13` 43,5 menit, `mdb` 20,5 menit; train loss 0,552 / 0,555 / 0,557.
- EM di validation 90,41 / 89,92 / 88,77: validation ikut dilatih, jadi hanya cek pipeline, **bukan** performa.
- Test: `make_submission` OK (1935 baris, semua jawaban substring context), kosong 599 (30,96%). Prediksi ensemble 3 model lama tidak
  ada di repo, jadi dibandingkan dengan {3 model + A} (test 67,82; kosong 653): 205 jawaban berbeda (10,6%), 80 di antaranya
  lama kosong -> baru terisi, 26 lama terisi -> baru kosong.
- Berkas: `outputs/m2_trainval/`, `submissions/m2tv_ens3_thr0_test.zip`. Skor test: belum disubmit.
- Izin memakai validation untuk training model final: sudah diperoleh (disampaikan Shofie, 2026-12-23; pemberi izin dan
  bentuk konfirmasinya perlu dilengkapi di sini). Laporan harus menyebut M2-tv dilatih di train + validation.

# M1: ablation fitur, fitur baru, dan keputusan no-answer

Ringkasan eksperimen E0-E9 di `reports/experiments.md` (rincian per eksperimen, protokol, dan seluruh hasil negatif ada di sana).
Kode: `src/m1_cv.py`, `src/m1_newfeat.py`, `src/m1_noans.py`, `src/m1_figures.py`; notebook `02i`-`02n`; tabel hasil di
`outputs/m1_ablation/`; figur di `outputs/figures/07`-`10`.

## 1. Pendekatan M1 dan protokol

M1 = pipeline berbasis fitur untuk soal berbahasa Indonesia format SQuAD 2.0: (1) TF-IDF memilih 3 kalimat teratas
dari passage (IDF dari train), (2) semua rentang 1-30 kata di kalimat itu menjadi kandidat jawaban, (3) ranker
HistGradientBoosting memberi skor P(kandidat benar) dari fitur kandidat, (4) keputusan menjawab atau mengosongkan.

Protokol ablation (selengkapnya di `experiments.md`):

- Semua model dilatih di **train saja**; validation hanya untuk evaluasi akhir. Konfigurasi dipilih lewat CV 5-fold per
  passage di train, lalu dievaluasi **sekali** di validation.
- Data latih ranker = semua kandidat positif + 50 negatif acak per soal; evaluasi di fold uji memakai **semua** kandidat soal
  answerable. Metrik: EM, F1, hit@3 (jawaban benar ada di 3 kandidat teratas) pada soal answerable, rata-rata ± simpangan baku
  antar fold.
- **Noise R = 0,91 poin EM**: rentang EM CV baseline antar tiga seed sampling negatif (18,88; 19,79; 19,52). Selisih ≤ R
  dianggap tidak berbeda nyata. Hasil yang melewati R diulang pada seed 1 dan 2.
- Label kandidat memakai normalisasi evaluator saat ini (tanda baca Unicode menjadi spasi). Akibatnya tabel latih punya 45
  positif lebih banyak daripada `m1_train_rows.pkl` lama (4.530 vs 4.485), dan baseline di sini sedikit berbeda dari 02g.
  Reproduksi tabel lama dengan label lama identik (406.003 baris, 22 fitur).

## 2. Definisi fitur

### 2.1 Fitur baseline (22 fitur, 6 kelompok)

| kelompok | fitur | definisi |
|---|---|---|
| G1 tipe jawaban | `qword` | kata tanya pertama di soal (dinormalisasi; "lainnya" jika tidak ada) |
| | `cand_type` | tipe kandidat berbasis aturan: tanggal/tahun, angka, angka+satuan, nama/entitas (huruf awal kapital), frasa lain |
| | `qword_type` | gabungan `qword` dan `cand_type` |
| G2 skor retrieval | `sent_rank` | peringkat TF-IDF kalimat asal (1-3) |
| | `sent_score` | skor cosine TF-IDF kalimat asal |
| | `sent_score_ratio` | `sent_score` dibagi skor kalimat teratas |
| G3 posisi | `sent_idx` | indeks kalimat asal di passage |
| | `rel_start` | posisi awal kandidat dibagi panjang passage (karakter) |
| | `at_sent_start`, `at_sent_end` | kandidat dimulai di awal / berakhir di akhir kalimat |
| G4 overlap leksikal | `q_overlap_sent` | porsi kata isi soal yang ada di kalimat asal |
| | `cand_q_overlap` | porsi kata kandidat yang ada di soal |
| | `window_q_overlap` | porsi kata isi soal yang ada di jendela 5 kata kiri dan kanan kandidat |
| | `dist_q` | jarak (kata) ke kata soal terdekat di kalimat, maksimum 30 |
| G5 panjang dan bentuk | `n_words` | jumlah kata kandidat |
| | `has_digit`, `has_year` | kandidat memuat angka / tahun (1000-2099) |
| | `first_cap` | huruf pertama kandidat kapital |
| G6 tepi kandidat | `prev_punct`, `next_punct` | karakter tepat sebelum kandidat ∈ `(,;:` / sesudahnya ∈ `.,;:)` |
| | `first_func`, `last_func` | kata pertama / terakhir kandidat adalah kata fungsi (daftar heuristik) |

Catatan: `prev_punct` dan `next_punct` bernilai 1 untuk kandidat di awal / akhir passage (`"" in "(,;:"` bernilai benar).
Ini dipertahankan di baseline demi reproduksi; 2,69% kandidat berawal di posisi 0.

### 2.2 Fitur baru

| kelompok | fitur | definisi | hipotesis awal |
|---|---|---|---|
| N2 kutip dan kurung | `in_quote`, `in_paren` | awal kandidat berada di dalam tanda kutip / kurung | kutip dan kurung menandai batas jawaban |
| | `enclosed` | kandidat persis isi kutipan atau kurung | idem |
| N3 panjang relatif | `sent_len`, `n_words_rel` | jumlah kata kalimat asal; `n_words` / `sent_len` | `n_words` fitur terkuat, versi relatif mungkin lebih stabil |
| N5 kapitalisasi | `cap_frac` | porsi kata kandidat berawalan kapital | `first_cap` hanya melihat kata pertama |
| | `all_cap` | semua kata kandidat berawalan kapital | idem |
| N6 konteks tepi | `prev_cap_in` | kata tepat sebelum kandidat berkapital (di kalimat yang sama, bukan kata pertama kalimat) | span terlalu pendek jika tetangga berkapital |
| | `next_cap` | kata tepat sesudah kandidat berkapital | idem |
| | `prev_digit`, `next_digit`, `prev_func`, `next_func` | tetangga berangka / kata fungsi | tepi kata fungsi menandai batas yang tepat |
| N1 BM25 kalimat | `bm25`, `bm25_ratio`, `bm25_rank` | skor BM25 kalimat asal, rasio terhadap skor tertinggi, peringkat di semua kalimat passage | skor TF-IDF (G2) lemah |

N4 (panjang kandidat vs tipe tanya) tidak diuji: HGB dapat mempelajari interaksi `qword` × `n_words` sendiri, dan statistik
panjang jawaban per tipe tanya berasal dari label sehingga harus dihitung ulang di tiap fold (hipotesis, tidak diuji).

### 2.3 Fitur level soal untuk keputusan no-answer

`s1`, `s2`, `top5` (skor ranker: kandidat 1, 2, rata-rata 5 teratas); `sent_tfidf`, `sent_gap`, `overlap_top`, `overlap_max`
(retrieval); `q_len`, `q_miss_frac` (porsi kata soal yang tidak ada di passage), `q_cap_miss`, `q_num_miss` (kata berkapital /
angka di soal yang tidak ada di passage), `has_neg`, `n_sent`, `qword`.

## 3. Hasil ablation kelompok fitur (E1, E2, E3, E4)

Baseline 22 fitur: EM 18,88 ± 2,15; F1 36,22 ± 1,27; hit@3 34,76 ± 0,95 (kontrol kandidat acak: EM 0,13; F1 11,07; hit@3 0,69).

| konfigurasi | EM ans | F1 ans | hit@3 | selisih EM | catatan |
|---|---|---|---|---|---|
| baseline (22 fitur) | 18,88 ± 2,15 | 36,22 ± 1,27 | 34,76 ± 0,95 | 0 | acuan |
| tanpa G1 tipe jawaban | 12,78 ± 1,49 | 28,09 ± 2,71 | 25,18 ± 1,14 | −6,10 | lebih buruk |
| tanpa G2 skor retrieval | 18,28 ± 2,18 | 35,32 ± 3,03 | 34,22 ± 1,97 | −0,60 | tidak berbeda nyata |
| tanpa G3 posisi | 18,43 ± 1,63 | 33,82 ± 1,35 | 33,26 ± 1,53 | −0,45 | tidak berbeda nyata |
| tanpa G4 overlap leksikal | 15,35 ± 2,21 | 31,79 ± 3,55 | 30,29 ± 2,82 | −3,53 | lebih buruk |
| tanpa G5 panjang dan bentuk | 9,82 ± 1,50 | 30,29 ± 2,23 | 21,55 ± 2,00 | −9,07 | lebih buruk |
| tanpa G6 tepi kandidat | 16,32 ± 0,88 | 34,47 ± 1,50 | 31,91 ± 0,67 | −2,56 | lebih buruk |
| hanya G1 | 3,79 ± 0,34 | 14,79 ± 0,66 | 8,17 ± 0,57 | −15,10 | lebih buruk |
| hanya G2 | 2,31 ± 0,74 | 5,65 ± 1,05 | 5,36 ± 1,08 | −16,57 | lebih buruk |
| hanya G3 | 1,36 ± 0,49 | 17,17 ± 1,04 | 4,17 ± 1,37 | −17,52 | lebih buruk |
| hanya G4 | 1,56 ± 0,58 | 10,66 ± 1,40 | 4,22 ± 1,72 | −17,33 | lebih buruk |
| hanya G5 | 10,02 ± 0,78 | 19,04 ± 1,09 | 18,61 ± 2,02 | −8,86 | lebih buruk |
| hanya G6 | 1,25 ± 0,24 | 14,72 ± 1,03 | 3,51 ± 1,01 | −17,63 | lebih buruk |

![Kontribusi kelompok fitur](../outputs/figures/07_m1_ablation_kelompok.png)

Per fitur pada dua kelompok terkuat (E3; selisih EM saat fitur dihapus dari baseline): `n_words` −8,64 (hampir seluruh kontribusi
G5); `has_digit` −0,09, `first_cap` −0,36, `has_year` **+1,46**; di G1 `qword` −0,23, `cand_type` −0,42, `qword_type` +0,24 (tidak
satu pun melewati R saat dihapus sendirian, padahal menghapus seluruh G1 turun 6,10). Permutation importance (E4) tertinggi:
G1 (15,40), `qword_type` (14,81), G5 (14,10), `n_words` (12,84); mendekati nol: `has_digit`, `at_sent_start`, `sent_rank`,
`cand_type`, `prev_punct`.

Kesimpulan bagian ini: **terbukti** bahwa G5 (terutama `n_words`) dan G1 paling berpengaruh dan bahwa tidak ada kelompok yang
cukup sendirian. G2 dan G3 tidak menurunkan EM melebihi noise saat dihapus. **Hipotesis** (belum diuji): informasi di G1 saling
menggantikan antar fitur (`qword_type` = `qword` × `cand_type`), dan G2/G3 tertutup oleh G4.

## 4. Hasil fitur baru (E5, E6, E7)

Pembanding putaran 1 = baseline (EM 18,88); putaran 2 = baseline + N5 (EM 23,01). Seed sampling 0; "3 seed" = selisih positif
pada seed 0, 1, dan 2.

| konfigurasi | n fitur | EM ans | F1 ans | hit@3 | selisih EM | 3 seed | catatan |
|---|---|---|---|---|---|---|---|
| + N2 kutip dan kurung | 25 | 19,17 ± 2,10 | 36,60 ± 1,05 | 35,60 ± 0,94 | +0,29 | - | tidak berbeda nyata |
| + N3 panjang relatif | 24 | 18,50 ± 1,98 | 34,73 ± 0,66 | 34,13 ± 1,89 | −0,38 | - | tidak berbeda nyata |
| **+ N5 kapitalisasi** | 24 | **23,01 ± 2,17** | 39,16 ± 1,58 | 39,47 ± 1,62 | **+4,13** | ya (+4,13/+2,67/+3,38) | lebih baik |
| + `cap_frac` saja | 23 | 21,25 ± 2,37 | 38,23 ± 2,56 | 37,82 ± 1,89 | +2,37 | ya | lebih baik |
| + `all_cap` saja | 23 | 21,32 ± 2,84 | 38,39 ± 2,31 | 36,80 ± 2,54 | +2,44 | tidak (seed 1: −0,28) | tidak konsisten |
| + N2 + N3 + N5 | 29 | 22,28 ± 1,71 | 37,56 ± 1,44 | 39,18 ± 1,52 | +3,40 | ya | tidak lebih baik dari N5 saja |
| *putaran 2 (acuan: baseline + N5)* | | | | | | | |
| + N1 BM25 kalimat | 27 | 21,66 ± 2,45 | 38,04 ± 2,19 | 38,35 ± 2,32 | −1,36 | - | lebih buruk |
| **+ N6 konteks tepi** | 30 | **24,27 ± 1,52** | 39,70 ± 1,83 | 40,95 ± 1,58 | **+1,25** | ya (+1,25/+3,54/+1,90) | lebih baik |
| + `prev_cap_in` saja | 25 | 24,20 ± 1,10 | 39,93 ± 2,60 | 40,08 ± 1,46 | +1,19 | ya | lebih baik |
| + `next_cap` saja | 25 | 23,39 ± 1,89 | 38,81 ± 1,59 | 39,30 ± 2,25 | +0,38 | - | tidak berbeda nyata |
| + N6 + N1 | 33 | 23,93 ± 1,71 | 39,15 ± 2,23 | 41,17 ± 1,20 | +0,92 | ya | N1 tidak menambah di atas N6 |

Fitur tetangga lain (`prev_digit`, `next_digit`, `prev_func`, `next_func`) dan `bm25`, `bm25_ratio`, `bm25_rank` masing-masing tidak
berbeda nyata (selisih −0,89 sampai −0,51), kecuali `bm25_rank` (−0,99, "lebih buruk" menurut aturan R).

![Fitur baru](../outputs/figures/08_m1_fitur_baru.png)

**Pemangkasan (E7)** di atas baseline + N5 + N6 (30 fitur, EM 24,27 / 26,00 / 24,80 pada seed 0 / 1 / 2): membuang `has_year`
(29 fitur), empat fitur importance ≈ 0 (26), atau keduanya (25) tidak berbeda nyata dari acuan secara konsisten; membuang semua
fitur lemah termasuk N6 yang lemah (21 fitur) menurunkan EM di tiga seed (−0,30 / −2,70 / −0,72). Konfigurasi terpilih:
membuang empat fitur N6 yang lemah, sehingga **ranker final = baseline 22 + `cap_frac`, `all_cap`, `prev_cap_in`, `next_cap`
(26 fitur)**: EM 25,96 ± 0,64; F1 41,18; hit@3 41,13 (seed 0); rata-rata tiga seed 25,62 vs 25,02 untuk 30 fitur. Keunggulannya atas
30 fitur lemah: hanya seed 0 yang melewati R (+1,69; seed 1 dan 2: −0,11 dan +0,19). Pemilihan dilakukan di CV yang sama dengan
evaluasi sehingga angka CV cenderung optimistis.

Kesimpulan bagian ini: **terbukti** bahwa N5 (kapitalisasi, terutama `cap_frac`) dan `prev_cap_in` menaikkan EM CV secara konsisten
di tiga seed, dan bahwa N2, N3, N1 tidak membantu. **Hipotesis** (belum diuji): N5 membantu karena sebagian besar jawaban berupa
entitas atau tanggal berawalan kapital (`all_cap` rata-rata 0,356 pada positif vs 0,039 pada semua kandidat); BM25 tidak membantu
karena 94% kandidat berasal dari kalimat yang peringkatnya sama dengan TF-IDF.

## 5. Keputusan no-answer (E8)

Di train, 44,16% soal unanswerable; jawaban kosong untuk semua soal bernilai 44,16. Skor top-1 out-of-fold untuk semua 8.042 soal;
tau dipilih di fold latih (untuk classifier, lewat CV bersarang). Classifier: HGB kecil (`max_depth=3`, 100 iterasi, laju belajar 0,05;
tidak dituning). Score = (EM+F1)/2 atas semua soal, rata-rata tiga seed, ranker final.

| keputusan | score CV train | AUC |
|---|---|---|
| selalu kosong | 44,16 | - |
| threshold saja (skor top-1) | 44,16 | 0,571 |
| classifier A: `s1` | 44,14 | 0,566 |
| classifier B: + sebaran skor ranker | 44,13 | 0,571 |
| classifier C: + retrieval | 46,38 | 0,658 |
| classifier D: + soal vs passage | 46,91 | 0,742 |

AUC per fitur (arah ke nilai tertinggi): `overlap_max` 0,641; `q_miss_frac` 0,637 (kata soal yang tidak ada di passage; semakin banyak
semakin cenderung unanswerable); `overlap_top` 0,630; `sent_tfidf` 0,618; `q_cap_miss` 0,602; `q_len` 0,587; skor ranker (`s1`, `s2`,
`top5`) hanya 0,57-0,58; `q_num_miss`, `has_neg`, `n_sent`, `qword` 0,51-0,52. Classifier C dan D lebih tinggi dari threshold saja pada
tiga seed untuk dua ranker (+2,0 sampai +2,9).

![No-answer](../outputs/figures/09_m1_no_answer.png)

**Terbukti** di train: skor top-1 ranker hampir tidak membedakan answerable dari unanswerable, sehingga threshold saja tidak
mengalahkan jawaban kosong; fitur retrieval dan soal vs passage-lah yang membedakan. **Hipotesis**: soal unanswerable di data
dibuat dengan mengubah kata atau entitas soal asli (hanya arah AUC yang mendukung).

## 6. Hasil akhir di validation (E9)

2.003 soal (1.282 answerable, 721 unanswerable). Semua model dilatih di train; tau dari train; tiap konfigurasi dievaluasi sekali;
skor dicek lewat `src/evaluate.py`. Jawaban kosong untuk semua soal = 36,00.

| konfigurasi | EM | F1 | score | AUC | score dengan tau ditala di validation (optimistis) |
|---|---|---|---|---|---|
| baseline 22 + threshold saja | 36,00 | 36,00 | 36,00 | 0,573 | 37,13 |
| final 26 + threshold saja | 35,80 | 35,83 | 35,81 | 0,571 | 36,00 |
| baseline 22 + classifier D | 38,49 | 40,93 | 39,71 | 0,741 | 39,89 |
| **final 26 + classifier D** | **38,54** | **41,07** | **39,81** | 0,740 | 39,94 |

Angka 02g (ranker lama, tau 0,87 ditala di validation): EM 36,25, F1 38,13, score 37,19.

![Validation](../outputs/figures/10_m1_validasi.png)

Konfigurasi final lebih tinggi 3,81 poin dari jawaban kosong dan 2,62 poin dari 02g. Hampir seluruh kenaikan berasal dari classifier
no-answer (baseline 22 + classifier D sudah 39,71); sumbangan ranker 26 fitur terhadap score akhir hanya +0,10 (satu seed, di dalam
noise), meskipun EM top-1 answerable naik dari 19,03 ke 22,54. Classifier menjawab 22,6% soal dan mengosongkan 96,4% soal
unanswerable.

## 7. Kesimpulan

1. **Panjang kandidat (`n_words`) dan tipe jawaban (G1) adalah fitur ranker yang paling berpengaruh** (menghapusnya menurunkan EM
   9,07 dan 6,10 poin); G2 (skor retrieval) dan G3 (posisi) tidak menurunkan EM melebihi noise saat dihapus.
2. **Kapitalisasi kandidat (`cap_frac`) dan kapitalisasi kata sebelum kandidat (`prev_cap_in`) adalah tambahan fitur yang konsisten
   membantu ranker** (EM CV 18,88 → 25,96 dengan 26 fitur, positif di tiga seed). Fitur kutip/kurung, panjang relatif, BM25, dan
   sebagian besar fitur tetangga tidak membantu dan dicatat sebagai hasil negatif.
3. **Masalah terbesar M1 adalah keputusan no-answer, bukan ranker**: skor top-1 hanya AUC 0,57, sehingga threshold tidak melampaui
   jawaban kosong. Classifier kecil di atas fitur retrieval dan soal vs passage menaikkan AUC ke 0,74 dan score validation ke 39,81
   (jawaban kosong 36,00; 02g 37,19).
4. **Hampir seluruh peningkatan score akhir berasal dari mengosongkan soal unanswerable dengan benar**: EM jawaban pada soal
   answerable hanya 6,0% dari seluruh answerable. Memperbaiki ranker memberi dampak kecil pada score akhir selama porsi soal yang
   dijawab kecil.
5. **Batasan**: seleksi fitur dilakukan di CV yang sama dengan evaluasinya (cenderung optimistis; kenaikan EM top-1 di validation
   sekitar separuh kenaikan CV), hanya satu seed ranker di validation, dan perbedaan antar konfigurasi classifier di validation
   (+0,10) tidak dibuktikan signifikan.

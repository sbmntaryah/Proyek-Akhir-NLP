# Bahan laporan: hasil test, analisis soal lama vs baru, dan hal yang harus dilaporkan

Semua angka berasal dari `reports/experiments.md` dan hasil Codabench yang sudah dicatat di sana. Tidak ada angka baru. Tanda "-" berarti EM atau F1 tidak tercatat. Skor = (EM + F1) / 2, 1.935 soal test.

## 1. Perkembangan skor test (Codabench)

| Tahap | File | Score | EM | F1 | Catatan |
|---|---|---|---|---|---|
| M2 | ensemble XLM-R large 42/13 dan mDeBERTa | 68,03 | - | - | model span-extraction, dasar semua rute |
| M2 | ensemble empat model | 67,82 | - | - | turun dari 68,03 |
| M2 | LR 1e-5 dan batas panjang jawaban 40 | 69,01 | - | - | kenaikan kecil |
| LLM | rute Qwen3-8B untuk soal >= 9 kata | 77,41 | - | - | rute LLM pertama |
| LLM | rute Qwen3-14B | 78,49 | - | - | |
| gabungan | M2 baru dan LLM | 78,40 | - | - | tidak lebih baik dari 78,49 |
| self-training | pseudo-label dari keluaran 14B (C3) | 77,45 | - | - | turun |
| voting | 4 LLM, soal >= 9 kata (V) | 79,37 | 75,19 | - | |
| voting | 4 LLM, soal >= 7 kata (q7) | 79,65 | 75,25 | - | +0,28, di bawah ambang 0,5 |
| voting | q7 dengan aturan pangkas (R) | 79,64 | - | - | tidak berbeda dari q7 |
| thinking | Qwen3-14B thinking (Madeline) | 81,28 | - | - | |
| thinking | thinking dengan gerbang kosong | 81,23 | - | - | |
| thinking | thinking untuk soal pendek (P1) | 78,24 | - | - | turun 3,04: M2 lebih baik di soal pendek |
| gabungan | S + T + D (ST_D) | 83,68 | 79,48 | 87,87 | +2,40 dari 81,28 |
| gabungan | O + A3 (OA3) | 84,36 | 80,26 | 88,46 | +0,68 |
| tim | K3 (Madeline) | 84,47 | 80,41 | 88,53 | |
| tim | K5 | 84,52 | 80,47 | 88,58 | |
| tim | K6 | 84,71 | 80,67 | 88,75 | |
| tim | Qwen3.6-27B, satu seed (Shofi) | 84,95 | 81,24 | 88,65 | +0,59 dari OA3 |
| tim | Qwen3.6-27B, dua seed (Shofi) | **85,26** | 81,55 | 88,97 | file terbaik tim |
| percobaan | K8 | 84,93 | 81,24 | 88,62 | turun 0,02, tidak dipakai |
| percobaan | dua seed sepakat (8 jawaban) | 85,25 | 81,55 | 88,95 | turun 0,01, tidak dipakai |
| percobaan | kembali ke OA3 bila dua seed tidak sepakat (16 jawaban) | 85,17 | 81,45 | 88,89 | turun 0,09, tidak dipakai |

Kenaikan yang di bawah 0,5 poin dianggap tidak dapat dibedakan dari noise dan tidak diklaim sebagai peningkatan. Pada test, tidak ada interval kepercayaan karena label test tidak tersedia.

## 2. Komponen akhir (apa yang membuat 68,03 menjadi 85,26)

| Komponen | Isi singkat |
|---|---|
| M2 | ensemble tiga model span-extraction, dipakai di soal jenis lama |
| Rute LLM | Qwen3-14B dan voting 4 LLM untuk soal panjang; thinking memberi lompatan terbesar (79,65 menjadi 81,28) |
| S | voting lima seed Qwen3-14B thinking |
| T | Qwen3-32B thinking sebagai penengah di 228 soal yang diperdebatkan (jenis baru, >= 7 kata) |
| D | soal jenis lama >= 7 kata dijawab M2 |
| O | di soal jenis lama, jawaban M2 diganti bila QLoRA Qwen3-8B dan XLM-R dengan verifier sepakat; lolos gerbang validation (+1,33) |
| A3 | dua seed 32B tambahan, memilih antara S dan voting lewat kemiripan dengan tiga jawaban 32B |
| Qwen3.6 | Qwen3.6-27B thinking sebagai suara tambahan di soal jenis baru yang belum bulat; satu seed lalu dua seed (Shofi) |

Efek D dan S+T tidak dapat dipisahkan, karena keduanya digabung dalam satu file sebelum diunggah. Efek O dan A3 juga tidak dapat dipisahkan.

## 3. Analisis soal lama vs baru

**Temuan awal.** Skor M2 di validation 80,88, sedangkan voting 4 LLM 71,42 dan thinking 69,52. Di test M2 hanya 68,03, sedangkan LLM jauh di atasnya. Untuk soal >= 7 kata, M2 unggul 11,86 poin di validation ([+6,80; +17,24]), tetapi hasilnya terbalik di test. Jadi validation tidak meramalkan test untuk soal panjang.

**Dugaan.** Yang menentukan model terbaik bukan panjang soal, tetapi asal soal. Soal test yang mirip train dan validation (teks Wikipedia, gaya lama) lebih baik dijawab M2. Soal bergaya baru (cerita buatan, berita terbaru, butuh penalaran) lebih baik dijawab LLM thinking.

**Cara memisahkan.** Classifier TF-IDF (n-gram kata 1-2) dan regresi logistik membedakan teks soal dan konteks train (kelas "lama") dari test (kelas "baru"). Soal test diberi skor lewat cross-fitting 5 fold per konteks, jadi skor tiap soal berasal dari model yang tidak melihat fold-nya. Ambangnya persentil ke-10 skor "lama" di validation (0,4927).

| Panjang soal test | Soal | Jenis lama | % |
|---|---|---|---|
| 1-4 kata | 252 | 224 | 88,9 |
| 5-6 kata | 430 | 371 | 86,3 |
| 7-8 kata | 257 | 155 | 60,3 |
| >= 9 kata | 996 | 96 | 9,6 |
| Semua | 1.935 | 846 | 43,7 |

Median skor "lama": validation 0,686; test 0,388. Jadi test jauh lebih bergaya baru daripada validation, dan soal pendek umumnya jenis lama, soal panjang umumnya jenis baru.

**Bukti pendukung dan penentang.**
- Mendukung: M2 jauh lebih baik dari thinking di soal 5-6 kata (P1 turun 3,04); setelah soal jenis lama >= 7 kata dikembalikan ke M2 (D), skor gabungan naik (ST_D 83,68).
- Tidak mendukung penuh: pada q7, voting LLM menggantikan M2 di soal 7-8 kata (60,3% jenis lama) dan skor naik 0,28, jadi M2 belum tentu lebih baik di semua soal jenis lama. Pemisahan juga tidak bersih di dekat ambang (skor 0,50-0,60).
- Keterbatasan: classifier membedakan train dari test, sehingga bisa menangkap perbedaan bentuk atau format yang tidak berkaitan dengan siapa yang menjawab lebih baik.

## 4. Yang tidak berhasil (negatif atau nol)

| Percobaan | Hasil |
|---|---|
| Koreksi jawaban LLM dengan sinyal M2 | gagal di test (Fase 15: -1,86; Fase 18: -1,04) |
| Self-training XLM-R dengan pseudo-label 14B | 77,45, turun dari 78,49 |
| Augmentasi soal bergaya naratif dengan LLM | tidak diuji menyeluruh |
| Thinking untuk soal pendek (P1) | 78,24, turun 3,04 |
| Panduan dari train dan contoh few-shot (G) | dihentikan setelah P1 turun |
| Garis K (konsensus 32B, kosong bila seed kosong) | +0,35 di atas OA3, lalu diserap Qwen3.6 |
| K8, dua seed sepakat, kembali ke OA3 bila seed tidak sepakat | 84,93 / 85,25 / 85,17 |
| O2: suara ketiga di soal lama | gagal gerbang validation, lebih buruk dari O |

## 5. Hal yang harus dilaporkan (keterbatasan dan keabsahan klaim)

1. **Penggunaan transduktif.** Teks soal dan konteks test (tanpa jawaban) dipakai sebagai data tidak berlabel untuk classifier asal soal. Tidak ada gold test dan tidak ada jawaban test.
2. **Skor leaderboard lebih optimistis.** Rute D, S, T, O, A3, dan Qwen3.6 dipilih dengan melihat umpan balik skor leaderboard, jadi skor test bukan perkiraan murni untuk data baru.
3. **Pengaturan 32B.** Qwen3-32B-AWQ berjalan dengan `MAX_MODEL_LEN` 4096 dan `enforce_eager`, menyimpang dari pengaturan awal (percobaan awal gagal di Colab karena memori dan di Kaggle karena KV cache).
4. **Aturan diubah setelah hasil q7.** Aturan awal "naik < 0,5 berarti berhenti memperluas rute" diubah menjadi q5 tetap diunggah setelah hasil q7 keluar; q5 tidak boleh diklaim sebagai hasil protokol awal.
5. **Efek tidak terpisahkan.** D dengan S+T, serta O dengan A3, tidak pernah diunggah sendiri-sendiri.
6. **Kenaikan di bawah 0,5 tidak diklaim.** Hanya +0,59 (Qwen3.6) dan +0,68 (OA3) yang melewati ambang klaim; kenaikan Fase 51 (+0,31) tidak.
7. **Validation hanya memihak soal gaya lama.** Gerbang validation hanya menyaring kegagalan besar, tidak meramalkan skor test.
8. **Tiga fase terakhir (52-55) memakai skrip sementara.** File dibuat dari skrip sementara di folder sementara, bukan notebook yang dijalankan anggota tim, karena waktu. Hasil dan protokolnya tetap tercatat.
9. **Dua jalur kerja tim.** File terbaik (85,26) adalah kerja bersama: dasar OA3 (Brenda), garis K (Madeline), dan Qwen3.6 (Shofi).
10. **Peringkat resmi.** Menurut Addendum, peringkat memakai EM dulu baru F1, jadi urutan tim bisa berbeda dari urutan Score.

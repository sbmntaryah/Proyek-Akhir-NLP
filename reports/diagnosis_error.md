# Diagnosis kesalahan semua model yang pernah dicoba (validation, 440 baris yang sama)

Dibuat 2026-12-23, CPU saja, dari CSV prediksi yang sudah ada (tanpa membaca pickle, tanpa menjalankan model). **Label hanya dari `train.jsonl` dan `validation.jsonl`; label test tidak dipakai dan test tidak dilabeli.** Tidak ada file submit dibuat. Kode: `outputs/diagnosis_error/code/` (skrip sementara per bagian; jalur `sys.path` dan folder `parts/` perlu disesuaikan bila dijalankan ulang). Tabel mentah: `outputs/diagnosis_error/tables/`. Angka dihitung ulang dari file CSV.

**Himpunan pembanding:** 440 baris validation (300 acak seed 0 + 173 soal >= 9 kata, tanpa duplikat; 264 soal berjawaban, 176 tak terjawab; 267 soal < 9 kata, 173 soal >= 9 kata), sama dengan yang dipakai semua notebook LLM. Score = 50 x (EM + F1) per soal (maksimum atas jawaban gold), dirata-ratakan. Selisih antar-model memakai bootstrap berpasangan 1000x (seed 0), interval 95%; interval yang melewati 0 berarti **tidak terbukti berbeda**. "Poin Score hilang" = jumlah (100 - Score soal) dibagi 440, yaitu kontribusi tiap jenis kesalahan terhadap selisih dari 100.

## 0. Ketersediaan prediksi

| model | sumber | status |
|---|---|---|
| M1 (final) | `predictions/m1_validation_final.csv` | ada |
| M2 3 model (xl42+xl13+mdb) | `m2_infer/outputs/m2_ens_span_..._validation_thr0.csv` | ada |
| M2 xl5ep + verifier | hanya logits (.pkl) dan skor agregat validation penuh 82,88, lambda dipilih pada separuh validation (`m2_combo_final/combo_results.csv`) | **tidak ada** (prediksi per soal tidak tersedia sebagai CSV) |
| Qwen3-8B, Qwen3-14B fs2, "tipe", Qwen2.5-14B, Qwen3-32B | `m3_*/..._validation_set_rows.csv` | ada (440 baris) |
| Sailor2-8B, QLoRA Qwen3-8B | `m3_sailor2_8b/`, `m3_qwen3_8b_lora/` | ada (440 baris) |
| Self-training | `m2_selftrain/outputs/xlself_f0/f1_validation_thr0.csv` (dua murid per lipatan, validation penuh) | ada untuk fold 0 dan fold 1; C3 (gabungan) **tidak ada** pada validation |
| Voting 4 LLM | dihitung dari empat kandidat (aturan sama dengan V) | ada (dihitung) |
| Tambahan: Qwen3-14B fs6, fs4long, "bukti" | `m3_qwen14b_variants/`, `m3_prompts/` | ada |

## 1. Jenis kesalahan per model

Jenis: **a** ada jawaban tetapi dikosongkan; **b** tidak ada jawaban tetapi dijawab; **c** bagian benar, batas salah (F1 > 0, EM = 0); **d** salah bagian (F1 = 0). n = jumlah soal, poin = poin Score yang hilang pada 440 baris.

| model | Score | benar penuh | a: n (poin) | b: n (poin) | c: n (poin) | d: n (poin) | total poin hilang |
|---|---|---|---|---|---|---|---|
| M1 (final) | 43,03 | 185 | 219 (49,77) | 4 (0,91) | 16 (2,65) | 16 (3,64) | 56,97 |
| M2 3 model | 80,88 | 342 | 27 (6,14) | 6 (1,36) | 47 (7,53) | 18 (4,09) | 19,12 |
| Qwen3-8B fs2 | 65,36 | 266 | 14 (3,18) | 67 (15,23) | 72 (11,46) | 21 (4,77) | 34,64 |
| Qwen3-14B fs2 | 69,61 | 286 | 14 (3,18) | 55 (12,50) | 68 (10,84) | 17 (3,86) | 30,39 |
| Qwen3-14B "tipe" | 69,61 | 282 | 16 (3,64) | 46 (10,45) | 80 (12,66) | 16 (3,64) | 30,39 |
| Qwen2.5-14B fs2 | 67,95 | 276 | 16 (3,64) | 56 (12,73) | 76 (12,05) | 16 (3,64) | 32,05 |
| Qwen3-32B fs2 | 66,21 | 268 | 13 (2,95) | 62 (14,09) | 81 (13,11) | 16 (3,64) | 33,79 |
| Sailor2-8B fs2 | 42,26 | 150 | 34 (7,73) | 88 (20,00) | 142 (24,11) | 26 (5,91) | 57,74 |
| QLoRA Qwen3-8B | 44,35 | 176 | 0 (0,00) | 176 (40,00) | 61 (9,51) | 27 (6,14) | 55,65 |
| Self-training (fold 0) | 81,38 | 342 | 20 (4,55) | 10 (2,27) | 53 (8,39) | 15 (3,41) | 18,62 |
| Self-training (fold 1) | 81,15 | 343 | 15 (3,41) | 14 (3,18) | 49 (7,94) | 19 (4,32) | 18,85 |
| Qwen3-14B fs6 (tambahan) | 69,71 | 286 | 16 (3,64) | 51 (11,59) | 69 (10,98) | 18 (4,09) | 30,29 |
| Qwen3-14B fs4long (tambahan) | 69,77 | 288 | 16 (3,64) | 53 (12,05) | 64 (10,23) | 19 (4,32) | 30,23 |
| Qwen3-14B "bukti" (tambahan) | 58,96 | 229 | 15 (3,41) | 76 (17,27) | 100 (15,82) | 20 (4,55) | 41,04 |
| Voting 4 LLM | 71,42 | 295 | 15 (3,41) | 49 (11,14) | 63 (9,94) | 18 (4,09) | 28,58 |

**Score, EM, F1 dipisah soal berjawaban (264) dan soal kosong (176).** Pada soal kosong EM = F1 = Score (kosong benar = 100, dijawab = 0).

| model | Score berjawaban | EM berjawaban | F1 berjawaban | Score kosong | EM kosong | F1 kosong |
|---|---|---|---|---|---|---|
| M1 (final) | 6,57 | 4,92 | 8,21 | 97,73 | 97,73 | 97,73 |
| M2 3 model | 70,40 | 65,15 | 75,65 | 96,59 | 96,59 | 96,59 |
| Qwen3-8B fs2 | 67,65 | 59,47 | 75,82 | 61,93 | 61,93 | 61,93 |
| Qwen3-14B fs2 | 70,19 | 62,50 | 77,88 | 68,75 | 68,75 | 68,75 |
| Qwen3-14B "tipe" | 66,78 | 57,58 | 75,98 | 73,86 | 73,86 | 73,86 |
| Qwen2.5-14B fs2 | 67,80 | 59,09 | 76,51 | 68,18 | 68,18 | 68,18 |
| Qwen3-32B fs2 | 67,16 | 58,33 | 75,99 | 64,77 | 64,77 | 64,77 |
| Sailor2-8B fs2 | 37,09 | 23,48 | 50,70 | 50,00 | 50,00 | 50,00 |
| QLoRA Qwen3-8B | 73,92 | 66,67 | 81,18 | 0,00 | 0,00 | 0,00 |
| Self-training (fold 0) | 72,76 | 66,67 | 78,84 | 94,32 | 94,32 | 94,32 |
| Self-training (fold 1) | 73,89 | 68,56 | 79,21 | 92,05 | 92,05 | 92,05 |
| Qwen3-14B fs6 (tambahan) | 68,83 | 60,98 | 76,67 | 71,02 | 71,02 | 71,02 |
| Qwen3-14B fs4long (tambahan) | 69,70 | 62,50 | 76,90 | 69,89 | 69,89 | 69,89 |
| Qwen3-14B "bukti" (tambahan) | 60,38 | 48,86 | 71,90 | 56,82 | 56,82 | 56,82 |
| Voting 4 LLM | 70,93 | 63,64 | 78,22 | 72,16 | 72,16 | 72,16 |

**Selisih antar-model (Score 440 baris; bootstrap berpasangan 1000x):**

| A | B | himpunan | Score A - Score B [CI95] | putusan |
|---|---|---|---|---|
| Voting 4 LLM | Qwen3-14B fs2 | semua 440 | +1,81 [+0,29; +3,40] | terbukti berbeda |
| Voting 4 LLM | M2 3 model | semua 440 | -9,46 [-13,29; -5,83] | terbukti berbeda |
| Qwen3-14B fs2 | M2 3 model | semua 440 | -11,26 [-15,23; -7,40] | terbukti berbeda |
| Qwen3-14B fs2 | Qwen3-8B fs2 | semua 440 | +4,25 [+0,79; +7,54] | terbukti berbeda |
| Qwen3-14B fs2 | Qwen2.5-14B fs2 | semua 440 | +1,66 [-1,30; +4,59] | tidak terbukti berbeda |
| Qwen3-14B fs2 | Qwen3-32B fs2 | semua 440 | +3,41 [+0,47; +6,56] | terbukti berbeda |
| Qwen3-14B "tipe" | Qwen3-14B fs2 | semua 440 | -0,00 [-2,66; +2,48] | tidak terbukti berbeda |
| Self-training (fold 0) | M2 3 model | semua 440 | +0,50 [-1,59; +2,53] | tidak terbukti berbeda |
| QLoRA Qwen3-8B | Qwen3-14B fs2 | soal berjawaban (264) | +3,73 [-0,27; +8,23] | tidak terbukti berbeda |
| Voting 4 LLM | Qwen3-14B fs2 | soal berjawaban (264) | +0,74 [-0,92; +2,50] | tidak terbukti berbeda |
| M2 3 model | Qwen3-14B fs2 | soal berjawaban (264) | +0,21 [-4,10; +4,80] | tidak terbukti berbeda |

## 2. Batas jawaban voting 4 LLM

Soal berjawaban yang dijawab voting: 249; dari 264 soal berjawaban, **63** punya bagian benar tetapi batas salah (jenis c). Rinciannya: **39 terlalu panjang** (prediksi memuat seluruh gold), **18 terlalu pendek** (gold memuat prediksi), 6 tumpang tindih sebagian (geser/campur).

| Arah | n | kata lebih/kurang di awal (rata-rata) | di akhir (rata-rata) | kata yang paling sering di awal | kata yang paling sering di akhir |
|---|---|---|---|---|---|
| terlalu panjang | 39 | 0,82 | 2,64 | "tahun" (3), "suatu" (2), "dari" (2), "di" (2), "sekitar" (1), "bahasa" (1) | "dan" (6), "yang" (3), "barat" (3), "di" (3), "sebagai" (2), "bagian" (2) |
| terlalu pendek | 18 | 2,33 | 4,39 | "tidak" (2), "dalam" (2), "memiliki" (1), "asas" (1), "cara" (1), "mudah" (1) | "dan" (5), "9" (3), "yaitu" (3), "dengan" (2), "dalam" (2), "piala" (2) |

**Panjang jawaban (kata, setelah normalisasi).** Voting pada soal berjawaban yang dijawab (n = 249): rata-rata 4,46, median 3; gold pada soal yang sama: rata-rata 4,24, median 2. Prediksi lebih panjang dari gold pada 52 soal, lebih pendek pada 22 soal, sama pada 175 soal, jadi **kecenderungan terlalu panjang kira-kira 2,4 kali lebih sering daripada terlalu pendek**. **Kebiasaan gold di train** (4.491 soal berjawaban): rata-rata 5,14 kata, median 3, persentil 25/75/90 = 1, 5, 14; hanya 0,9% gold diawali kata fungsi (yang, di, pada, dengan, ...) dan 0,2% diakhiri kata fungsi; 30,2% diawali angka. Voting: 3,2% diawali kata fungsi, 0% diakhiri kata fungsi, 24,1% diawali angka. Jadi LLM tidak melanggar kebiasaan gold secara umum; selisihnya terkonsentrasi pada frasa yang ditambah di ujung ("dan ...", "yang ...", arah mata angin, keterangan tempat) dan kata jenis di depan nama ("Presiden Soekarno" vs gold "Soekarno", "Partai Golkar" vs "Golkar", "Kabupaten Banyuwangi" vs "Banyuwangi", "bulan Mei 1940" vs "Mei 1940").

**30 contoh batas salah (acak, seed 0):**

| arah | soal | gold | prediksi voting |
|---|---|---|---|
| terlalu pendek | Theodor Adorno, Walter Benjamin, dan Jürgen Habermas tidak pernah mend | anggota Mazhab Frankfurt | Mazhab Frankfurt |
| terlalu panjang | Siapa yang melantik Raden Said Soekanto Tjokrodiatmodjo sebagai Kepala | Soekarno | Presiden Soekarno |
| terlalu panjang | Kapan Pieter Willem Botha menjabat sebagai perdana menteri ? | 1978 hingga 1984 | dari 1978 hingga 1984 |
| terlalu panjang | Adanya ketidakseimbangan antara kebutuhan manusia yang tidak terbatas  | ekonomi | Inti masalah ekonomi |
| terlalu panjang | Apa maksud konsumsi dalam Ekonomi? | kegiatan yang bertujuan mengurangi atau menghabiskan daya guna suatu b | suatu kegiatan yang bertujuan mengurangi atau menghabiskan daya guna s |
| terlalu panjang | Berapakah anak Susilo Bambang Yudhoyono? | dua | dua anak lelaki |
| terlalu pendek | Kapan Pertempuran Tassafaronga terjadi ? | malam hari tanggal 30 November 1942 | 30 November 1942 |
| terlalu panjang | Kapan Sir Winston Leonard Spencer Churchill  menjabat sebagai Perdana  | Mei 1940 | bulan Mei 1940 |
| terlalu panjang | Apakah pengertian dari ion poliatomik? | ion yang terdiri dari satu molekul dengan atom-atom berikatan kovalen  | suatu ion yang terdiri dari satu molekul dengan atom-atom berikatan ko |
| terlalu pendek | Apa anatomi otak burung? | memiliki otak yang relatif besar dibandingkan dengan ukuran kepalanya | otak yang relatif besar dibandingkan dengan ukuran kepalanya |
| terlalu panjang | Apa yang dimaksud dengan telepon ? | alat komunikasi yang digunakan untuk menyampaikan pesan suara | alat komunikasi yang digunakan untuk menyampaikan pesan suara (terutam |
| terlalu panjang | dari partai apakah Prof. Dr. Ir. Fadel Muhammad Al-Haddar? | Golkar | Partai Golkar |
| terlalu pendek | Apakah sistem politik negara Taiwan? | asas demokrasi dan liberalisme | demokrasi dan liberalisme |
| terlalu panjang | dari manakah asal kata sakramental? | Bahasa Latin | Bahasa Latin sacramentum |
| terlalu panjang | Dimana letak Kensington ? | borough kerajaan Kensington dan Chelsea, London, Inggris | Kensington Gardens di borough kerajaan Kensington dan Chelsea, London, |
| terlalu panjang | Dimana Kaisar Yuan lahir? | Zhangying (張營村), County Xiangcheng, Prefektur Chenzhou, Henan | sebuah desa bernama Zhangying (張營村), County Xiangcheng, Prefektur Chen |
| terlalu panjang | Dimana letak gudang Sinagoge Ben Ezra? | Kairo Lama, Mesir | di Fustat atau Kairo Lama, Mesir |
| terlalu panjang | Perubahan suhu tidak teratur di permukaan laut Samudra Pasifik Timur d | El Niño | El Niño–Osilasi Selatan |
| terlalu panjang | Siapa raja pertama Kerajaan Joseon? | Taejo | Taejo dari Joseon |
| terlalu panjang | Dalam bahasa apakah Alkitab pertama ditulis ? | Yunani Koine | bahasa Yunani Koine abad pertama |
| terlalu pendek | berapakah jenis kapal yang ada dalam Perang Dunia II? | 6 kapal induk yaitu Akagi, Kaga, Soryu, Hiryu, Shokaku, dan Zuikaku, d | kapal Induk |
| terlalu panjang | Apa yang dimaksud dengan genetik ? | cabang biologi yang mempelajari pewarisan sifat pada organisme maupun  | cabang biologi yang mempelajari pewarisan sifat pada organisme maupun  |
| terlalu pendek | Apa alasan Ogilvy tidak bisa kuliah di Fettes atau Oxford University? | Ogilvy tidak bisa kuliah di Fettes atau Oxford University karena bisni | bisnis ayahnya terkena dampak depresi pertengahan dekade 1920-an |
| terlalu pendek | memperbanyak keturunan agar jenisnya tidak habis atau punah merupakan  | Tujuan makhluk hidup berkembang biak | berkembang biak |
| terlalu panjang | apakah kabupaten terluas di Provinsi Jawa Timur? | Banyuwangi | Kabupaten Banyuwangi |
| terlalu panjang | Kapan istilah konvergensi  pertama kali muncul ? | 1980-an | akhir 1980-an |
| terlalu panjang | Apa nama badan PBB yang mengurus tentang perlindungan anak ? | UNICEF | UNICEF (United Nations Children Fund) |
| terlalu panjang | siapakah pendiri chealsea FC? | Mears | H.A. Mears |
| terlalu pendek | Siapakah tokoh dalam wiracarita Mahabharata yang tidak berhasil mengad | Maharaja Janamejaya | Janamejaya |
| terlalu pendek | Siapakah penanyi reggae yang terkenal di dunia ? | Robert Nesta Marley"Bob" Marley | Bob Marley |

## 3. QLoRA: kenapa hampir tidak pernah kosong?

**Jawaban: bukan bug kode. Data latih QLoRA memang tidak memuat satu pun soal kosong (keputusan desain Fase 17), sehingga model tidak pernah belajar menghasilkan penanda "TIDAK ADA".** Bukti:

| Pemeriksaan | Hasil |
|---|---|
| `train.jsonl` | 8.042 soal: 4.491 berjawaban (55,8%), 3.551 tak terjawab (44,2%); semua soal tak terjawab tidak punya `answers`, jadi `target_text` = "TIDAK ADA" |
| Pembentukan data latih (notebook 37, sel 9) | `pool = [x for x in train if not x["is_impossible"]]`: hanya soal berjawaban; dibatasi 2.400 contoh (acak seed 0, panjang <= 640 token) |
| Jumlah contoh dengan target "TIDAK ADA" di pool | **0** (dari 4.491) |
| Proporsi soal kosong yang dilihat model | **0%** (train asli 44,2%) |
| Protokol Fase 17 (`experiments.md`) | tertulis sebelum dijalankan: "hanya soal berjawaban ... tanpa contoh kosong"; keputusan jawab/kosong sengaja dibiarkan pada Qwen3-14B asli |
| Masking label (notebook 37, `collate`) | benar: `lab[k, len(p):len(s)] = a` dan -100 di prompt; loss hanya pada token jawaban + token im_end; asersi `a[-1] == IM_END` lulus |
| Format target | jawaban polos + token im_end; prompt `build_messages(x, ())` (tanpa few-shot) sama saat latih dan saat inferensi |
| Parsing keluaran (`to_context_span`) | kosong hanya bila keluaran = "TIDAK ADA" atau tak terpetakan ('dibuang'); validation: 0 keluaran persis "TIDAK ADA", 0 jawaban kosong dari 440; test 996: 0 keluaran "TIDAK ADA", 13 jawaban kosong, semuanya 'dibuang' (keluaran tidak dapat dipetakan ke context) |
| Pembanding pada 176 soal tak terjawab (validation) | Qwen3-8B tanpa latih kosong benar 109 (61,9%); Qwen3-14B 121 (68,8%); **QLoRA 0 (0,0%)** |
| Loss latih | 0,572 -> 0,229 dalam 150 langkah (1 epoch, lr 2e-4); tidak ada tanda gagal latih; span soal berjawaban membaik (Score 73,9 pada 264 soal berjawaban, tertinggi di antara semua LLM) |

**Kesimpulan:** perilaku "selalu menjawab" adalah akibat langsung dari data latih yang hanya berisi soal berjawaban (prompt-nya sama dengan model lain, termasuk instruksi "tulis persis TIDAK ADA", tetapi selama pelatihan model tidak pernah melihat satu pun contoh dengan jawaban itu). Tidak ada bug pada masking, format, atau parsing; yang ada adalah **ketidakseimbangan data latih yang disengaja** (HIPOTESIS bahwa menambah soal kosong akan memulihkan keputusan jawab/kosong; tidak diuji).

**Keputusan jawab/kosong dari voting + span QLoRA** (kosong bila voting kosong, selain itu span QLoRA) dibanding voting pada soal yang sama:

| himpunan | n | voting EM | voting F1 | voting Score | voting-keputusan + span QLoRA EM | F1 | Score | selisih Score [CI95] |
|---|---|---|---|---|---|---|---|---|
| seluruh 440 | 440 | 67,05 | 75,79 | 71,42 | 67,05 | 75,40 | 71,22 | -0,20 [-2,21; +1,78] |
| soal berjawaban (264) | 264 | 63,64 | 78,22 | 70,93 | 63,64 | 77,56 | 70,60 | -0,33 [-3,56; +3,08] |
| soal yang voting jawab (n=298) | 298 | 56,38 | 69,29 | 62,83 | 56,38 | 68,71 | 62,54 | -0,29 [-3,43; +2,75] |
| berjawaban dan voting jawab (n=249) | 249 | 67,47 | 82,93 | 75,20 | 67,47 | 82,23 | 74,85 | -0,35 [-3,86; +3,21] |

Pada 249 soal berjawaban yang dijawab voting, span QLoRA berbeda dari voting di 65 soal; QLoRA lebih baik di 27 soal dan lebih buruk di 31 soal. EM sama persis di keempat himpunan, F1 sedikit lebih rendah, dan selisih Score tidak terbukti (interval melewati 0). Keputusan Qwen3-14B + span QLoRA = 70,09 (sama dengan catatan Fase 17). Panjang span (kata, rata-rata): gold 4,24, voting 4,46, QLoRA 4,04, jadi QLoRA tidak lebih pendek secara berarti dari voting.

## 4. Batas atas (oracle), validation 440 baris

| skenario | Score | selisih dari voting [CI95] |
|---|---|---|
| Voting 4 LLM (aktual) | 71,42 | - |
| M2 3 model (aktual) | 80,88 | +9,46 [+5,83; +13,29] |
| Oracle: kandidat terbaik dari 4 LLM | 80,29 | +8,87 [+6,43; +11,47] |
| Oracle: 4 LLM + M2 | 89,32 | +17,90 [+14,79; +21,27] |
| Oracle: 4 LLM + M2 + QLoRA | 90,55 | +19,13 [+15,90; +22,55] |
| Keputusan kosong sempurna, span dari voting | 83,87 | +12,45 [+9,62; +15,55] |
| Span sempurna, keputusan kosong dari voting | 85,45 | +14,04 [+11,48; +16,93] |

| kelompok | n | voting | M2 | oracle 4 LLM | oracle 4 LLM + M2 | oracle + QLoRA | keputusan sempurna | span sempurna |
|---|---|---|---|---|---|---|---|---|
| < 9 kata | 267 | 73,19 | 80,15 | 81,32 | 89,64 | 90,94 | 83,55 | 87,64 |
| >= 9 kata | 173 | 68,68 | 81,99 | 78,69 | 88,82 | 89,94 | 84,37 | 82,08 |

Definisi: *oracle* = per soal Score tertinggi di antara kandidat. *Keputusan kosong sempurna, span dari voting*: soal tak terjawab selalu kosong (100); soal berjawaban memakai span voting, dan bila voting kosong dipakai kandidat LLM non-kosong pertama menurut prioritas 14B, 8B, "tipe", Q25 (0 bila semuanya kosong). *Span sempurna, keputusan kosong dari voting*: bila voting menjawab dan gold berjawaban = 100; voting menjawab dan gold kosong = 0; voting kosong dan gold kosong = 100; voting kosong dan gold berjawaban = 0. Pembacaan: **oracle terbaik dari empat LLM (80,29) masih di bawah M2 aktual (80,88)**; memperbaiki keputusan kosong menaikkan voting +12,45 dan memperbaiki span menaikkan +14,04, jadi kedua jenis kesalahan sebanding. Oracle bukan skor yang dapat dicapai (memilih dengan melihat gold).

## 5. Beda validation dan test

**Statistik teks (tanpa label test):**

| ciri | train | validation | test |
|---|---|---|---|
| context kata rata-rata | 79,48 | 81,13 | 106,86 |
| context median | 68,00 | 68,00 | 104,00 |
| soal kata rata-rata | 5,77 | 5,86 | 9,73 |
| soal median | 5,00 | 6,00 | 9,00 |
| % soal >= 9 kata | 7,83 | 8,64 | 51,47 |
| % context == | 0,02 | 0,00 | 0,00 |
| % context [[ / {{ | 0,42 | 0,45 | 0,16 |
| % context tag <...> | 0,55 | 0,40 | 0,47 |
| % context entitas &..; | 0,00 | 0,00 | 0,10 |
| % context '' (kursif/tebal) | 0,05 | 0,25 | 0,00 |
| % context tabel / | 0,00 | 0,00 | 0,00 |
| % context () kosong | 2,20 | 1,25 | 0,83 |
| % context rujukan [1] | 36,99 | 36,69 | 18,04 |
| % context baris baru | 0,00 | 0,00 | 0,00 |
| % context spasi ganda | 2,67 | 2,00 | 1,50 |

**Kata tanya (% soal):**

| kata tanya | validation % | test % |
|---|---|---|
| apa | 18,3 | 28,8 |
| siapa | 16,4 | 17,9 |
| berapa | 15,8 | 14,3 |
| kapan | 19,3 | 10,2 |
| mana | 2,8 | 9,7 |
| apakah | 15,6 | 8,7 |
| dimana/kemana/darimana | 5,5 | 5,0 |
| lainnya | 3,5 | 2,4 |
| mengapa/kenapa | 1,3 | 1,8 |
| bagaimana | 1,4 | 1,1 |

**Klasifier TF-IDF validation vs test** (regresi logistik, 5-fold CV, tanpa label jawaban; AUC 0,5 = tak dapat dibedakan):

| fitur | AUC (5-fold CV) |
|---|---|
| soal + context (kata 1-2) | 0,957 |
| soal saja | 0,859 |
| context saja | 0,958 |
| hanya panjang soal dan context | 0,738 |

Test dapat dibedakan dari validation hampir sempurna (AUC 0,957), bahkan hanya dari teks context (0,958) atau soal (0,859); panjang soal dan context saja sudah memberi 0,738. Perbedaan utama: soal test jauh lebih panjang (rata-rata 9,7 vs 5,9 kata; 51,5% soal >= 9 kata vs 8,6%), context lebih panjang (median 104 vs 68 kata), kata tanya "apa" dan "mana" lebih sering di test, "kapan" dan "apakah" lebih jarang. Sisa markup wiki: rujukan `[1]` ada di 36,7% context validation tetapi 18,0% test; entitas `&..;` ada di 10,3% context test dan 0% di train/validation; `''`, `[[`, `{{` lebih jarang di test. Jadi test bukan sampel acak dari distribusi yang sama dengan train/validation (**distribusi berbeda, terukur**; kaitannya dengan urutan model adalah HIPOTESIS).

**Skor pada 25% baris validation (dari 440) yang paling mirip test** (110 baris, ditentukan oleh probabilitas "test" dari klasifier; 44 di antaranya soal >= 9 kata, dibanding 173 dari 440 secara keseluruhan):

| model | Score 25% mirip test (n=110) | Score 75% sisanya (n=330) | Score semua 440 | selisih vs M2 pada 25% [CI95] |
|---|---|---|---|---|
| M2 3 model | 71,53 | 83,99 | 80,88 | - |
| Qwen3-8B fs2 | 60,57 | 66,96 | 65,36 | -10,96 [-20,25; -1,07] |
| Qwen3-14B fs2 | 65,89 | 70,86 | 69,61 | -5,65 [-15,07; +3,59] |
| Qwen3-14B "tipe" | 63,10 | 71,78 | 69,61 | -8,43 [-17,63; +0,22] |
| Qwen2.5-14B fs2 | 62,60 | 69,74 | 67,95 | -8,94 [-17,63; -0,36] |
| Qwen3-32B fs2 | 64,56 | 66,76 | 66,21 | -6,97 [-16,89; +1,67] |
| Voting 4 LLM | 65,53 | 73,38 | 71,42 | -6,00 [-15,32; +2,92] |
| QLoRA Qwen3-8B | 48,53 | 42,96 | 44,35 | -23,00 [-34,03; -11,78] |
| Self-training (fold 0) | 69,45 | 85,36 | 81,38 | -2,09 [-6,87; +2,98] |

Ketahanan terhadap definisi kemiripan (Score 25% teratas, n = 110):

| kemiripan dihitung dari | M2 | voting | 14B | 8B | Q25 | 32B | soal >= 9 kata di subset |
|---|---|---|---|---|---|---|---|
| soal + context (utama) | 71,53 | 65,53 | 65,89 | 60,57 | 62,60 | 64,56 | 44 |
| hanya context | 70,60 | 66,08 | 65,89 | 62,03 | 64,05 | 64,41 | 44 |
| hanya soal | 80,03 | 68,42 | 64,28 | 60,08 | 65,00 | 63,42 | 67 |

**Apakah urutannya jadi LLM > M2? Tidak.** M2 tetap lebih tinggi dari semua LLM pada 25% baris paling mirip test, dengan ketiga definisi kemiripan. Selisihnya mengecil (voting - M2 = -6,00 [-15,32; +2,92] pada 25% teratas vs -9,46 [-13,29; -5,83] pada seluruh 440) dan interval untuk 14B, "tipe", 32B, dan voting melewati 0 (tidak terbukti berbeda), tetapi nilai titiknya tidak pernah berbalik. Subset 110 baris kecil dan kemiripan lewat teks hanya mewakili sebagian pergeseran; urutan yang berbalik di test (14B 78,49 > M2 68,03) **tidak dapat direproduksi di validation lewat pemilihan baris**.

## 6. Rincian Score voting dan M2 (440 baris)

n < 20 ditandai di nama kelompok. "kosong %" = persen jawaban kosong model. Kata tanya dari teks soal; negasi = soal memuat tidak, bukan, belum, tanpa, tak, jangan, nggak, tiada, kecuali.

| dimensi | kelompok | n | % tak terjawab (gold) | Score M2 | Score voting | Score 14B | voting - M2 | kosong M2 % | kosong voting % |
|---|---|---|---|---|---|---|---|---|---|
| kata tanya | apa | 102 | 43,1 | 78,5 | 63,6 | 61,3 | -14,9 | 51,0 | 31,4 |
| kata tanya | kapan | 77 | 26,0 | 85,2 | 84,6 | 83,9 | -0,6 | 28,6 | 23,4 |
| kata tanya | siapa | 72 | 36,1 | 73,4 | 70,0 | 66,4 | -3,4 | 40,3 | 30,6 |
| kata tanya | apakah | 67 | 38,8 | 84,8 | 73,1 | 71,6 | -11,6 | 43,3 | 34,3 |
| kata tanya | berapa | 61 | 49,2 | 86,8 | 75,9 | 72,6 | -11,0 | 50,8 | 39,3 |
| kata tanya | dimana/kemana/darimana (n<20) | 18 | 55,6 | 81,7 | 67,5 | 67,5 | -14,2 | 61,1 | 50,0 |
| kata tanya | mana (n<20) | 15 | 66,7 | 93,3 | 56,0 | 60,0 | -37,3 | 66,7 | 33,3 |
| kata tanya | mengapa/kenapa (n<20) | 11 | 63,6 | 58,7 | 66,9 | 66,9 | 8,2 | 81,8 | 54,5 |
| kata tanya | lainnya (n<20) | 11 | 0,0 | 67,4 | 66,4 | 66,1 | -1,0 | 0,0 | 0,0 |
| kata tanya | bagaimana (n<20) | 6 | 50,0 | 83,3 | 55,1 | 55,1 | -28,2 | 66,7 | 50,0 |
| panjang soal | 9-12 kata | 158 | 51,3 | 82,3 | 69,5 | 67,2 | -12,8 | 55,1 | 38,0 |
| panjang soal | 5-6 kata | 145 | 30,3 | 79,5 | 71,4 | 69,9 | -8,2 | 38,6 | 25,5 |
| panjang soal | 1-4 kata | 67 | 37,3 | 83,4 | 74,7 | 73,8 | -8,7 | 38,8 | 35,8 |
| panjang soal | 7-8 kata | 55 | 36,4 | 77,9 | 76,2 | 72,0 | -1,7 | 38,2 | 30,9 |
| panjang soal | 13+ kata (n<20) | 15 | 40,0 | 79,2 | 60,2 | 65,2 | -19,0 | 46,7 | 26,7 |
| panjang context | <= 50 kata | 130 | 39,2 | 86,6 | 78,4 | 75,4 | -8,3 | 46,2 | 40,0 |
| panjang context | 51-80 kata | 128 | 43,0 | 83,0 | 70,4 | 66,9 | -12,6 | 44,5 | 32,0 |
| panjang context | 81-120 kata | 113 | 39,8 | 76,2 | 68,3 | 69,2 | -8,0 | 46,9 | 31,0 |
| panjang context | > 120 kata | 69 | 36,2 | 73,6 | 65,3 | 64,3 | -8,3 | 39,1 | 20,3 |
| negasi | tanpa negasi | 386 | 39,6 | 80,9 | 71,3 | 69,3 | -9,6 | 44,6 | 32,4 |
| negasi | soal bernegasi | 54 | 42,6 | 81,1 | 72,6 | 72,0 | -8,5 | 46,3 | 31,5 |

## 7. Voting: metrik pemilih dan kesepakatan

**Metrik kemiripan antar-kandidat:** F1 token (dipakai V) vs 0,5 EM + 0,5 F1. Validation 440: 71,42 vs 71,45 (+0,03 [+0,00; +0,10], 1 jawaban berbeda). Pada soal test (voting dihitung pada kandidat yang tersedia), jumlah jawaban yang berubah bila memakai 0,5 EM + 0,5 F1: >= 9 kata 5 dari 996, 7-8 kata 3 dari 257, 5-6 kata 0 dari 430, jadi **pilihan metrik hampir tidak berpengaruh**.

**Kesepakatan empat LLM di test** (jawaban sama setelah `normalize()`; 1-4 kata tidak punya prediksi LLM, jadi "tidak ada"):

| kelompok | n | 4/4 sepakat | 3/4 | 2/4 (2+1+1) | 2/4 (2+2) | beda semua | % 4/4 | jawaban berubah bila pemilih 0,5EM+0,5F1 |
|---|---|---|---|---|---|---|---|---|
| >= 9 kata (996) | 996 | 581 | 241 | 93 | 64 | 17 | 58,3 | 5 |
| 7-8 kata (257) | 257 | 136 | 69 | 26 | 20 | 6 | 52,9 | 3 |
| 5-6 kata (430) | 430 | 250 | 93 | 43 | 30 | 14 | 58,1 | 0 |
| 1-4 kata (252) | 252 | tidak ada | tidak ada | tidak ada | tidak ada | tidak ada | - | tidak ada |

**Jumlah LLM yang kosong per soal test:**

| kelompok | 0 LLM kosong | 1 LLM kosong | 2 LLM kosong | 3 LLM kosong | 4 LLM kosong |
|---|---|---|---|---|---|
| >= 9 kata (996) | 807 | 54 | 18 | 19 | 98 |
| 7-8 kata (257) | 173 | 15 | 9 | 16 | 44 |
| 5-6 kata (430) | 294 | 29 | 16 | 16 | 75 |

**Kesepakatan vs akurasi di validation (440):**

| kesepakatan | n (validation 440) | % gold tak terjawab | Score voting | Score M2 | EM voting % |
|---|---|---|---|---|---|
| 4/4 | 245 | 44,9 | 84,6 | 87,6 | 82,0 |
| 3/4 | 119 | 30,3 | 63,3 | 75,0 | 57,1 |
| 2/4 | 68 | 36,8 | 46,1 | 67,5 | 38,2 |
| beda semua | 8 | 62,5 | 3,4 | 76,4 | 0,0 |

Bahkan saat keempat LLM sepakat (4/4) voting (84,6) masih di bawah M2 (87,6) di validation; pada 3/4 dan 2/4 selisihnya jauh lebih besar. Kesepakatan 4/4 terjadi pada 58,3% soal test >= 9 kata dan 52,9% soal 7-8 kata.

## 8. Pasca-proses: "mirip", "beda_huruf", "dibuang"

Aturan `to_context_span`: persis -> dipakai; beda huruf besar/kecil -> potongan asli; selain itu jendela kata dengan F1 tertinggi (>= 0,5) = "mirip", kalau tidak "dibuang" (jawaban kosong). Poin = selisih Score antara jawaban pasca-proses dan keluaran mentah bila dipakai apa adanya, dibagi 440 (positif = diselamatkan).

| model | jenis | n validation | Score hasil pasca-proses | Score bila keluaran mentah dipakai | poin Score 440: diselamatkan(+)/hilang(-) | benar penuh setelah pasca-proses | n test (996) |
|---|---|---|---|---|---|---|---|
| Qwen3-14B fs2 | mirip | 11 | 18,85 | 15,00 | 0,10 | 1 | 19,00 |
| Qwen3-14B fs2 | beda_huruf | 1 | 100,00 | 100,00 | 0,00 | 1 | 9,00 |
| Qwen3-14B fs2 | dibuang | 1 | 100,00 | 0,00 | 0,23 | 1 | 1,00 |
| Qwen3-8B fs2 | mirip | 9 | 18,98 | 14,22 | 0,10 | 1 | 14,00 |
| Qwen3-8B fs2 | beda_huruf | 7 | 46,43 | 46,43 | 0,00 | 3 | 11,00 |
| Qwen3-8B fs2 | dibuang | 3 | 66,67 | 4,35 | 0,42 | 2 | 3,00 |
| Qwen3-14B "tipe" | mirip | 7 | 9,00 | 10,88 | -0,03 | 0 | 15,00 |
| Qwen3-14B "tipe" | beda_huruf | 4 | 58,52 | 58,52 | 0,00 | 2 | 8,00 |
| Qwen3-14B "tipe" | dibuang | 1 | 100,00 | 0,00 | 0,23 | 1 | 0,00 |
| Qwen2.5-14B fs2 | mirip | 15 | 17,52 | 16,55 | 0,03 | 0 | 25,00 |
| Qwen2.5-14B fs2 | beda_huruf | 1 | 25,00 | 25,00 | 0,00 | 0 | 9,00 |
| Qwen2.5-14B fs2 | dibuang | 4 | 75,00 | 2,27 | 0,66 | 3 | 7,00 |
| Qwen3-32B fs2 | mirip | 12 | 35,96 | 26,04 | 0,27 | 3 | - |
| Qwen3-32B fs2 | beda_huruf | 2 | 66,67 | 66,67 | 0,00 | 1 | - |
| Qwen3-32B fs2 | dibuang | 2 | 50,00 | 10,00 | 0,18 | 1 | - |

Total per model (poin Score 440): Qwen2.5-14B fs2 0,69; Qwen3-14B "tipe" 0,20; Qwen3-14B fs2 0,32; Qwen3-32B fs2 0,45; Qwen3-8B fs2 0,52. **Pasca-proses tidak merugikan secara berarti; ia menyelamatkan terutama kasus "dibuang"** (keluaran berupa kalimat penjelasan pada soal tak terjawab menjadi kosong yang benar).

**Contoh keluaran mentah:**

| model | jenis | soal | gold | keluaran mentah | jawaban pasca-proses | Score mentah | Score pasca |
|---|---|---|---|---|---|---|---|
| Qwen3-14B fs2 | mirip | Mengapa SMEA Semarang sebelum tahun 1974 tidak mampu menampung pendaft | semakin banyak animo masyarakat | karena semakin banyak animo masyarakat untuk masuk SMEA | semakin banyak animo masyarakat untuk masuk SMEA | 33,3 | 36,4 |
| Qwen3-14B fs2 | mirip | Zat apa yang terkandung dalam Temu lawak? | 48-59,64 % zat tepung, 1,6-2,2 % kurkumin dan 1,48 | zat tepung, kurkumin, dan minyak asiri | % minyak asiri dan | 26,1 | 15,0 |
| Qwen3-14B fs2 | mirip | siapakah kaisar terlama pada Dinasti Han? | Kaisar Wu | Kaisar Wu (Wudi) | Kaisar Wu | 40,0 | 100,0 |
| Qwen3-14B fs2 | mirip | Mengapa kelahiran Yesus diperingati? | - | Natal adalah hari raya umat Kristen yang diperingati setiap tahun oleh umat Kristiani pada | adalah hari raya umat Kristen yang diperingati setiap tahun oleh umat  | 0,0 | 0,0 |
| Qwen3-14B fs2 | mirip | Etnis apakah yang semua masyarakatnya memeluk agama Islam di Aceh? | - | Etnis asli yang ada di Aceh selain Nias. | asli yang ada di Aceh hanya etnis Nias | 0,0 | 0,0 |
| Qwen3-14B fs2 | mirip | Apa alasan Ogilvy bisa kuliah di Fettes atau Oxford University? | - | dengan beasiswa | beasiswa | 0,0 | 0,0 |
| Qwen3-14B fs2 | beda_huruf | Apa nama seni bela diri yang tidak modern dari Nusantara? | Pencak silat | pencak silat | Pencak silat | 100,0 | 100,0 |
| Qwen3-14B fs2 | dibuang | Berapakah umur agama Buddha pada tahun 2021? | - | 2021 - 2 = 2019 tahun | - | 0,0 | 100,0 |
| Qwen3-8B fs2 | mirip | Pada umur berapakah Muhammad menerima wahyu saat menjadi nabi? | - | 40 tahun 6 bulan 8 hari | 40 tahun 6 bulan dan 8 hari | 0,0 | 0,0 |
| Qwen3-8B fs2 | mirip | Mengapa Kerajaan Joseon berakhir? | 1897 | karena beralih menjadi Kekaisaran Han Raya dengan Kaisar Gojong sebagai pemimpinnya | beralih menjadi Kekaisaran Han Raya dengan Kaisar Gojong sebagai pemim | 0,0 | 0,0 |
| Qwen3-8B fs2 | mirip | Zat apa yang terkandung dalam Temu lawak? | 48-59,64 % zat tepung, 1,6-2,2 % kurkumin dan 1,48 | zat tepung, kurkumin, minyak asiri | % zat tepung | 22,7 | 10,5 |
| Qwen3-8B fs2 | beda_huruf | Apa yang bukan arti dari Al-Kahf? | - | penghuni-penghuni gua | Penghuni-Penghuni Gua | 0,0 | 0,0 |
| Qwen3-8B fs2 | beda_huruf | Etnis apakah yang semua masyarakatnya memeluk agama Islam di Aceh? | - | sebagian besar penduduk Aceh | Sebagian besar penduduk Aceh | 0,0 | 0,0 |
| Qwen3-8B fs2 | beda_huruf | Apakah nama kelompok yang tidak mempercayai adanya tuhan ? | Ateisme | ateisme | Ateisme | 100,0 | 100,0 |
| Qwen3-8B fs2 | dibuang | Apa yang bukan warna bendera Israel? | - | merah | - | 0,0 | 100,0 |
| Qwen3-8B fs2 | dibuang | Di mana HootSuite didirikan? | - | di Leiden, Netherlands | - | 0,0 | 100,0 |
| Qwen3-8B fs2 | dibuang | Apa itu hemiplegia? | suatu kondisi terganggunya fungsi otak dan jaringa | jenis lumpuh otak yang mengganggu gerakan | - | 13,0 | 0,0 |
| Qwen3-14B "tipe" | mirip | Apa penyebab Kekaisaran Mali jatuh? | Tidak ada satu orangpun yang menguasai Manden sete | Mandinka yang mengakibatkan kehancuran kekaisarannya | Mandinka sendirilah yang mengakibatkan kehancuran kekaisarannya | 6,3 | 5,9 |
| Qwen3-14B "tipe" | mirip | Apa alasan Ogilvy bisa kuliah di Fettes atau Oxford University? | - | dengan beasiswa | beasiswa | 0,0 | 0,0 |
| Qwen3-14B "tipe" | mirip | Apa bahasa yang digunakan Suku Anak Dalam di Indonesia ? | Minangkabau | kesamaan bahasa dengan suku Minangkabau | kesamaan bahasa dan adat dengan suku Minangkabau | 16,7 | 12,5 |
| Qwen3-14B "tipe" | beda_huruf | darimanakah asal kata Stroganov ? | bahasa Rusia | dari asal-usulnya di Rusia pertengahan abad ke-19 | Dari asal-usulnya di Rusia pertengahan abad ke-19 | 9,1 | 9,1 |
| Qwen3-14B "tipe" | beda_huruf | Adanya ketidakseimbangan antara kebutuhan manusia yang tidak terbatas  | ekonomi | inti masalah ekonomi | Inti masalah ekonomi | 25,0 | 25,0 |
| Qwen3-14B "tipe" | beda_huruf | Apa jenis gitar yang tanpa penguatan elektrik akan menghasilkan suara  | Gitar listrik | gitar listrik | Gitar listrik | 100,0 | 100,0 |
| Qwen3-14B "tipe" | dibuang | Ada berapa nama lain dari Sungai Kongo? | - | satu | - | 0,0 | 100,0 |
| Qwen2.5-14B fs2 | mirip | Siapakah yang menemukan kamera? | 1826 | Joseph Nicepore Niepce dan Louis Daguerre | 1826, Joseph Nicepore Niepce | 0,0 | 20,0 |
| Qwen2.5-14B fs2 | mirip | Mengapa SMEA Semarang sebelum tahun 1974 tidak mampu menampung pendaft | semakin banyak animo masyarakat | sebab semakin banyak animo masyarakat untuk masuk SMEA | semakin banyak animo masyarakat untuk masuk SMEA | 33,3 | 36,4 |
| Qwen2.5-14B fs2 | mirip | Apakah pengertian dari ion poliatomik? | ion yang terdiri dari satu molekul dengan atom-ato | suatu ion yang terdiri dari satu molekul dengan atom-atom berikutan kovalen atau dari suat | suatu ion yang terdiri dari satu molekul dengan atom-atom berikatan ko | 47,8 | 49,3 |
| Qwen2.5-14B fs2 | beda_huruf | Adanya ketidakseimbangan antara kebutuhan manusia yang tidak terbatas  | ekonomi | inti masalah ekonomi | Inti masalah ekonomi | 25,0 | 25,0 |
| Qwen2.5-14B fs2 | dibuang | Dimana Persekutuan Advent dibentuk? | Amerika Serikat | tidak disebutkan secara spesifik dalam konteks, namun diketahui Victor T. Houteff, pendiri | - | 9,1 | 0,0 |
| Qwen2.5-14B fs2 | dibuang | Apa yang bukan warna bendera Israel? | - | merah | - | 0,0 | 100,0 |
| Qwen2.5-14B fs2 | dibuang | Siapakah penyebab krisis ekonomi Indonesia tahun 1998? | - | devaluasi di musim夏令营助手似乎误解了问题，没有直接从提供的上下文中提取答案。根据上下文，可以总结出导致1998年印尼经济危机的一个关键因素是“devaluasi | - | 0,0 | 100,0 |
| Qwen3-32B fs2 | mirip | Pada umur berapakah Muhammad menerima wahyu saat menjadi nabi? | - | 40 tahun 6 bulan dan 8 hari (atau 39 tahun 3 bulan 8 hari) | tahun kamariah (penanggalan berdasarkan bulan), atau 39 tahun 3 bulan  | 0,0 | 0,0 |
| Qwen3-32B fs2 | mirip | Siapakah yang menemukan kamera? | 1826 | Joseph Nicepore Niepce dan Louis Daguerre | 1826, Joseph Nicepore Niepce | 0,0 | 20,0 |
| Qwen3-32B fs2 | mirip | Mengapa SMEA Semarang sebelum tahun 1974 tidak mampu menampung pendaft | semakin banyak animo masyarakat | karena semakin banyak animo masyarakat untuk masuk SMEA | semakin banyak animo masyarakat untuk masuk SMEA | 33,3 | 36,4 |
| Qwen3-32B fs2 | beda_huruf | Kapan R.M.A.A. Koesoemo Oetoyo diangkat menjadi bupati ? | 1905 | Tahun 1905. | tahun 1905 | 33,3 | 33,3 |
| Qwen3-32B fs2 | beda_huruf | Apa jenis gitar yang tanpa penguatan elektrik akan menghasilkan suara  | Gitar listrik | gitar listrik | Gitar listrik | 100,0 | 100,0 |
| Qwen3-32B fs2 | dibuang | Siapa yang bukan istri Abimanyu? | - | Utari adalah istri Abimanyu, sehingga pertanyaan "Siapa yang bukan istri Abimanyu?" tidak  | - | 0,0 | 100,0 |
| Qwen3-32B fs2 | dibuang | berapakah luas Barcelona? | 100,4km² | 100,4 km² | - | 20,0 | 0,0 |

**Format keluaran (dugaan bug):**

| model | val: output > 15 kata | val: output mengandung huruf CJK | val: output > 64 token (diduga terpotong) | val: jenis non-persis % | test: output memuat CJK | test: jenis non-persis % |
|---|---|---|---|---|---|---|
| Qwen3-14B fs2 | 18 | 1 | 0 | 3,0 | 0,0 | 2,9 |
| Qwen3-8B fs2 | 11 | 1 | 0 | 4,3 | 0,0 | 2,8 |
| Qwen3-14B "tipe" | 19 | 1 | 1 | 2,7 | 0,0 | 2,3 |
| Qwen2.5-14B fs2 | 16 | 3 | 0 | 4,5 | 3,0 | 4,1 |
| Qwen3-32B fs2 | 16 | 1 | 0 | 3,6 | - | - |
| Sailor2-8B fs2 | 115 | 4 | 0 | 84,1 | 0,0 | 85,2 |
| QLoRA Qwen3-8B | 16 | 1 | 0 | 0,2 | 0,0 | 2,4 |

Sailor2-8B tidak mengikuti format (84,1% keluaran bukan potongan persis, 115 dari 440 keluaran > 15 kata, Score 42,26): ini masalah model, bukan kode (kode dan prompt sama dengan model lain yang 2,7-4,5%). Qwen2.5-14B kadang mengeluarkan huruf CJK (3 dari 996 di test); pemetaan "mirip" menangkapnya tetapi kadang menghasilkan serpihan (contoh "% minyak asiri dan").

## Ringkasan (maksimal 60 baris)

**Tabel 1/3/4 (440 baris validation; poin = poin Score hilang):**

| Model | Score | a kosongkan | b dijawab | c batas | d salah |
|---|---|---|---|---|---|
| M2 3 model | 80,88 | 27 (6,14) | 6 (1,36) | 47 (7,53) | 18 (4,09) |
| Qwen3-14B fs2 | 69,61 | 14 (3,18) | 55 (12,50) | 68 (10,84) | 17 (3,86) |
| QLoRA Qwen3-8B | 44,35 | 0 (0,00) | 176 (40,00) | 61 (9,51) | 27 (6,14) |
| Self-training (fold 0) | 81,38 | 20 (4,55) | 10 (2,27) | 53 (8,39) | 15 (3,41) |
| Voting 4 LLM | 71,42 | 15 (3,41) | 49 (11,14) | 63 (9,94) | 18 (4,09) |

| QLoRA (Bagian 3) | EM | F1 | Score |
|---|---|---|---|
| voting (440) | 67,05 | 75,79 | 71,42 |
| keputusan voting + span QLoRA | 67,05 | 75,40 | 71,22 (-0,20 [-2,21; +1,78]) |

| Oracle (Bagian 4) | Score |
|---|---|
| Voting 4 LLM (aktual) | 71,42 |
| M2 3 model (aktual) | 80,88 |
| Oracle: kandidat terbaik dari 4 LLM | 80,29 |
| Oracle: 4 LLM + M2 | 89,32 |
| Oracle: 4 LLM + M2 + QLoRA | 90,55 |
| Keputusan kosong sempurna, span dari voting | 83,87 |
| Span sempurna, keputusan kosong dari voting | 85,45 |

| Validation vs test (Bagian 5) | hasil |
|---|---|
| AUC TF-IDF (soal+context / soal / context) | 0,957 / 0,859 / 0,958 |
| Score 25% paling mirip test (n=110) | M2 71,53, 14B 65,89, voting 65,53: M2 tetap tertinggi, urutan tidak berbalik |

**15 contoh batas salah voting (soal / gold / prediksi):**

- terlalu pendek: Theodor Adorno, Walter Benjamin, dan Jürgen Habe / "anggota Mazhab Frankfurt" / "Mazhab Frankfurt"
- terlalu panjang: Siapa yang melantik Raden Said Soekanto Tjokrodi / "Soekarno" / "Presiden Soekarno"
- terlalu panjang: Kapan Pieter Willem Botha menjabat sebagai perda / "1978 hingga 1984" / "dari 1978 hingga 1984"
- terlalu panjang: Adanya ketidakseimbangan antara kebutuhan manusi / "ekonomi" / "Inti masalah ekonomi"
- terlalu panjang: Apa maksud konsumsi dalam Ekonomi? / "kegiatan yang bertujuan mengurangi a" / "suatu kegiatan yang bertujuan mengurangi"
- terlalu panjang: Berapakah anak Susilo Bambang Yudhoyono? / "dua" / "dua anak lelaki"
- terlalu pendek: Kapan Pertempuran Tassafaronga terjadi ? / "malam hari tanggal 30 November 1942" / "30 November 1942"
- terlalu panjang: Kapan Sir Winston Leonard Spencer Churchill  men / "Mei 1940" / "bulan Mei 1940"
- terlalu panjang: Apakah pengertian dari ion poliatomik? / "ion yang terdiri dari satu molekul d" / "suatu ion yang terdiri dari satu molekul"
- terlalu pendek: Apa anatomi otak burung? / "memiliki otak yang relatif besar dib" / "otak yang relatif besar dibandingkan den"
- terlalu panjang: Apa yang dimaksud dengan telepon ? / "alat komunikasi yang digunakan untuk" / "alat komunikasi yang digunakan untuk men"
- terlalu panjang: dari partai apakah Prof. Dr. Ir. Fadel Muhammad  / "Golkar" / "Partai Golkar"
- terlalu pendek: Apakah sistem politik negara Taiwan? / "asas demokrasi dan liberalisme" / "demokrasi dan liberalisme"
- terlalu panjang: dari manakah asal kata sakramental? / "Bahasa Latin" / "Bahasa Latin sacramentum"
- terlalu panjang: Dimana letak Kensington ? / "borough kerajaan Kensington dan Chel" / "Kensington Gardens di borough kerajaan K"

**Tiga sumber kehilangan poin terbesar (voting, validation):** (1) **b** dijawab padahal kosong: 49 soal, 11,14 poin; (2) **c** batas salah: 63 soal, 9,94 poin (39 terlalu panjang, 18 terlalu pendek); (3) **d** salah bagian: 18 soal, 4,09 poin ((a) dikosongkan 3,41 poin). Untuk M2 urutannya c 7,53, a 6,14, d 4,09 (b 1,36).
**Dugaan bug (ada bukti, dipisah dari hipotesis):** tidak ditemukan bug kode yang menjelaskan selisih validation-test. QLoRA tak pernah kosong **bukan bug** (data latih tanpa soal kosong, 0 dari 4.491 target "TIDAK ADA"). Sailor2 84% keluaran bukan potongan persis (model tidak patuh format). Qwen2.5 kadang CJK (3/996 test). Pemetaan "mirip" kadang menghasilkan serpihan; efek jenis "mirip" -0,03 sampai +0,27 poin, total pasca-proses +0,20 sampai +0,69 poin per model (positif).
**HIPOTESIS (tidak diuji):** LLM terlalu panjang karena menyertakan kata jenis (Presiden, Partai, Kabupaten, bulan); pergeseran distribusi test (soal/context lebih panjang, markup lebih sedikit) mengubah urutan model; menambah soal kosong pada data latih QLoRA memulihkan keputusan kosong.
**Selisih antar-model (Score 440, bootstrap 1000x, CI95):**
- Voting 4 LLM - Qwen3-14B fs2: +1,81 [+0,29; +3,40]
- Voting 4 LLM - M2 3 model: -9,46 [-13,29; -5,83]
- Qwen3-14B fs2 - Qwen3-8B fs2: +4,25 [+0,79; +7,54]
- QLoRA - Qwen3-14B (264 soal berjawaban): +3,73 [-0,27; +8,23]; Self-training fold 0 - M2: +0,50 [-1,59; +2,53]

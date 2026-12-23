# Perbandingan semua percobaan (diperbarui 23 Des 2026, setelah skor V)

Dibuat dari CSV prediksi di `outputs/` dan skor Codabench yang tercatat di `reports/experiments.md`. Skor test hanya ada untuk file yang disubmit; kolom lain dihitung dari prediksi tanpa label test. Tidak ada angka yang dikarang: sel kosong berarti tidak ada datanya. Tabel mentah: `outputs/report_comparison/*.csv`.

**Catatan penting untuk membaca:** himpunan validation berbeda antar tabel (2003 soal penuh untuk M1 dan M2; 440 baris untuk model LLM = 300 acak + 173 soal >= 9 kata; 173 soal >= 9 kata). Skor validation tidak memprediksi skor test (Fase 28): urutan model di validation berkebalikan dengan di Codabench.

## 1. Skor Codabench (test, 1.935 soal)
| percobaan | ID Codabench | EM | F1 | Score | selisih vs 78,49 | selisih vs 68,03 | terjawab | kosong | kosong_pct | beda_dari_78_49 | beda_dari_68_03 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M2 3 model (xl42+xl13+mdb) | 1130559 | 63,98 | 72,09 | 68,03 | -10,46 | 0,00 | 1283 | 652 | 33,70 | 508 | 0 |
| M2 3 model + xlaug | 1141143 | 63,67 | 71,97 | 67,82 | -10,67 | -0,21 | 1282 | 653 | 33,70 | 542 | 75 |
| Rute Qwen3-8B (>=9 kata) | 1147096 | 73,28 | 81,54 | 77,41 | -1,08 | 9,38 | 1530 | 405 | 20,90 | 255 | 510 |
| Rute Qwen3-14B (>=9 kata) | 1149273 | 74,26 | 82,72 | 78,49 | 0,00 | 10,46 | 1524 | 411 | 21,20 | 0 | 508 |
| M2 xl5ep+verifier (<9 kata) + 14B (>=9 kata) | 1150509 | 74,01 | 82,79 | 78,40 | -0,09 | 10,37 | 1554 | 381 | 19,70 | 50 | 558 |
| 14B + penjaga verifier (gate) |  | 72,35 | 80,90 | 76,63 | -1,86 | 8,60 | 1511 | 424 | 21,90 | 135 | 499 |
| Self-training C3 | 1156292 | 73,23 | 81,66 | 77,45 | -1,04 | 9,42 | 1535 | 400 | 20,70 | 134 | 374 |
| V: voting empat LLM (>=9 kata) | 1157585 | 75,19 | 83,54 | 79,37 | 0,88 | 11,34 | 1521 | 414 | 21,40 | 74 | 496 |
| q7: V + voting empat LLM untuk soal 7-8 kata | 1158612 | 75,25 | 84,05 | 79,65 | 1,16 | 11,62 | 1555 | 380 | 19,60 | 186 | 608 |
| R: q7 + aturan batas jawaban dari train | 1159630 | 75,19 | 84,09 | 79,64 | 1,15 | 11,61 | 1555 | 380 | 19,60 | 192 | 598 |

EM/F1 dan ID dari hasil Codabench yang tercatat. Kolom "beda_dari_*" = jumlah jawaban yang berbeda dari file 78,49 dan dari file 68,03 (normalisasi huruf besar-kecil dan tanda baca). **Terbaik saat ini: q7 (voting empat LLM untuk soal >= 7 kata), 79,65; naik 0,28 dari V (79,37), di bawah ambang derau 0,5 sehingga tidak diklaim sebagai peningkatan. File R (q7 + aturan batas jawaban dari train) 79,64, turun 0,01 dari q7 (tidak terbukti berbeda); q7 tetap file terbaik.**

## 2. File test yang sudah dibuat tetapi belum atau tidak punya skor Codabench (diagnostik tanpa label)
| percobaan | skor Codabench | terjawab | kosong | kosong_pct | beda_dari_78_49 | beda_dari_68_03 |
|---|---|---|---|---|---|---|
| M2 + xl5ep ensemble (ganti xl42) | belum/tidak ada | 1317 | 618 | 31,90 | 526 | 107 |
| M2 3 model + verifier | belum/tidak ada | 1347 | 588 | 30,40 | 521 | 72 |
| M2 3 model + xlaug + xlpool | belum/tidak ada | 1281 | 654 | 33,80 | 545 | 93 |
| Self-training C1 | belum/tidak ada | 1494 | 441 | 22,80 | 394 | 358 |
| Self-training C2 | belum/tidak ada | 1475 | 460 | 23,80 | 194 | 314 |
| A: LLM memutuskan, span M2 | belum/tidak ada | 1525 | 410 | 21,20 | 385 | 280 |
| B: cadangan substring | belum/tidak ada | 1525 | 410 | 21,20 | 17 | 501 |
| S: kosongkan selektif | belum/tidak ada | 1519 | 416 | 21,50 | 5 | 503 |
| q5: V + voting empat LLM untuk soal 5-8 kata (tidak disubmit) | belum/tidak ada | 1562 | 373 | 19,30 | 340 | 762 |

## 3. Model LLM: validation 440 baris (300 acak + 173 soal >= 9 kata) dan test 996 soal >= 9 kata
| model | n | Score 440 | Score subset 300 | Score >=9 kata (173) | Score berjawaban | benar kosong % | kosong val % | gold kosong val % | test 996 kosong % | test 996 sepakat dg 14B % | test 996 jawab persis % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M2 3 model (pembanding, 440 baris sama) | 440 | 80,88 | 79,73 | 81,99 | 70,40 | 96,59 | 44,77 | 40,00 | 36,75 | 49,00 |  |
| Qwen3-8B fs2 | 440 | 65,36 | 65,91 | 63,87 | 67,65 | 61,93 | 27,95 | 40,00 | 11,95 | 74,40 | 85,54 |
| Qwen3-14B fs2 (dasar) | 440 | 69,61 | 70,70 | 67,04 | 70,19 | 68,75 | 30,68 | 40,00 | 12,55 | 100,00 | 84,64 |
| Qwen3-32B fs2 | 440 | 66,21 | 67,66 | 61,89 | 67,16 | 64,77 | 28,86 | 40,00 |  |  |  |
| Qwen2.5-14B fs2 | 440 | 67,95 | 68,23 | 65,82 | 67,80 | 68,18 | 30,91 | 40,00 | 15,06 | 73,69 | 81,53 |
| Qwen3-14B fs4 (soal panjang) | 440 | 69,77 | 70,67 | 67,50 | 69,70 | 69,89 | 31,59 | 40,00 |  |  |  |
| Qwen3-14B fs6 | 440 | 69,71 | 70,45 | 68,29 | 68,83 | 71,02 | 32,05 | 40,00 |  |  |  |
| Qwen3-14B prompt 'tipe' | 440 | 69,61 | 70,16 | 67,97 | 66,78 | 73,86 | 33,18 | 40,00 | 14,56 | 82,63 | 83,13 |
| Qwen3-14B prompt 'bukti' | 440 | 58,96 | 60,08 | 55,04 | 60,38 | 56,82 | 26,14 | 40,00 |  |  |  |
| Sailor2-8B-Chat fs2 | 440 | 42,26 | 43,90 | 37,89 | 37,09 | 50,00 | 27,73 | 40,00 | 17,17 | 25,40 | 14,76 |
| QLoRA Qwen3-8B | 440 | 44,35 | 49,37 | 34,97 | 73,92 | 0,00 | 0,00 | 40,00 | 1,31 | 61,45 | 97,59 |

Keterangan: "benar kosong %" = persentase soal tak terjawab (gold) yang dijawab kosong; "kosong val %" dibandingkan dengan "gold kosong val %" (40,0% di 440 baris). "Score berjawaban" = Score pada soal yang punya jawaban. "test 996 jawab persis %" = persentase keluaran model yang merupakan potongan persis passage. Model tanpa prediksi test tidak dijalankan di test.

## 4. Varian M2 di validation (2003 soal; pembanding tertera di kolom `pembanding`)
| varian | pembanding | Score validation | selisih | interval | putusan |
|---|---|---|---|---|---|
| xlaug sendiri | xl42 (81,25) | 80,87 | -0,38 | [-1.28; +0.51] | tidak terbukti berbeda |
| 3 model + xlaug | 3 model (81,85) | 81,51 | -0,34 | [-0.84; +0.17] | tidak terbukti berbeda |
| xlpool sendiri | xl42 (81,25) | 81,33 | 0,08 | [-0.66; +0.82] | tidak terbukti berbeda |
| 3 model + xlpool | 3 model (81,85) | 81,44 | -0,41 | [-0.93; +0.13] | tidak terbukti berbeda |
| 3 model + xlaug + xlpool | 3 model (81,85) | 81,31 | -0,54 | [-1.09; +0.01] | tidak terbukti berbeda |
| xl5ep sendiri | xl42 (81,25) | 81,43 | 0,18 | [-0.85; +1.19] | tidak terbukti berbeda |
| 3 model + xl5ep | 3 model (81,85) | 81,51 | -0,34 | [-0.94; +0.17] | tidak terbukti berbeda |
| 3 model, xl42 diganti xl5ep | 3 model (81,85) | 82,31 | 0,46 | [-0.20; +1.11] | tidak terbukti berbeda |
| xlsq sendiri | xl42 (81,25) | 80,39 | -0,85 | [-1.71; +0.01] | tidak terbukti berbeda |
| 3 model + xlsq | 3 model (81,85) | 81,54 | -0,31 | [-0.87; +0.24] | tidak terbukti berbeda |
| 3c-1 soup sendiri | xl42 sendiri (81,25) | 81,25 | 0,00 | [-0.75; +0.72] | tidak terbukti berbeda |
| 3c-1b soup sendiri | 3 model (81,85) | 81,25 | -0,60 | [-1.26; +0.04] | tidak terbukti berbeda |
| 3c-2 soup:mdb = 2:1 | 3 model (81,85) | 81,56 | -0,29 | [-0.79; +0.20] | tidak terbukti berbeda |
| 3c-3 soup:mdb:mdb13 = 2:1:1 | 3 model (81,85) | 81,55 | -0,30 | [-0.86; +0.27] | tidak terbukti berbeda |
| pemeriksa + ensemble (lambda dipilih di separuh validation) |  | 82,22 | 0,37 | [-0.26; +1.02] | tidak terbukti berbeda |
| xl5ep-swap + pemeriksa (lambda dipilih di separuh validation) |  | 82,88 | 1,03 | [+0.24; +1.78] | terbukti lebih baik |

Putusan memakai bootstrap berpasangan 1000x pada selisih Score dengan ambang noise 0,5. Dua baris terakhir memakai konfigurasi yang dipilih di separuh validation (bukan murni out-of-sample). Tak satu pun varian M2 yang menaikkan skor test: M2 3 model 68,03, dengan xlaug 67,82; varian lain tidak mendapat skor test.

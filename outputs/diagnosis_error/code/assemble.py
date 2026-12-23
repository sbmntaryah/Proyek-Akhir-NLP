import sys, io, contextlib; sys.path.insert(0, "/private/tmp/claude-501/s/736212730394/scratchpad/diag")
from common import *
NS2, NS = {}, {}
for f, nsx in (('p2.py', NS2), ('p3.py', NS), ('p4.py', NS)):
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(open(f).read(), f, 'exec'), nsx)
fm = lambda x, nd=2: f'{x:.{nd}f}'.replace('.', ',')
P = lambda n: pd.read_csv('parts/' + n)
d1, d2, d3, d4, d6 = P('t1_error_types.csv'), P('t1_split.csv'), P('t3_combo.csv'), P('t4_oracle.csv'), P('t6.csv')
t5a, t5b, t5c, t5d, t5w = pd.read_csv('parts/t5a.csv', index_col=0), P('t5b.csv'), P('t5c.csv'), P('t5d.csv'), pd.read_csv('parts/t5w.csv', index_col=0)
t7a, t7b, t7c, t8, t8e, t9 = P('t7a.csv'), P('t7b.csv'), P('t7c.csv'), P('t8.csv'), P('t8_ex.csv'), P('t9_format.csv')
SCs = {k: np.array([sc(i, p[i]) for i in IDS440]) for k, p in PRED.items()}
A_idx = np.array([not QV[i]['is_impossible'] for i in IDS440])
def pair(a, b, mask=None):
    x, y = SCs[a], SCs[b]
    if mask is not None: x, y = x[mask], y[mask]
    return ci(x, y)
L_ = []
w = L_.append
w('# Diagnosis kesalahan semua model yang pernah dicoba (validation, 440 baris yang sama)\n')
w('Dibuat 2026-12-23, CPU saja, dari CSV prediksi yang sudah ada (tanpa membaca pickle, tanpa menjalankan model). **Label hanya dari `train.jsonl` dan `validation.jsonl`; label test tidak dipakai dan test tidak dilabeli.** Tidak ada file submit dibuat. '
  'Kode: `outputs/diagnosis_error/code/` (skrip sementara per bagian; jalur `sys.path` dan folder `parts/` perlu disesuaikan bila dijalankan ulang). Tabel mentah: `outputs/diagnosis_error/tables/`. Angka dihitung ulang dari file CSV.\n')
w('**Himpunan pembanding:** 440 baris validation (300 acak seed 0 + 173 soal >= 9 kata, tanpa duplikat; 264 soal berjawaban, 176 tak terjawab; 267 soal < 9 kata, 173 soal >= 9 kata), sama dengan yang dipakai semua notebook LLM. '
  'Score = 50 x (EM + F1) per soal (maksimum atas jawaban gold), dirata-ratakan. Selisih antar-model memakai bootstrap berpasangan 1000x (seed 0), interval 95%; interval yang melewati 0 berarti **tidak terbukti berbeda**. '
  '"Poin Score hilang" = jumlah (100 - Score soal) dibagi 440, yaitu kontribusi tiap jenis kesalahan terhadap selisih dari 100.\n')
w('## 0. Ketersediaan prediksi\n')
av = pd.DataFrame([
 {'model': 'M1 (final)', 'sumber': '`predictions/m1_validation_final.csv`', 'status': 'ada'},
 {'model': 'M2 3 model (xl42+xl13+mdb)', 'sumber': '`m2_infer/outputs/m2_ens_span_..._validation_thr0.csv`', 'status': 'ada'},
 {'model': 'M2 xl5ep + verifier', 'sumber': 'hanya logits (.pkl) dan skor agregat validation penuh 82,88, lambda dipilih pada separuh validation (`m2_combo_final/combo_results.csv`)', 'status': '**tidak ada** (prediksi per soal tidak tersedia sebagai CSV)'},
 {'model': 'Qwen3-8B, Qwen3-14B fs2, "tipe", Qwen2.5-14B, Qwen3-32B', 'sumber': '`m3_*/..._validation_set_rows.csv`', 'status': 'ada (440 baris)'},
 {'model': 'Sailor2-8B, QLoRA Qwen3-8B', 'sumber': '`m3_sailor2_8b/`, `m3_qwen3_8b_lora/`', 'status': 'ada (440 baris)'},
 {'model': 'Self-training', 'sumber': '`m2_selftrain/outputs/xlself_f0/f1_validation_thr0.csv` (dua murid per lipatan, validation penuh)', 'status': 'ada untuk fold 0 dan fold 1; C3 (gabungan) **tidak ada** pada validation'},
 {'model': 'Voting 4 LLM', 'sumber': 'dihitung dari empat kandidat (aturan sama dengan V)', 'status': 'ada (dihitung)'},
 {'model': 'Tambahan: Qwen3-14B fs6, fs4long, "bukti"', 'sumber': '`m3_qwen14b_variants/`, `m3_prompts/`', 'status': 'ada'}])
w(md(av)); w('')
# ---------------- 1
w('## 1. Jenis kesalahan per model\n')
w('Jenis: **a** ada jawaban tetapi dikosongkan; **b** tidak ada jawaban tetapi dijawab; **c** bagian benar, batas salah (F1 > 0, EM = 0); **d** salah bagian (F1 = 0). n = jumlah soal, poin = poin Score yang hilang pada 440 baris.\n')
t = d1.copy()
t1 = pd.DataFrame({'model': t['model'], 'Score': t['Score'], 'benar penuh': t['benar penuh'],
    'a: n (poin)': [f"{int(a)} ({fm(b)})" for a, b in zip(t['a n'], t['a poin'])], 'b: n (poin)': [f"{int(a)} ({fm(b)})" for a, b in zip(t['b n'], t['b poin'])],
    'c: n (poin)': [f"{int(a)} ({fm(b)})" for a, b in zip(t['c n'], t['c poin'])], 'd: n (poin)': [f"{int(a)} ({fm(b)})" for a, b in zip(t['d n'], t['d poin'])], 'total poin hilang': t['total poin hilang']})
w(md(t1)); w('')
w('**Score, EM, F1 dipisah soal berjawaban (264) dan soal kosong (176).** Pada soal kosong EM = F1 = Score (kosong benar = 100, dijawab = 0).\n')
w(md(d2)); w('')
w('**Selisih antar-model (Score 440 baris; bootstrap berpasangan 1000x):**\n')
pp = [('Voting 4 LLM', 'Qwen3-14B fs2', None), ('Voting 4 LLM', 'M2 3 model', None), ('Qwen3-14B fs2', 'M2 3 model', None), ('Qwen3-14B fs2', 'Qwen3-8B fs2', None), ('Qwen3-14B fs2', 'Qwen2.5-14B fs2', None),
      ('Qwen3-14B fs2', 'Qwen3-32B fs2', None), ('Qwen3-14B "tipe"', 'Qwen3-14B fs2', None), ('Self-training (fold 0)', 'M2 3 model', None), ('QLoRA Qwen3-8B', 'Qwen3-14B fs2', A_idx), ('Voting 4 LLM', 'Qwen3-14B fs2', A_idx), ('M2 3 model', 'Qwen3-14B fs2', A_idx)]
bt = pd.DataFrame([{'A': a, 'B': b, 'himpunan': 'soal berjawaban (264)' if m is not None else 'semua 440', 'Score A - Score B [CI95]': pair(a, b, m), 'putusan': ('tidak terbukti berbeda' if (lambda r: r[0] <= 0 <= r[1])(boot_diff(SCs[a][m] if m is not None else SCs[a], SCs[b][m] if m is not None else SCs[b])[1:]) else 'terbukti berbeda')} for a, b, m in pp])
w(md(bt)); w('')
# ---------------- 2
d = NS2['d']; tp = d[d.kind.str.startswith('terlalu panjang')]; tpd = d[d.kind.str.startswith('terlalu pendek')]
w('## 2. Batas jawaban voting 4 LLM\n')
w(f"Soal berjawaban yang dijawab voting: {len(NS2['al'])}; dari 264 soal berjawaban, **{len(d)}** punya bagian benar tetapi batas salah (jenis c). Rinciannya: **{len(tp)} terlalu panjang** (prediksi memuat seluruh gold), **{len(tpd)} terlalu pendek** (gold memuat prediksi), {len(d) - len(tp) - len(tpd)} tumpang tindih sebagian (geser/campur).\n")
def topw(lst, n=6): return ', '.join(f'"{a}" ({b})' for a, b in collections.Counter(x for l in lst for x in l).most_common(n))
w('| Arah | n | kata lebih/kurang di awal (rata-rata) | di akhir (rata-rata) | kata yang paling sering di awal | kata yang paling sering di akhir |\n|---|---|---|---|---|---|')
w(f"| terlalu panjang | {len(tp)} | {fm(tp.pre.map(len).mean())} | {fm(tp.suf.map(len).mean())} | {topw(tp.pre)} | {topw(tp.suf)} |")
w(f"| terlalu pendek | {len(tpd)} | {fm(tpd.pre.map(len).mean())} | {fm(tpd.suf.map(len).mean())} | {topw(tpd.pre)} | {topw(tpd.suf)} |\n")
plen, glen = NS2['plen'], NS2['glen']; tl = NS2['tl']
w(f"**Panjang jawaban (kata, setelah normalisasi).** Voting pada soal berjawaban yang dijawab (n = {len(plen)}): rata-rata {fm(plen.mean())}, median {int(np.median(plen))}; gold pada soal yang sama: rata-rata {fm(glen.mean())}, median {int(np.median(glen))}. "
  f"Prediksi lebih panjang dari gold pada {(plen > glen).sum()} soal, lebih pendek pada {(plen < glen).sum()} soal, sama pada {(plen == glen).sum()} soal, jadi **kecenderungan terlalu panjang kira-kira {fm((plen > glen).sum() / max(1, (plen < glen).sum()), 1)} kali lebih sering daripada terlalu pendek**. "
  f"**Kebiasaan gold di train** (4.491 soal berjawaban): rata-rata {fm(tl.mean())} kata, median {int(np.median(tl))}, persentil 25/75/90 = {', '.join(str(int(v)) for v in np.percentile(tl, [25, 75, 90]))}; hanya 0,9% gold diawali kata fungsi (yang, di, pada, dengan, ...) dan 0,2% diakhiri kata fungsi; 30,2% diawali angka. Voting: 3,2% diawali kata fungsi, 0% diakhiri kata fungsi, 24,1% diawali angka. "
  "Jadi LLM tidak melanggar kebiasaan gold secara umum; selisihnya terkonsentrasi pada frasa yang ditambah di ujung (\"dan ...\", \"yang ...\", arah mata angin, keterangan tempat) dan kata jenis di depan nama (\"Presiden Soekarno\" vs gold \"Soekarno\", \"Partai Golkar\" vs \"Golkar\", \"Kabupaten Banyuwangi\" vs \"Banyuwangi\", \"bulan Mei 1940\" vs \"Mei 1940\").\n")
w('**30 contoh batas salah (acak, seed 0):**\n')
ex = d.sample(n=min(30, len(d)), random_state=0)[['kind', 'q', 'gold', 'pred']].copy()
ex['kind'] = ex['kind'].str.replace(r' \(.*\)', '', regex=True); ex['q'] = ex.q.str.slice(0, 70); ex['gold'] = ex.gold.str.slice(0, 70); ex['pred'] = ex.pred.str.slice(0, 70)
ex.columns = ['arah', 'soal', 'gold', 'prediksi voting']; w(md(ex)); w('')
EX15 = ex.head(15)
# ---------------- 3
w('## 3. QLoRA: kenapa hampir tidak pernah kosong?\n')
w('**Jawaban: bukan bug kode. Data latih QLoRA memang tidak memuat satu pun soal kosong (keputusan desain Fase 17), sehingga model tidak pernah belajar menghasilkan penanda "TIDAK ADA".** Bukti:\n')
w('| Pemeriksaan | Hasil |\n|---|---|')
w('| `train.jsonl` | 8.042 soal: 4.491 berjawaban (55,8%), 3.551 tak terjawab (44,2%); semua soal tak terjawab tidak punya `answers`, jadi `target_text` = "TIDAK ADA" |')
w('| Pembentukan data latih (notebook 37, sel 9) | `pool = [x for x in train if not x["is_impossible"]]`: hanya soal berjawaban; dibatasi 2.400 contoh (acak seed 0, panjang <= 640 token) |')
w('| Jumlah contoh dengan target "TIDAK ADA" di pool | **0** (dari 4.491) |')
w('| Proporsi soal kosong yang dilihat model | **0%** (train asli 44,2%) |')
w('| Protokol Fase 17 (`experiments.md`) | tertulis sebelum dijalankan: "hanya soal berjawaban ... tanpa contoh kosong"; keputusan jawab/kosong sengaja dibiarkan pada Qwen3-14B asli |')
w('| Masking label (notebook 37, `collate`) | benar: `lab[k, len(p):len(s)] = a` dan -100 di prompt; loss hanya pada token jawaban + token im_end; asersi `a[-1] == IM_END` lulus |')
w('| Format target | jawaban polos + token im_end; prompt `build_messages(x, ())` (tanpa few-shot) sama saat latih dan saat inferensi |')
w('| Parsing keluaran (`to_context_span`) | kosong hanya bila keluaran = "TIDAK ADA" atau tak terpetakan (\'dibuang\'); validation: 0 keluaran persis "TIDAK ADA", 0 jawaban kosong dari 440; test 996: 0 keluaran "TIDAK ADA", 13 jawaban kosong, semuanya \'dibuang\' (keluaran tidak dapat dipetakan ke context) |')
w('| Pembanding pada 176 soal tak terjawab (validation) | Qwen3-8B tanpa latih kosong benar 109 (61,9%); Qwen3-14B 121 (68,8%); **QLoRA 0 (0,0%)** |')
w('| Loss latih | 0,572 -> 0,229 dalam 150 langkah (1 epoch, lr 2e-4); tidak ada tanda gagal latih; span soal berjawaban membaik (Score 73,9 pada 264 soal berjawaban, tertinggi di antara semua LLM) |\n')
w('**Kesimpulan:** perilaku "selalu menjawab" adalah akibat langsung dari data latih yang hanya berisi soal berjawaban (prompt-nya sama dengan model lain, termasuk instruksi "tulis persis TIDAK ADA", tetapi selama pelatihan model tidak pernah melihat satu pun contoh dengan jawaban itu). Tidak ada bug pada masking, format, atau parsing; yang ada adalah **ketidakseimbangan data latih yang disengaja** (HIPOTESIS bahwa menambah soal kosong akan memulihkan keputusan jawab/kosong; tidak diuji).\n')
w('**Keputusan jawab/kosong dari voting + span QLoRA** (kosong bila voting kosong, selain itu span QLoRA) dibanding voting pada soal yang sama:\n')
w(md(d3)); w('')
nc, vv, vd = len(NS['diff']), len(NS['VA']), NS['diff']
w(f"Pada {vv} soal berjawaban yang dijawab voting, span QLoRA berbeda dari voting di {nc} soal; QLoRA lebih baik di {sum(sc(i, NS['ql'][i]) > sc(i, NS['vp'][i]) for i in vd)} soal dan lebih buruk di {sum(sc(i, NS['ql'][i]) < sc(i, NS['vp'][i]) for i in vd)} soal. EM sama persis di keempat himpunan, F1 sedikit lebih rendah, dan selisih Score tidak terbukti (interval melewati 0). "
  f"Keputusan Qwen3-14B + span QLoRA = 70,09 (sama dengan catatan Fase 17). Panjang span (kata, rata-rata): gold 4,24, voting 4,46, QLoRA 4,04, jadi QLoRA tidak lebih pendek secara berarti dari voting.\n")
# ---------------- 4
w('## 4. Batas atas (oracle), validation 440 baris\n')
w(md(d4)); w('')
o4, o5, o6 = NS['o4'], NS['o5'], NS['o6']; ids_s = np.array([nwv(i) < 9 for i in IDS440]); b = NS['base']; pdc = NS['perfect_dec']; psp = NS['perfect_span']
g = pd.DataFrame([{'kelompok': nm, 'n': int(m.sum()), 'voting': b['Voting 4 LLM (aktual)'][m].mean(), 'M2': b['M2 3 model (aktual)'][m].mean(), 'oracle 4 LLM': o4[m].mean(), 'oracle 4 LLM + M2': o5[m].mean(), 'oracle + QLoRA': o6[m].mean(), 'keputusan sempurna': pdc[m].mean(), 'span sempurna': psp[m].mean()} for nm, m in (('< 9 kata', ids_s), ('>= 9 kata', ~ids_s))])
w(md(g)); w('')
w('Definisi: *oracle* = per soal Score tertinggi di antara kandidat. *Keputusan kosong sempurna, span dari voting*: soal tak terjawab selalu kosong (100); soal berjawaban memakai span voting, dan bila voting kosong dipakai kandidat LLM non-kosong pertama menurut prioritas 14B, 8B, "tipe", Q25 (0 bila semuanya kosong). *Span sempurna, keputusan kosong dari voting*: bila voting menjawab dan gold berjawaban = 100; voting menjawab dan gold kosong = 0; voting kosong dan gold kosong = 100; voting kosong dan gold berjawaban = 0. '
  'Pembacaan: **oracle terbaik dari empat LLM (80,29) masih di bawah M2 aktual (80,88)**; memperbaiki keputusan kosong menaikkan voting +12,45 dan memperbaiki span menaikkan +14,04, jadi kedua jenis kesalahan sebanding. Oracle bukan skor yang dapat dicapai (memilih dengan melihat gold).\n')
# ---------------- 5
w('## 5. Beda validation dan test\n')
w('**Statistik teks (tanpa label test):**\n')
t5 = t5a.copy(); t5.columns = ['train', 'validation', 'test']
t5 = t5.iloc[2:].astype(float).reset_index().rename(columns={'index': 'ciri'}); w(md(t5)); w('')
w('**Kata tanya (% soal):**\n'); tw = t5w.reset_index().rename(columns={'index': 'kata tanya'}); w(md(tw, 1)); w('')
w('**Klasifier TF-IDF validation vs test** (regresi logistik, 5-fold CV, tanpa label jawaban; AUC 0,5 = tak dapat dibedakan):\n')
w(md(t5b, 3)); w('')
w('Test dapat dibedakan dari validation hampir sempurna (AUC 0,957), bahkan hanya dari teks context (0,958) atau soal (0,859); panjang soal dan context saja sudah memberi 0,738. Perbedaan utama: soal test jauh lebih panjang (rata-rata 9,7 vs 5,9 kata; 51,5% soal >= 9 kata vs 8,6%), context lebih panjang (median 104 vs 68 kata), kata tanya "apa" dan "mana" lebih sering di test, "kapan" dan "apakah" lebih jarang. '
  'Sisa markup wiki: rujukan `[1]` ada di 36,7% context validation tetapi 18,0% test; entitas `&..;` ada di 10,3% context test dan 0% di train/validation; `\'\'`, `[[`, `{{` lebih jarang di test. Jadi test bukan sampel acak dari distribusi yang sama dengan train/validation (**distribusi berbeda, terukur**; kaitannya dengan urutan model adalah HIPOTESIS).\n')
w('**Skor pada 25% baris validation (dari 440) yang paling mirip test** (110 baris, ditentukan oleh probabilitas "test" dari klasifier; 44 di antaranya soal >= 9 kata, dibanding 173 dari 440 secara keseluruhan):\n')
w(md(t5c)); w('')
w('Ketahanan terhadap definisi kemiripan (Score 25% teratas, n = 110):\n'); w(md(t5d)); w('')
w('**Apakah urutannya jadi LLM > M2? Tidak.** M2 tetap lebih tinggi dari semua LLM pada 25% baris paling mirip test, dengan ketiga definisi kemiripan. Selisihnya mengecil (voting - M2 = -6,00 [-15,32; +2,92] pada 25% teratas vs -9,46 [-13,29; -5,83] pada seluruh 440) dan interval untuk 14B, "tipe", 32B, dan voting melewati 0 (tidak terbukti berbeda), tetapi nilai titiknya tidak pernah berbalik. Subset 110 baris kecil dan kemiripan lewat teks hanya mewakili sebagian pergeseran; urutan yang berbalik di test (14B 78,49 > M2 68,03) **tidak dapat direproduksi di validation lewat pemilihan baris**.\n')
# ---------------- 6
w('## 6. Rincian Score voting dan M2 (440 baris)\n')
w('n < 20 ditandai di nama kelompok. "kosong %" = persen jawaban kosong model. Kata tanya dari teks soal; negasi = soal memuat tidak, bukan, belum, tanpa, tak, jangan, nggak, tiada, kecuali.\n')
w(md(d6, 1)); w('')
# ---------------- 7
w('## 7. Voting: metrik pemilih dan kesepakatan\n')
w('**Metrik kemiripan antar-kandidat:** F1 token (dipakai V) vs 0,5 EM + 0,5 F1. Validation 440: 71,42 vs 71,45 (+0,03 [+0,00; +0,10], 1 jawaban berbeda). Pada soal test (voting dihitung pada kandidat yang tersedia), jumlah jawaban yang berubah bila memakai 0,5 EM + 0,5 F1: >= 9 kata 5 dari 996, 7-8 kata 3 dari 257, 5-6 kata 0 dari 430, jadi **pilihan metrik hampir tidak berpengaruh**.\n')
w('**Kesepakatan empat LLM di test** (jawaban sama setelah `normalize()`; 1-4 kata tidak punya prediksi LLM, jadi "tidak ada"):\n'); w(md(t7a, 1)); w('')
w('**Jumlah LLM yang kosong per soal test:**\n'); w(md(t7b)); w('')
w('**Kesepakatan vs akurasi di validation (440):**\n'); w(md(t7c, 1)); w('')
w('Bahkan saat keempat LLM sepakat (4/4) voting (84,6) masih di bawah M2 (87,6) di validation; pada 3/4 dan 2/4 selisihnya jauh lebih besar. Kesepakatan 4/4 terjadi pada 58,3% soal test >= 9 kata dan 52,9% soal 7-8 kata.\n')
# ---------------- 8
w('## 8. Pasca-proses: "mirip", "beda_huruf", "dibuang"\n')
w('Aturan `to_context_span`: persis -> dipakai; beda huruf besar/kecil -> potongan asli; selain itu jendela kata dengan F1 tertinggi (>= 0,5) = "mirip", kalau tidak "dibuang" (jawaban kosong). Poin = selisih Score antara jawaban pasca-proses dan keluaran mentah bila dipakai apa adanya, dibagi 440 (positif = diselamatkan).\n')
w(md(t8)); w('')
tot = t8.groupby('model')['poin Score 440: diselamatkan(+)/hilang(-)'].sum()
w('Total per model (poin Score 440): ' + '; '.join(f'{k} {fm(v)}' for k, v in tot.items()) + '. **Pasca-proses tidak merugikan secara berarti; ia menyelamatkan terutama kasus "dibuang"** (keluaran berupa kalimat penjelasan pada soal tak terjawab menjadi kosong yang benar).\n')
w('**Contoh keluaran mentah:**\n'); w(md(t8e, 1)); w('')
w('**Format keluaran (dugaan bug):**\n'); w(md(t9, 1)); w('')
w('Sailor2-8B tidak mengikuti format (84,1% keluaran bukan potongan persis, 115 dari 440 keluaran > 15 kata, Score 42,26): ini masalah model, bukan kode (kode dan prompt sama dengan model lain yang 2,7-4,5%). Qwen2.5-14B kadang mengeluarkan huruf CJK (3 dari 996 di test); pemetaan "mirip" menangkapnya tetapi kadang menghasilkan serpihan (contoh "% minyak asiri dan").\n')
# ---------------- Ringkasan
S = []
s = S.append
s('## Ringkasan (maksimal 60 baris)\n')
s('**Tabel 1/3/4 (440 baris validation; poin = poin Score hilang):**\n')
rr = d1[d1.model.isin(['M2 3 model', 'Qwen3-14B fs2', 'Voting 4 LLM', 'QLoRA Qwen3-8B', 'Self-training (fold 0)'])]
s('| Model | Score | a kosongkan | b dijawab | c batas | d salah |\n|---|---|---|---|---|---|')
for _, r in rr.iterrows(): s(f"| {r['model']} | {fm(r['Score'])} | {int(r['a n'])} ({fm(r['a poin'])}) | {int(r['b n'])} ({fm(r['b poin'])}) | {int(r['c n'])} ({fm(r['c poin'])}) | {int(r['d n'])} ({fm(r['d poin'])}) |")
s('')
s('| QLoRA (Bagian 3) | EM | F1 | Score |\n|---|---|---|---|')
r0 = d3.iloc[0]; s(f"| voting (440) | {fm(r0['voting EM'])} | {fm(r0['voting F1'])} | {fm(r0['voting Score'])} |"); s(f"| keputusan voting + span QLoRA | {fm(r0['voting-keputusan + span QLoRA EM'])} | {fm(r0['F1'])} | {fm(r0['Score'])} ({r0['selisih Score [CI95]']}) |"); s('')
s('| Oracle (Bagian 4) | Score |\n|---|---|')
for _, r in d4.iloc[[0, 1, 2, 3, 4, 5, 6]].iterrows(): s(f"| {r['skenario']} | {fm(r['Score'])} |")
s('')
s('| Validation vs test (Bagian 5) | hasil |\n|---|---|')
s(f"| AUC TF-IDF (soal+context / soal / context) | {fm(t5b.iloc[0,1],3)} / {fm(t5b.iloc[1,1],3)} / {fm(t5b.iloc[2,1],3)} |")
s(f"| Score 25% paling mirip test (n=110) | M2 {fm(t5c.iloc[0,1])}, 14B {fm(float(t5c[t5c.model=='Qwen3-14B fs2'].iloc[0,1]))}, voting {fm(float(t5c[t5c.model=='Voting 4 LLM'].iloc[0,1]))}: M2 tetap tertinggi, urutan tidak berbalik |")
s('')
s('**15 contoh batas salah voting (soal / gold / prediksi):**\n')
for _, r in EX15.iterrows(): s(f"- {r['arah']}: {r['soal'][:48]} / \"{r['gold'][:36]}\" / \"{r['prediksi voting'][:40]}\"")
s('')
s('**Tiga sumber kehilangan poin terbesar (voting, validation):** (1) **b** dijawab padahal kosong: 49 soal, 11,14 poin; (2) **c** batas salah: 63 soal, 9,94 poin (39 terlalu panjang, 18 terlalu pendek); (3) **d** salah bagian: 18 soal, 4,09 poin ((a) dikosongkan 3,41 poin). Untuk M2 urutannya c 7,53, a 6,14, d 4,09 (b 1,36).')
s('**Dugaan bug (ada bukti, dipisah dari hipotesis):** tidak ditemukan bug kode yang menjelaskan selisih validation-test. QLoRA tak pernah kosong **bukan bug** (data latih tanpa soal kosong, 0 dari 4.491 target "TIDAK ADA"). Sailor2 84% keluaran bukan potongan persis (model tidak patuh format). Qwen2.5 kadang CJK (3/996 test). Pemetaan "mirip" kadang menghasilkan serpihan; efek jenis "mirip" -0,03 sampai +0,27 poin, total pasca-proses +0,20 sampai +0,69 poin per model (positif).')
s('**HIPOTESIS (tidak diuji):** LLM terlalu panjang karena menyertakan kata jenis (Presiden, Partai, Kabupaten, bulan); pergeseran distribusi test (soal/context lebih panjang, markup lebih sedikit) mengubah urutan model; menambah soal kosong pada data latih QLoRA memulihkan keputusan kosong.')
s('**Selisih antar-model (Score 440, bootstrap 1000x, CI95):**')
for a, b_ in (('Voting 4 LLM', 'Qwen3-14B fs2'), ('Voting 4 LLM', 'M2 3 model'), ('Qwen3-14B fs2', 'Qwen3-8B fs2')): s(f"- {a} - {b_}: {pair(a, b_)}")
s(f"- QLoRA - Qwen3-14B (264 soal berjawaban): {pair('QLoRA Qwen3-8B', 'Qwen3-14B fs2', A_idx)}; Self-training fold 0 - M2: {pair('Self-training (fold 0)', 'M2 3 model')}")
w('\n'.join(S))
import re as _re
comma = lambda t: _re.sub(r'([+-]\d+)\.(\d+)', r'\1,\2', t)
open('/Users/brenda/Downloads/Proyek-Akhir-NLP/reports/diagnosis_error.md', 'w', encoding='utf-8').write(comma('\n'.join(L_)) + '\n')
print('baris ringkasan:', len('\n'.join(S).splitlines()), '| total baris md:', len('\n'.join(L_).splitlines()))
open('summary_only.md', 'w').write(comma('\n'.join(S)))

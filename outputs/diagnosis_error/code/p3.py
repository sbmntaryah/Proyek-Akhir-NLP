import sys; sys.path.insert(0, "/private/tmp/claude-501/s/736212730394/scratchpad/diag")
from common import *
import random
# --- data latih
ti = collections.Counter((x['is_impossible'], bool(x['answers'])) for x in train)
print('train', len(train), '| (is_impossible, punya answers):', dict(ti))
pool = [x for x in train if not x['is_impossible']]
print('pool QLoRA = soal berjawaban: %d (%.1f%% train); soal kosong: %d (%.1f%%)' % (len(pool), 100 * len(pool) / len(train), len(train) - len(pool), 100 * (len(train) - len(pool)) / len(train)))
random.Random(0).shuffle(pool)
print('contoh dengan target "%s" di pool: %d' % (L.NO_ANSWER, sum(L.target_text(x) == L.NO_ANSWER for x in pool)))
print('semua train: target "%s": %d (%.1f%%)' % (L.NO_ANSWER, sum(L.target_text(x) == L.NO_ANSWER for x in train), 100 * np.mean([L.target_text(x) == L.NO_ANSWER for x in train])))
# --- output QLoRA
for name, p in (('validation 440', O + 'm3_qwen3_8b_lora/qwen3_8b_lora_validation_set_rows.csv'), ('test 996', O + 'm3_qwen3_8b_lora/qwen3_8b_lora_test_long_rows.csv')):
    d = rdrows(p)
    out = d['output'].astype(str)
    print(name, 'n=%d | answer kosong: %d | output memuat "tidak ada" (huruf kecil): %d | output persis NO_ANSWER: %d | jenis: %s' % (len(d), (d['answer'] == '').sum(), out.str.lower().str.contains('tidak ada').sum(), (out.str.strip() == L.NO_ANSWER).sum(), d['jenis'].value_counts().to_dict()))
# bandingkan: 8B asli (fs2) dan 14B pada soal kosong
for k in ('Qwen3-8B fs2', 'Qwen3-14B fs2', 'QLoRA Qwen3-8B'):
    p = PRED[k]; U = [i for i in IDS440 if QV[i]['is_impossible']]
    print(f'{k}: kosong pada soal tak berjawaban: {sum(not normalize(p[i]) for i in U)}/{len(U)} | kosong pada seluruh 440: {sum(not normalize(p[i]) for i in IDS440)}')
# --- keputusan voting + span QLoRA
vp, ql, p14 = PRED['Voting 4 LLM'], PRED['QLoRA Qwen3-8B'], PRED['Qwen3-14B fs2']
comb = {i: ('' if not normalize(vp[i]) else (ql[i] if normalize(ql[i]) else vp[i])) for i in IDS440}
comb14 = {i: ('' if not normalize(p14[i]) else (ql[i] if normalize(ql[i]) else p14[i])) for i in IDS440}
def summ(p, ids): return (100 * np.mean([em(i, p[i]) for i in ids]), 100 * np.mean([f1s(i, p[i]) for i in ids]), np.mean([sc(i, p[i]) for i in ids]))
A = [i for i in IDS440 if not QV[i]['is_impossible']]; Vans = [i for i in IDS440 if normalize(vp[i])]; VA = [i for i in Vans if not QV[i]['is_impossible']]
rows = []
for name, ids in (('seluruh 440', IDS440), ('soal berjawaban (264)', A), ('soal yang voting jawab (n=%d)' % len(Vans), Vans), ('berjawaban dan voting jawab (n=%d)' % len(VA), VA)):
    e1, f_1, s1 = summ(vp, ids); e2, f2, s2 = summ(comb, ids)
    sv = np.array([sc(i, vp[i]) for i in ids]); sc_ = np.array([sc(i, comb[i]) for i in ids])
    rows.append({'himpunan': name, 'n': len(ids), 'voting EM': e1, 'voting F1': f_1, 'voting Score': s1, 'voting-keputusan + span QLoRA EM': e2, 'F1': f2, 'Score': s2, 'selisih Score [CI95]': ci(sc_, sv)})
d3 = pd.DataFrame(rows); print(d3.round(2).to_string(index=False)); d3.to_csv('parts/t3_combo.csv', index=False)
e, f_, s = summ(comb14, IDS440); print('keputusan 14B + span QLoRA (440): EM %.2f F1 %.2f Score %.2f (catatan Fase 17: 70,09)' % (e, f_, s))
# berapa span berbeda
diff = [i for i in VA if normalize(ql[i]) != normalize(vp[i])]
print('pada soal berjawaban yang voting jawab: span QLoRA berbeda dari voting di %d dari %d; QLoRA lebih baik %d, lebih buruk %d' % (len(diff), len(VA), sum(sc(i, ql[i]) > sc(i, vp[i]) for i in diff), sum(sc(i, ql[i]) < sc(i, vp[i]) for i in diff)))
# panjang span QLoRA vs voting vs gold (soal berjawaban yang dijawab voting)
tk = lambda s: len(normalize(s).split())
print('panjang kata (rata2): gold %.2f | voting %.2f | QLoRA %.2f' % (np.mean([tk(golds[i][0]) for i in VA]), np.mean([tk(vp[i]) for i in VA]), np.mean([tk(ql[i]) for i in VA])))
# soal berjawaban: QLoRA terhadap 14B span
print('QLoRA vs 14B pada soal berjawaban: Score %.2f vs %.2f (CI %s)' % (np.mean([sc(i, ql[i]) for i in A]), np.mean([sc(i, p14[i]) for i in A]), ci([sc(i, ql[i]) for i in A], [sc(i, p14[i]) for i in A])))

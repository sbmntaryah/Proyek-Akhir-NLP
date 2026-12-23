import sys; sys.path.insert(0, "/private/tmp/claude-501/s/736212730394/scratchpad/diag")
from common import *
vp = PRED['Voting 4 LLM']; m2 = PRED['M2 3 model']; ql = PRED['QLoRA Qwen3-8B']
llm = {k: PRED[v] for k, v in LLM4.items()}
S = lambda p: np.array([sc(i, p[i]) for i in IDS440])
base = {'Voting 4 LLM (aktual)': S(vp), 'M2 3 model (aktual)': S(m2), 'Qwen3-14B fs2 (aktual)': S(llm['14B'])}
def oracle(cands): return np.max(np.stack([S(c) for c in cands]), axis=0)
o4 = oracle(list(llm.values())); o5 = oracle(list(llm.values()) + [m2]); o6 = oracle(list(llm.values()) + [m2, ql])
# keputusan kosong sempurna, span dari voting (fallback: kandidat LLM non-kosong pertama menurut prioritas)
def span_vote(i):
    if normalize(vp[i]): return vp[i]
    for k in PRIORITY:
        if normalize(llm[k][i]): return llm[k][i]
    return ''
perfect_dec = np.array([100.0 if QV[i]['is_impossible'] else sc(i, span_vote(i)) for i in IDS440])
# span sempurna, keputusan kosong dari voting
perfect_span = np.array([(100.0 if QV[i]['is_impossible'] else 0.0) if not normalize(vp[i]) else (0.0 if QV[i]['is_impossible'] else 100.0) for i in IDS440])
# keduanya sempurna (referensi) = 100
rows = [{'skenario': 'Voting 4 LLM (aktual)', 'Score': base['Voting 4 LLM (aktual)'].mean(), 'selisih dari voting [CI95]': '-'},
        {'skenario': 'M2 3 model (aktual)', 'Score': base['M2 3 model (aktual)'].mean(), 'selisih dari voting [CI95]': ci(base['M2 3 model (aktual)'], base['Voting 4 LLM (aktual)'])},
        {'skenario': 'Oracle: kandidat terbaik dari 4 LLM', 'Score': o4.mean(), 'selisih dari voting [CI95]': ci(o4, base['Voting 4 LLM (aktual)'])},
        {'skenario': 'Oracle: 4 LLM + M2', 'Score': o5.mean(), 'selisih dari voting [CI95]': ci(o5, base['Voting 4 LLM (aktual)'])},
        {'skenario': 'Oracle: 4 LLM + M2 + QLoRA', 'Score': o6.mean(), 'selisih dari voting [CI95]': ci(o6, base['Voting 4 LLM (aktual)'])},
        {'skenario': 'Keputusan kosong sempurna, span dari voting', 'Score': perfect_dec.mean(), 'selisih dari voting [CI95]': ci(perfect_dec, base['Voting 4 LLM (aktual)'])},
        {'skenario': 'Span sempurna, keputusan kosong dari voting', 'Score': perfect_span.mean(), 'selisih dari voting [CI95]': ci(perfect_span, base['Voting 4 LLM (aktual)'])}]
d4 = pd.DataFrame(rows); print(d4.round(2).to_string(index=False)); d4.to_csv('parts/t4_oracle.csv', index=False)
# pecahan menurut kelompok panjang soal (440)
ids_s = np.array([nwv(i) < 9 for i in IDS440])
for name, m in (('< 9 kata (267)', ids_s), ('>= 9 kata (173)', ~ids_s)):
    print(name, 'voting %.2f | M2 %.2f | oracle4 %.2f | oracle5 %.2f | oracle6 %.2f | dec-sempurna %.2f | span-sempurna %.2f' % (base['Voting 4 LLM (aktual)'][m].mean(), base['M2 3 model (aktual)'][m].mean(), o4[m].mean(), o5[m].mean(), o6[m].mean(), perfect_dec[m].mean(), perfect_span[m].mean()))
# berapa soal tak ada satu pun kandidat benar (oracle < 100) di soal berjawaban
A = np.array([not QV[i]['is_impossible'] for i in IDS440])
print('oracle 4 LLM: soal berjawaban tanpa kandidat EM penuh: %d dari %d; kosong gold dengan satu kandidat kosong: %d dari %d' % ((o4[A] < 100).sum(), A.sum(), (o4[~A] == 100).sum(), (~A).sum()))

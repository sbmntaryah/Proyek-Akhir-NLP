import sys; sys.path.insert(0, "/private/tmp/claude-501/s/736212730394/scratchpad/diag")
from common import *
# --- validation: dua metrik pemilih
vf = {i: vote({k: PRED[LLM4[k]][i] for k in PRIORITY}, 'f1') for i in IDS440}
vc = {i: vote({k: PRED[LLM4[k]][i] for k in PRIORITY}, 'combo') for i in IDS440}
sf = np.array([sc(i, vf[i][0]) for i in IDS440]); scb = np.array([sc(i, vc[i][0]) for i in IDS440])
chg_val = sum(normalize(vf[i][0]) != normalize(vc[i][0]) for i in IDS440)
print('validation 440: Score voting (F1 saja) %.2f | (0,5 EM + 0,5 F1) %.2f | selisih %s | jawaban berbeda %d' % (sf.mean(), scb.mean(), ci(scb, sf), chg_val))
# --- test: kandidat
TP = {'14B': 'm3_qwen14b/qwen3_14b_test_long_rows.csv', '8B': 'm3_qwen8b/qwen3_8b_test_long_rows.csv', 'tipe': 'm3_prompts/qwen3_14b_tipe_test_long_rows.csv', 'Q25': 'm3_qwen25_14b/qwen25_14b_fs2_test_long_rows.csv'}
T = {k: rdans(O + p) for k, p in TP.items()}
SH = {k: {**rdans(O + f'm3_vote_short/{k}_b1_78_rows.csv'), **rdans(O + f'm3_vote_short/{k}_b2_56_rows.csv')} for k in PRIORITY}
ids_long = [x['id'] for x in test if nwt(x['id']) >= 9] if False else [x['id'] for x in test if len(x['question'].split()) >= 9]
G = {'>= 9 kata (996)': ([i for i in ids_long], T), '7-8 kata (257)': ([x['id'] for x in test if len(x['question'].split()) in (7, 8)], SH), '5-6 kata (430)': ([x['id'] for x in test if len(x['question'].split()) in (5, 6)], SH)}
rows, rows_e, chg = [], [], {}
for name, (ids, C) in G.items():
    cl = collections.Counter(); e = collections.Counter(); c22 = 0; ch = 0
    for i in ids:
        c = {k: C[k][i] for k in PRIORITY}
        cnt = collections.Counter(normalize(a) for a in c.values()); m = max(cnt.values()); cl[m] += 1
        if m == 2 and sorted(cnt.values()) == [2, 2]: c22 += 1
        e[sum(not normalize(a) for a in c.values())] += 1
        if normalize(vote(c, 'f1')[0]) != normalize(vote(c, 'combo')[0]): ch += 1
    n = len(ids); chg[name] = ch
    rows.append({'kelompok': name, 'n': n, '4/4 sepakat': cl[4], '3/4': cl[3], '2/4 (2+1+1)': cl[2] - c22, '2/4 (2+2)': c22, 'beda semua': cl[1], '% 4/4': 100 * cl[4] / n, 'jawaban berubah bila pemilih 0,5EM+0,5F1': ch})
    rows_e.append({'kelompok': name, **{f'{k} LLM kosong': e[k] for k in range(5)}})
rows.append({'kelompok': '1-4 kata (252)', 'n': 252, '4/4 sepakat': 'tidak ada', '3/4': 'tidak ada', '2/4 (2+1+1)': 'tidak ada', '2/4 (2+2)': 'tidak ada', 'beda semua': 'tidak ada', '% 4/4': np.nan, 'jawaban berubah bila pemilih 0,5EM+0,5F1': 'tidak ada'})
d7a = pd.DataFrame(rows); d7b = pd.DataFrame(rows_e); print(d7a.round(1).to_string(index=False)); print(d7b.to_string(index=False))
# --- validation: kelas kesepakatan vs skor voting
rows = []
for cls in (4, 3, 2, 1):
    ids = []
    for i in IDS440:
        cnt = collections.Counter(normalize(PRED[LLM4[k]][i]) for k in PRIORITY)
        if max(cnt.values()) == cls: ids.append(i)
    if not ids: continue
    rows.append({'kesepakatan': {4: '4/4', 3: '3/4', 2: '2/4', 1: 'beda semua'}[cls], 'n (validation 440)': len(ids), '% gold tak terjawab': 100 * np.mean([QV[i]['is_impossible'] for i in ids]), 'Score voting': np.mean([sc(i, vote({k: PRED[LLM4[k]][i] for k in PRIORITY})[0]) for i in ids]), 'Score M2': np.mean([sc(i, PRED['M2 3 model'][i]) for i in ids]), 'EM voting %': 100 * np.mean([em(i, vote({k: PRED[LLM4[k]][i] for k in PRIORITY})[0]) for i in ids])})
d7c = pd.DataFrame(rows); print(d7c.round(1).to_string(index=False))
d7a.to_csv('parts/t7a.csv', index=False); d7b.to_csv('parts/t7b.csv', index=False); d7c.to_csv('parts/t7c.csv', index=False)
print('val berbeda %d; skor f1 %.2f combo %.2f diff %s' % (chg_val, sf.mean(), scb.mean(), ci(scb, sf)))

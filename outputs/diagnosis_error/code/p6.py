import sys; sys.path.insert(0, "/private/tmp/claude-501/s/736212730394/scratchpad/diag")
from common import *
exec(open('p5.py').read().split('def stats')[0].split("from scipy.sparse")[1].split('\n',1)[1])   # wc, QW, qword
vp, m2, p14 = PRED['Voting 4 LLM'], PRED['M2 3 model'], PRED['Qwen3-14B fs2']
NEG = re.compile(r'\b(tidak|bukan|belum|tanpa|tak|jangan|nggak|enggak|tiada|kecuali)\b', re.I)
def grp_q(i): return qword(QV[i]['question'])
def grp_len(i):
    n = nwv(i); return '1-4 kata' if n <= 4 else '5-6 kata' if n <= 6 else '7-8 kata' if n <= 8 else '9-12 kata' if n <= 12 else '13+ kata'
def grp_ctx(i):
    n = len(QV[i]['context'].split()); return '<= 50 kata' if n <= 50 else '51-80 kata' if n <= 80 else '81-120 kata' if n <= 120 else '> 120 kata'
def grp_neg(i): return 'soal bernegasi' if NEG.search(QV[i]['question']) else 'tanpa negasi'
tabs = []
for gname, fn in (('kata tanya', grp_q), ('panjang soal', grp_len), ('panjang context', grp_ctx), ('negasi', grp_neg)):
    g = collections.defaultdict(list)
    for i in IDS440: g[fn(i)].append(i)
    for k, ids in sorted(g.items(), key=lambda kv: -len(kv[1])):
        sv = np.array([sc(i, vp[i]) for i in ids]); sm = np.array([sc(i, m2[i]) for i in ids]); s14 = np.array([sc(i, p14[i]) for i in ids])
        U = np.mean([QV[i]['is_impossible'] for i in ids])
        tabs.append({'dimensi': gname, 'kelompok': k + (' (n<20)' if len(ids) < 20 else ''), 'n': len(ids), '% tak terjawab (gold)': 100 * U, 'Score M2': sm.mean(), 'Score voting': sv.mean(), 'Score 14B': s14.mean(),
                     'voting - M2': sv.mean() - sm.mean(), 'kosong M2 %': 100 * np.mean([not normalize(m2[i]) for i in ids]), 'kosong voting %': 100 * np.mean([not normalize(vp[i]) for i in ids])})
d6 = pd.DataFrame(tabs); d6.to_csv('parts/t6.csv', index=False); print(d6.round(1).to_string(index=False))

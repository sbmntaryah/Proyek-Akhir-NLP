import sys; sys.path.insert(0, "/private/tmp/claude-501/s/736212730394/scratchpad/diag")
from common import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from scipy.sparse import hstack, csr_matrix
wc = lambda s: len(s.split())
QW = ['apa', 'siapa', 'kapan', 'dimana', 'di mana', 'berapa', 'bagaimana', 'mengapa', 'kenapa', 'mana', 'apakah', 'dari mana']
def qword(q):
    ql = q.lower().strip()
    if re.search(r'\bdi ?mana\b|\bdimana\b|\bke ?mana\b|\bdari ?mana\b', ql): return 'dimana/kemana/darimana'
    for w in ('siapa', 'kapan', 'berapa', 'bagaimana', 'mengapa', 'kenapa', 'apakah', 'apa', 'mana', 'bilamana'):
        if re.search(r'\b' + w + r'(kah)?\b', ql): return {'kenapa': 'mengapa/kenapa', 'mengapa': 'mengapa/kenapa'}.get(w, w)
    return 'lainnya'
MARK = {'==': r'==', '[[ / {{': r'\[\[|\{\{', 'tag <...>': r'<[a-zA-Z/][^>]*>', 'entitas &..;': r'&[a-z]+;', "'' (kursif/tebal)": r"''", 'tabel |': r'\s\|\s|\|\|', '() kosong': r'\(\s*\)', 'rujukan [1]': r'\[\d+\]', 'baris baru': r'\n', 'spasi ganda': r'  '}
def stats(data):
    cl = np.array([wc(x['context']) for x in data]); ql = np.array([wc(x['question']) for x in data])
    r = {'n': len(data), 'context kata rata-rata': cl.mean(), 'context median': np.median(cl), 'soal kata rata-rata': ql.mean(), 'soal median': np.median(ql), '% soal >= 9 kata': 100 * (ql >= 9).mean(), '% soal tak terjawab': 100 * np.mean([x['is_impossible'] for x in data]) if 'is_impossible' in data[0] else np.nan}
    for k, pat in MARK.items(): r['% context ' + k] = 100 * np.mean([bool(re.search(pat, x['context'])) for x in data])
    return r, collections.Counter(qword(x['question']) for x in data)
sv, qv = stats(val); st, qt = stats(test); sr, qr = stats(train)
t5a = pd.DataFrame([dict(kelompok='train', **sr), dict(kelompok='validation', **sv), dict(kelompok='test', **st)]).drop(columns=['% soal tak terjawab']).T
print(t5a.to_string())
tw = pd.DataFrame({'validation %': {k: 100 * qv[k] / len(val) for k in set(qv) | set(qt)}, 'test %': {k: 100 * qt[k] / len(test) for k in set(qv) | set(qt)}}).sort_values('test %', ascending=False)
print(tw.round(1).to_string())
# --- klasifier TF-IDF validation vs test
docs_v = [x['question'] + ' [SEP] ' + x['context'] for x in val]; docs_t = [x['question'] + ' [SEP] ' + x['context'] for x in test]
y = np.array([0] * len(val) + [1] * len(test))
def auc_for(texts_v, texts_t, **kw):
    vec = TfidfVectorizer(sublinear_tf=True, min_df=2, **kw)
    X = vec.fit_transform(texts_v + texts_t)  # transduktif tanpa label; label domain hanya di classifier
    p = cross_val_predict(LogisticRegression(max_iter=2000, C=1.0), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method='predict_proba')[:, 1]
    return roc_auc_score(y, p), p
res = {}
res['soal + context (kata 1-2)'], p_both = auc_for(docs_v, docs_t, ngram_range=(1, 2), max_features=100000)
res['soal saja'], _ = auc_for([x['question'] for x in val], [x['question'] for x in test], ngram_range=(1, 2))
res['context saja'], _ = auc_for([x['context'] for x in val], [x['context'] for x in test], ngram_range=(1, 2), max_features=100000)
# fitur panjang saja
def numf(data): return np.array([[wc(x['question']), wc(x['context']), len(x['context'])] for x in data], dtype=float)
Xn = np.vstack([numf(val), numf(test)]); Xn = (Xn - Xn.mean(0)) / Xn.std(0)
pn = cross_val_predict(LogisticRegression(max_iter=1000), Xn, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method='predict_proba')[:, 1]
res['hanya panjang soal dan context'] = roc_auc_score(y, pn)
t5b = pd.DataFrame([{'fitur': k, 'AUC (5-fold CV)': v} for k, v in res.items()]); print(t5b.round(3).to_string(index=False))
# --- 25% baris validation (440) paling mirip test
pv = dict(zip([x['id'] for x in val], p_both[:len(val)]))
order = sorted(IDS440, key=lambda i: -pv[i]); top = order[:110]; rest = order[110:]
print('25%% paling mirip test: n=%d, soal >= 9 kata %d (seluruh 440: %d), P(test) rata-rata %.3f vs sisanya %.3f' % (len(top), sum(nwv(i) >= 9 for i in top), sum(nwv(i) >= 9 for i in IDS440), np.mean([pv[i] for i in top]), np.mean([pv[i] for i in rest])))
mods = ['M2 3 model', 'Qwen3-8B fs2', 'Qwen3-14B fs2', 'Qwen3-14B "tipe"', 'Qwen2.5-14B fs2', 'Qwen3-32B fs2', 'Voting 4 LLM', 'QLoRA Qwen3-8B', 'Self-training (fold 0)']
rows = []
for k in mods:
    p = PRED[k]; s_top = np.array([sc(i, p[i]) for i in top]); s_m2 = np.array([sc(i, PRED['M2 3 model'][i]) for i in top])
    rows.append({'model': k, 'Score 25% mirip test (n=110)': s_top.mean(), 'Score 75% sisanya (n=330)': np.mean([sc(i, p[i]) for i in rest]), 'Score semua 440': np.mean([sc(i, p[i]) for i in IDS440]), 'selisih vs M2 pada 25% [CI95]': '-' if k == 'M2 3 model' else ci(s_top, s_m2)})
t5c = pd.DataFrame(rows); print(t5c.round(2).to_string(index=False))
ALT = []
# ulang dengan fitur berbeda (hanya context; hanya soal) agar kesimpulan tidak bergantung satu definisi kemiripan
for nm, texts_v, texts_t, kw in (('hanya context', [x['context'] for x in val], [x['context'] for x in test], dict(ngram_range=(1, 2), max_features=100000)), ('hanya soal', [x['question'] for x in val], [x['question'] for x in test], dict(ngram_range=(1, 2)))):
    _, pp = auc_for(texts_v, texts_t, **kw); pvv = dict(zip([x['id'] for x in val], pp[:len(val)])); tp = sorted(IDS440, key=lambda i: -pvv[i])[:110]
    vals = [np.mean([sc(i, PRED[k][i]) for i in tp]) for k in ('M2 3 model', 'Voting 4 LLM', 'Qwen3-14B fs2', 'Qwen3-8B fs2', 'Qwen2.5-14B fs2', 'Qwen3-32B fs2')]
    ALT.append({'kemiripan dihitung dari': nm, 'M2': vals[0], 'voting': vals[1], '14B': vals[2], '8B': vals[3], 'Q25': vals[4], '32B': vals[5], 'soal >= 9 kata di subset': sum(nwv(i) >= 9 for i in tp)})
t5a.to_csv('parts/t5a.csv'); t5b.to_csv('parts/t5b.csv', index=False); t5c.to_csv('parts/t5c.csv', index=False); tw.to_csv('parts/t5w.csv')

ALT.insert(0, {'kemiripan dihitung dari': 'soal + context (utama)', 'M2': t5c.iloc[0,1], 'voting': float(t5c[t5c.model=='Voting 4 LLM'].iloc[0,1]), '14B': float(t5c[t5c.model=='Qwen3-14B fs2'].iloc[0,1]), '8B': float(t5c[t5c.model=='Qwen3-8B fs2'].iloc[0,1]), 'Q25': float(t5c[t5c.model=='Qwen2.5-14B fs2'].iloc[0,1]), '32B': float(t5c[t5c.model=='Qwen3-32B fs2'].iloc[0,1]), 'soal >= 9 kata di subset': sum(nwv(i) >= 9 for i in top)})
alt = pd.DataFrame(ALT); alt.to_csv('parts/t5d.csv', index=False)

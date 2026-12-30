import sys; sys.path.insert(0, "/private/tmp/claude-501/s/736212730394/scratchpad/diag")
from common import *
import pickle
def classify(i, a):
    imp = QV[i]['is_impossible']; pe = not normalize(a)
    if imp: return 'ok' if pe else 'b'
    if pe: return 'a'
    if em(i, a) == 1: return 'ok'
    return 'c' if f1s(i, a) > 0 else 'd'
n = len(IDS440); nans = sum(not QV[i]['is_impossible'] for i in IDS440); nun = n - nans
rows1, rows2 = [], []
SC = {}
for k, p in PRED.items():
    s = np.array([sc(i, p[i]) for i in IDS440]); SC[k] = s
    cl = {i: classify(i, p[i]) for i in IDS440}
    cnt = collections.Counter(cl.values()); lost = collections.defaultdict(float)
    for i in IDS440: lost[cl[i]] += 100 - sc(i, p[i])
    r = {'model': k, 'Score': s.mean(), 'benar penuh': cnt['ok']}
    for c in 'abcd': r[f'{c} n'] = cnt[c]; r[f'{c} poin'] = lost[c] / n
    r['total poin hilang'] = sum(lost[c] for c in 'abcd') / n
    rows1.append(r)
    A = [i for i in IDS440 if not QV[i]['is_impossible']]; U = [i for i in IDS440 if QV[i]['is_impossible']]
    rows2.append({'model': k, 'Score berjawaban': np.mean([sc(i, p[i]) for i in A]), 'EM berjawaban': 100 * np.mean([em(i, p[i]) for i in A]), 'F1 berjawaban': 100 * np.mean([f1s(i, p[i]) for i in A]),
                  'Score kosong': np.mean([sc(i, p[i]) for i in U]), 'EM kosong': 100 * np.mean([em(i, p[i]) for i in U]), 'F1 kosong': 100 * np.mean([f1s(i, p[i]) for i in U])})
d1 = pd.DataFrame(rows1); d2 = pd.DataFrame(rows2)
d1.to_csv('parts/t1_error_types.csv', index=False); d2.to_csv('parts/t1_split.csv', index=False)
pickle.dump({k: v for k, v in SC.items()}, open('parts/scores440.pkl', 'wb'))
print(n, nans, nun)
print(d1.round(2).to_string(index=False))
print(d2.round(1).to_string(index=False))

import sys; sys.path.insert(0, "/private/tmp/claude-501/s/736212730394/scratchpad/diag")
from common import *
files = {'Qwen3-14B fs2': 'm3_qwen14b/qwen3_14b_validation_set_rows.csv', 'Qwen3-8B fs2': 'm3_qwen8b/qwen3_8b_validation_set_rows.csv', 'Qwen3-14B "tipe"': 'm3_prompts/qwen3_14b_tipe_validation_set_rows.csv',
         'Qwen2.5-14B fs2': 'm3_qwen25_14b/qwen25_14b_fs2_validation_set_rows.csv', 'Qwen3-32B fs2': 'm3_qwen32b/qwen3_32b_fs2_validation_set_rows.csv'}
TF = {'Qwen3-14B fs2': 'm3_qwen14b/qwen3_14b_test_long_rows.csv', 'Qwen3-8B fs2': 'm3_qwen8b/qwen3_8b_test_long_rows.csv', 'Qwen3-14B "tipe"': 'm3_prompts/qwen3_14b_tipe_test_long_rows.csv', 'Qwen2.5-14B fs2': 'm3_qwen25_14b/qwen25_14b_fs2_test_long_rows.csv'}
rows, ex = [], []
for name, p in files.items():
    d = rdrows(O + p).loc[IDS440]
    for jn in ('mirip', 'beda_huruf', 'dibuang'):
        sub = d[d.jenis == jn]
        if len(sub) == 0:
            rows.append({'model': name, 'jenis': jn, 'n validation': 0, 'n test (996)': np.nan}); continue
        sm = np.array([sc(i, sub.loc[i, 'answer']) for i in sub.index]); sr = np.array([sc(i, L.clean_output(sub.loc[i, 'output'])) for i in sub.index])
        rows.append({'model': name, 'jenis': jn, 'n validation': len(sub), 'Score hasil pasca-proses': sm.mean(), 'Score bila keluaran mentah dipakai': sr.mean(),
                     'poin Score 440: diselamatkan(+)/hilang(-)': (sm - sr).sum() / len(IDS440), 'benar penuh setelah pasca-proses': int(sum(em(i, sub.loc[i, 'answer']) == 1 for i in sub.index)),
                     'n test (996)': np.nan})
        for i in sub.index[:3 if name != 'Qwen3-14B fs2' else 6]:
            ex.append({'model': name, 'jenis': jn, 'soal': QV[i]['question'][:70], 'gold': golds[i][0][:50], 'keluaran mentah': sub.loc[i, 'output'][:90], 'jawaban pasca-proses': sub.loc[i, 'answer'][:70], 'Score mentah': sc(i, L.clean_output(sub.loc[i, 'output'])), 'Score pasca': sc(i, sub.loc[i, 'answer'])})
    if name in TF:
        td = rdrows(O + TF[name]); vc = td.jenis.value_counts().to_dict()
        for r in rows:
            if r['model'] == name: r['n test (996)'] = vc.get(r['jenis'], 0)
d8 = pd.DataFrame(rows); e8 = pd.DataFrame(ex)
print(d8.round(2).to_string(index=False)); print(e8.to_string(max_colwidth=60))
d8.to_csv('parts/t8.csv', index=False); e8.to_csv('parts/t8_ex.csv', index=False)

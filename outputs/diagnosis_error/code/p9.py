import sys; sys.path.insert(0, "/private/tmp/claude-501/s/736212730394/scratchpad/diag")
from common import *
cjk = re.compile(r'[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]')
fv = {'Qwen3-14B fs2': 'm3_qwen14b/qwen3_14b_validation_set_rows.csv', 'Qwen3-8B fs2': 'm3_qwen8b/qwen3_8b_validation_set_rows.csv', 'Qwen3-14B "tipe"': 'm3_prompts/qwen3_14b_tipe_validation_set_rows.csv', 'Qwen2.5-14B fs2': 'm3_qwen25_14b/qwen25_14b_fs2_validation_set_rows.csv', 'Qwen3-32B fs2': 'm3_qwen32b/qwen3_32b_fs2_validation_set_rows.csv', 'Sailor2-8B fs2': 'm3_sailor2_8b/sailor2_8b_fs2_validation_set_rows.csv', 'QLoRA Qwen3-8B': 'm3_qwen3_8b_lora/qwen3_8b_lora_validation_set_rows.csv'}
ft = {'Qwen3-14B fs2': 'm3_qwen14b/qwen3_14b_test_long_rows.csv', 'Qwen3-8B fs2': 'm3_qwen8b/qwen3_8b_test_long_rows.csv', 'Qwen3-14B "tipe"': 'm3_prompts/qwen3_14b_tipe_test_long_rows.csv', 'Qwen2.5-14B fs2': 'm3_qwen25_14b/qwen25_14b_fs2_test_long_rows.csv', 'Sailor2-8B fs2': 'm3_sailor2_8b/sailor2_8b_fs2_test_long_rows.csv', 'QLoRA Qwen3-8B': 'm3_qwen3_8b_lora/qwen3_8b_lora_test_long_rows.csv'}
rows = []
for k, p in fv.items():
    d = rdrows(O + p).loc[IDS440]; o = d['output'].astype(str)
    nw_ = o.map(lambda s: len(s.split()))
    r = {'model': k, 'val: output > 15 kata': int((nw_ > 15).sum()), 'val: output mengandung huruf CJK': int(o.map(lambda s: bool(cjk.search(s))).sum()), 'val: output > 64 token (diduga terpotong)': int((nw_ > 40).sum()), 'val: jenis non-persis %': 100 * (d.jenis.isin(['mirip', 'beda_huruf', 'dibuang'])).mean()}
    if k in ft:
        t = rdrows(O + ft[k]); to = t['output'].astype(str)
        r.update({'test: output memuat CJK': int(to.map(lambda s: bool(cjk.search(s))).sum()), 'test: jenis non-persis %': 100 * t.jenis.isin(['mirip', 'beda_huruf', 'dibuang']).mean()})
    rows.append(r)
d9 = pd.DataFrame(rows); print(d9.round(1).to_string(index=False)); d9.to_csv('parts/t9_format.csv', index=False)

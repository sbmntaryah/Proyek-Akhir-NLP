import sys, json, re, collections
sys.path.insert(0, '/Users/brenda/Downloads/Proyek-Akhir-NLP')
import numpy as np, pandas as pd
from src.data_utils import load_jsonl
from src.evaluate import normalize, exact_match, f1, gold_answers
from src import m3_qwen35 as L
R = '/Users/brenda/Downloads/Proyek-Akhir-NLP/'
O = R + 'outputs/'
val = load_jsonl(R + 'data/raw/validation.jsonl'); test = load_jsonl(R + 'data/raw/test.jsonl'); train = load_jsonl(R + 'data/raw/train.jsonl')
QV = {x['id']: x for x in val}; QT = {x['id']: x for x in test}
golds = {x['id']: gold_answers(x) for x in val}
nwv = lambda i: len(QV[i]['question'].split())
nwt = lambda i: len(QT[i]['question'].split())
def rdans(p, col='answer'):
    d = pd.read_csv(p, keep_default_na=False, dtype={'answer': str, 'output': str})
    return d.set_index('id')[col].to_dict()
def rdrows(p):
    return pd.read_csv(p, keep_default_na=False, dtype={'answer': str, 'output': str}).set_index('id')
def em(i, a): return max(exact_match(a, g) for g in golds[i])
def f1s(i, a): return max(f1(a, g) for g in golds[i])
def sc(i, a): return 50 * (em(i, a) + f1s(i, a))
sub300 = [val[i]['id'] for i in L.sample_ids(len(val), 300, seed=0)]
vlong = [x['id'] for x in val if len(x['question'].split()) >= 9]
IDS440 = sub300 + [i for i in vlong if i not in set(sub300)]
assert len(IDS440) == 440
MODELS = {  # nama -> (path, kolom 'answer')
 'M1 (final)': 'predictions/m1_validation_final.csv',
 'M2 3 model': 'm2_infer/outputs/m2_ens_span_xl42_xl13_mdb_validation_thr0.csv',
 'Qwen3-8B fs2': 'm3_qwen8b/qwen3_8b_validation_set_rows.csv',
 'Qwen3-14B fs2': 'm3_qwen14b/qwen3_14b_validation_set_rows.csv',
 'Qwen3-14B "tipe"': 'm3_prompts/qwen3_14b_tipe_validation_set_rows.csv',
 'Qwen2.5-14B fs2': 'm3_qwen25_14b/qwen25_14b_fs2_validation_set_rows.csv',
 'Qwen3-32B fs2': 'm3_qwen32b/qwen3_32b_fs2_validation_set_rows.csv',
 'Sailor2-8B fs2': 'm3_sailor2_8b/sailor2_8b_fs2_validation_set_rows.csv',
 'QLoRA Qwen3-8B': 'm3_qwen3_8b_lora/qwen3_8b_lora_validation_set_rows.csv',
 'Self-training (fold 0)': 'm2_selftrain/outputs/xlself_f0_validation_thr0.csv',
 'Self-training (fold 1)': 'm2_selftrain/outputs/xlself_f1_validation_thr0.csv',
 'Qwen3-14B fs6 (tambahan)': 'm3_qwen14b_variants/qwen3_14b_fs6_validation_set_rows.csv',
 'Qwen3-14B fs4long (tambahan)': 'm3_qwen14b_variants/qwen3_14b_fs4long_validation_set_rows.csv',
 'Qwen3-14B "bukti" (tambahan)': 'm3_prompts/qwen3_14b_bukti_validation_set_rows.csv',
}
PRED = {k: rdans(O + p) for k, p in MODELS.items()}
PRIORITY = ['14B', '8B', 'tipe', 'Q25']
LLM4 = {'14B': 'Qwen3-14B fs2', '8B': 'Qwen3-8B fs2', 'tipe': 'Qwen3-14B "tipe"', 'Q25': 'Qwen2.5-14B fs2'}
def vote(cands, metric='f1'):
    if metric == 'f1': sim = f1
    else: sim = lambda a, b: 0.5 * exact_match(a, b) + 0.5 * f1(a, b)
    scs = {k: np.mean([sim(cands[k], cands[j]) for j in PRIORITY if j != k]) for k in PRIORITY}
    best = PRIORITY[0]
    for k in PRIORITY[1:]:
        if scs[k] > scs[best] + 1e-12: best = k
    return cands[best], best
PRED['Voting 4 LLM'] = {i: vote({k: PRED[LLM4[k]][i] for k in PRIORITY})[0] for i in IDS440}
def boot_diff(a, b, n=1000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(a) - np.asarray(b); m = len(d)
    bs = np.array([d[rng.integers(0, m, m)].mean() for _ in range(n)])
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
def ci(a, b):
    m, lo, hi = boot_diff(a, b); return f"{m:+.2f} [{lo:+.2f}; {hi:+.2f}]"

def md(df, nd=2):
    cols = list(df.columns)
    out = ['| ' + ' | '.join(str(c) for c in cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append('-' if np.isnan(v) else f'{v:.{nd}f}'.replace('.', ','))
            else: cells.append(str(v).replace('|', '/'))
        out.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)

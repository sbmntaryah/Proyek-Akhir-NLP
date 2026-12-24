import sys, pickle, re, unicodedata
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.append(str(ROOT))
from src import m2_qa as M
from src.data_utils import load_jsonl
from src.paired_bootstrap import paired_bootstrap, verdict, fmt

# ---- Penilaian panitia (salinan dari data/raw/scoring_script.py) ----
_THOUSANDS_DOT = re.compile(r"(?<=\d)\.(?=\d{3}(?!\d))")
def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    text = _THOUSANDS_DOT.sub("", text.casefold())
    chars = [" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text]
    return " ".join("".join(chars).split())
def pair_scores(prediction, gold):
    predicted, expected = normalize(prediction), normalize(gold)
    em = float(predicted == expected)
    if not predicted or not expected: return em, em
    pt, gt = predicted.split(), expected.split()
    overlap = sum((Counter(pt) & Counter(gt)).values())
    if overlap == 0: return em, 0.0
    p, r = overlap / len(pt), overlap / len(gt)
    return em, 2 * p * r / (p + r)
def row_score(pred, aliases):
    s = [pair_scores(pred, a) for a in (aliases or [""])]
    return 50 * (max(a for a, _ in s) + max(b for _, b in s))
_scr = ROOT / "data/raw/scoring_script.py"
if _scr.exists():
    import importlib.util
    spec = importlib.util.spec_from_file_location("scoring_script", _scr); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for a, b in [("Jakarta.", "jakarta"), ("1.500 km²", "1500 km2"), ("tahun 1999", "1999"), ("", ""), ("", "x")]:
        assert m.pair_scores(a, b) == pair_scores(a, b), (a, b)
    print("salinan penilaian sama dengan scoring_script.py")


ROOT=ROOT
import pickle
rd=lambda p: pd.read_csv(ROOT/p,keep_default_na=False,dtype={"answer":str}).set_index("id")["answer"].to_dict()
val=load_jsonl(str(ROOT/"data/raw/validation.jsonl")); test=load_jsonl(str(ROOT/"data/raw/test.jsonl"))
VAL={x["id"]:x for x in val}; QT={x["id"]:x for x in test}
M2V=rd("outputs/m2_infer/outputs/m2_ens_span_xl42_xl13_mdb_validation_thr0.csv"); M2T=rd("outputs/m2_infer/outputs/m2_ens_span_xl42_xl13_mdb_test_thr0.csv")
XV=rd("outputs/m2_o_build/xl5epver_lam0.5_validation.csv"); XT=rd("outputs/m2_o_build/xl5epver_lam0.5_test.csv")
LV=rd("outputs/m3_qwen3_8b_lora_empty/qwen3_8b_lora_empty_validation_set_rows.csv")
LT={**rd("outputs/m3_qwen3_8b_lora_empty/qwen3_8b_lora_empty_test_ge7_rows.csv"),**rd("outputs/m3_qwen3_8b_lora_empty_lt7/qwen3_8b_lora_empty_test_lt7_rows.csv")}
TV=rd("outputs/m3_qwen3_think/qwen3_14b_think_validation_set_rows.csv")
TT={**rd("outputs/m3_qwen3_think/qwen3_14b_think_test_ge7_rows.csv"),**rd("outputs/m3_qwen3_think_short/qwen3_14b_think_test_le6_seed0_rows.csv")}
print("n:",len(LV),len(TV),len(LT),len(TT),"| id sama:",set(LV)==set(TV),"| test id tercakup:",len(set(LT)&set(TT)&set(QT)))
THR=0.4927
old_v=pd.read_csv(ROOT/"outputs/m3_domain_route/domain_scores_validation.csv").set_index("id")["skor_lama"].ge(THR).to_dict()
old_t=pd.read_csv(ROOT/"outputs/m3_domain_route/domain_scores_test.csv").set_index("id")["skor_lama"].ge(THR).to_dict()
def rule_O(i,B,X,L):
    return X[i] if normalize(L[i])==normalize(X[i]) and normalize(X[i])!=normalize(B[i]) else B[i]
def rule_O2(i,B,X,L,T):
    cands={"L":L[i],"X":X[i],"T":T[i]}; n={k:normalize(v) for k,v in cands.items()}
    for k1,k2 in (("L","X"),("L","T"),("X","T")):
        if n[k1]==n[k2]:
            txt=L[i] if "L" in (k1,k2) else X[i]
            return txt if n[k1]!=normalize(B[i]) else B[i]
    return B[i]
ids=list(LV); gold=lambda i:[a["text"] for a in VAL[i]["answers"]]
sc=lambda P: np.array([row_score(P[i],gold(i)) for i in ids])
base=sc(M2V); PO={i:rule_O(i,M2V,XV,LV) for i in ids}; PO2={i:rule_O2(i,M2V,XV,LV,TV) for i in ids}
so,so2=sc(PO),sc(PO2)
chg=np.array([normalize(PO2[i])!=normalize(M2V[i]) for i in ids])
r1=paired_bootstrap(so2,base,n=1000,seed=0); r2=paired_bootstrap(so2,so,n=1000,seed=0)
imp=int((so2>base+1e-9).sum()); wor=int((so2<base-1e-9).sum()); imp2=int((so2>so+1e-9).sum()); wor2=int((so2<so-1e-9).sum())
print(f"validation 440: M2 {base.mean():.2f} | O {so.mean():.2f} | O2 {so2.mean():.2f}")
print("O2 vs M2:",fmt(r1),"| berubah",int(chg.sum()),"membaik",imp,"memburuk",wor)
print("O2 vs O :",fmt(r2),"| membaik",imp2,"memburuk",wor2,"| O2 beda dari O di",sum(normalize(PO2[i])!=normalize(PO[i]) for i in ids))
lolos=so2.mean()>base.mean() and wor>=0 and imp>=1.5*wor and imp>0
lolos2=so2.mean()>so.mean() and imp2>=1.5*wor2 and imp2>0
print("GERBANG (naik vs M2 dan membaik>=1,5x memburuk):","LOLOS" if lolos else "GAGAL","| tambahan vs O:", "LOLOS" if lolos2 else "GAGAL")
# test
BASEP=rd("outputs/m3_oa3_build/files/m3_oa3_test.csv")
import zipfile,io
Z=zipfile.ZipFile("/Users/brenda/Downloads/Proyek-Akhir-NLP/submissions/m3_oa3q36s2_test.zip"); B2={r.split(",",1)[0]:r for r in []}
tdf=pd.read_csv(io.StringIO(Z.read("submission.csv").decode()),keep_default_na=False,dtype=str).set_index("id")["answer"].to_dict()
oldq=[i for i in QT if old_t[i]]
chT=[i for i in oldq if normalize(rule_O2(i,tdf,XT,LT,TT))!=normalize(tdf[i])]
print("test: soal lama",len(oldq),"| O2 mengubah file 85,26 pada",len(chT),"| kosong->jawab",sum(not normalize(tdf[i]) for i in chT),"| jawab->kosong",sum(not normalize(rule_O2(i,tdf,XT,LT,TT)) for i in chT))
for i in chT[:20]: print("  ",QT[i]["question"][:55],"|",repr(tdf[i][:30]),"->",repr(rule_O2(i,tdf,XT,LT,TT)[:30]))
import pickle; pickle.dump((tdf,{i:rule_O2(i,tdf,XT,LT,TT) for i in chT},lolos,lolos2),open("o2.pkl","wb"))

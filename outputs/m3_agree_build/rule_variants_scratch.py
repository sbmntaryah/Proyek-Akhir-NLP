import sys; sys.path.insert(0,'.')
import pandas as pd
from src.data_utils import load_jsonl
from src.evaluate import normalize
from src.m3_qwen36 import sim
from src.m3_qwen36_build import OUT, load, others, read
from src.m3_selfcons import INVALID
test={x['id']:x for x in load_jsonl('data/raw/test.jsonl')}
oa3=dict(read('outputs/m3_oa3_build/files/m3_oa3_test.csv')['answer'])
q=dict(read(f'{OUT}/files/m3_oa3q36_test.csv')['answer'])
s2f=dict(read(f'{OUT}/files/m3_oa3q36s2_test.csv')['answer'])
s1=pd.concat([read(f'{OUT}/test_ge7_seed1_a_rows.csv'),read(f'{OUT}/test_ge7_seed1_b_rows.csv')])
rt=load('test_ge7')
def choose(base,old,news,w):
    ops=[(a,1) for a in old if a is not None]+[(a,w_) for (a,_),w_ in zip(news,w)]
    val=lambda c: round(sum(ww*sim(c,a) for a,ww in ops),9)
    best=max([a for a,_ in ops],key=val)
    return best if val(best)>val(base) else base
def build(wagree,wdis=(1,1)):
    new=dict(q)
    for i in s1.index:
        r=rt[i]
        if s1.at[i,'jenis'] in INVALID or r[3][1] in INVALID: continue
        a0,a1=r[3][0],s1.at[i,'answer']
        w=(wagree,wagree) if normalize(a0)==normalize(a1) else wdis
        # wagree dipakai per seed; total bobot = 2*wagree
        a=choose(oa3[i],others(r),[r[3],(a1,s1.at[i,'jenis'])],w)
        if normalize(a)!=normalize(q[i]): new[i]=a
    return new
base=build(1)
print('rekonstruksi s2 == file Shofi:',sum(normalize(base[i])!=normalize(s2f[i]) for i in s2f),'beda')
for wa in (1.5,2,3):
    n=build(wa)
    ch=[i for i in n if normalize(n[i])!=normalize(s2f[i])]
    print(f'wagree/seed={wa}: beda dari s2 {len(ch)} | kosong->jawab {sum(not s2f[i] for i in ch)} | jawab->kosong {sum(not n[i] for i in ch)}')
    if wa==2:
        for i in ch: print('  ',test[i]['question'][:60],'|',repr(s2f[i][:40]),'->',repr(n[i][:40]),'| OA3',repr(oa3[i][:30]))
agree=sum(normalize(rt[i][3][0])==normalize(s1.at[i,'answer']) for i in s1.index if s1.at[i,'jenis'] not in INVALID and rt[i][3][1] not in INVALID)
print('soal dengan dua seed Qwen3.6 sama:',agree)

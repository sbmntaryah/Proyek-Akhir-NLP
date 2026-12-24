exec(open('v3.py').read().split("print('seed sah'")[0])
from src.baseline_empty import write_predictions
import os,zipfile
ok=[i for i in s1.index if s1.at[i,'jenis'] not in INVALID and rt[i][3][1] not in INVALID]
dis=[i for i in ok if normalize(rt[i][3][0])!=normalize(s1.at[i,'answer'])]
a=[i for i in dis if normalize(s2f[i])!=normalize(oa3[i])]
new=dict(s2f)
for i in a: new[i]=oa3[i]
assert len(a)==16 and set(new)==set(test) and all((not v) or v in test[i]['context'] for i,v in new.items())
write_predictions(new,'out/files/m3_oa3q36s2r_test.csv')
pd.DataFrame([{'id':i,'soal':test[i]['question'],'oa3':oa3[i],'s2_shofi':s2f[i],'baru':new[i]} for i in a]).to_csv('out/files/perubahan_r.csv',index=False)
p='/Users/brenda/Downloads/Proyek-Akhir-NLP/submissions/m3_oa3q36s2r_test.zip'
assert not os.path.exists(p)
with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z: z.write('out/files/m3_oa3q36s2r_test.csv','submission.csv')
print('beda dari 85,26:',sum(normalize(new[i])!=normalize(s2f[i]) for i in new),'| beda dari OA3:',sum(normalize(new[i])!=normalize(oa3[i]) for i in new),'| kosong %.1f%%'%(100*sum(not v for v in new.values())/len(new)),zipfile.ZipFile(p).namelist())

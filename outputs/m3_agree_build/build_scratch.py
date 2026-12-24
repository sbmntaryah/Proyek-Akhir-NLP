exec(open('var.py').read().split("base=build(1)")[0])
from src.baseline_empty import write_predictions
import os,zipfile,json
ag=[i for i in s1.index if s1.at[i,'jenis'] not in INVALID and rt[i][3][1] not in INVALID and normalize(rt[i][3][0])==normalize(s1.at[i,'answer'])]
ch=[i for i in ag if normalize(rt[i][3][0])!=normalize(s2f[i])]
new=dict(s2f)
for i in ch: new[i]=rt[i][3][0]
assert set(new)==set(test) and all(a in test[i]['context'] for i,a in new.items())
os.makedirs('out/files',exist_ok=True)
write_predictions(new,'out/files/m3_oa3q36s2w_test.csv')
pd.DataFrame([{'id':i,'soal':test[i]['question'],'oa3':oa3[i],'s2_shofi':s2f[i],'baru':new[i]} for i in ch]).to_csv('out/files/perubahan.csv',index=False)
d=[i for i in new if normalize(new[i])!=normalize(s2f[i])]
print('beda dari s2 (85,26):',len(d),'| beda dari OA3:',sum(normalize(new[i])!=normalize(oa3[i]) for i in new),'| kosong %.1f%%'%(100*sum(not v for v in new.values())/len(new)))
with zipfile.ZipFile('/Users/brenda/Downloads/Proyek-Akhir-NLP/submissions/m3_oa3q36s2w_test.zip','w',zipfile.ZIP_DEFLATED) as z: z.write('out/files/m3_oa3q36s2w_test.csv','submission.csv')
print(zipfile.ZipFile('/Users/brenda/Downloads/Proyek-Akhir-NLP/submissions/m3_oa3q36s2w_test.zip').namelist())

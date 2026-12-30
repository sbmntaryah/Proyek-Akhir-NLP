import sys; sys.path.insert(0, "/private/tmp/claude-501/s/736212730394/scratchpad/diag")
from common import *
vp = PRED['Voting 4 LLM']
tok = lambda s: normalize(s).split()
def sub_pos(small, big):
    for s in range(len(big) - len(small) + 1):
        if big[s:s + len(small)] == small: return s
    return None
def best_gold(i, a):
    return max(golds[i], key=lambda g: f1(a, g))
rows = []
for i in IDS440:
    a = vp[i]
    if QV[i]['is_impossible'] or not normalize(a): continue
    if em(i, a) == 1 or f1s(i, a) == 0: continue
    g = best_gold(i, a); pt, gt = tok(a), tok(g)
    pos = sub_pos(gt, pt)
    if pos is not None and len(pt) > len(gt): kind = 'terlalu panjang (prediksi memuat gold)'; pre, suf = pt[:pos], pt[pos + len(gt):]
    else:
        pos2 = sub_pos(pt, gt)
        if pos2 is not None and len(gt) > len(pt): kind = 'terlalu pendek (gold memuat prediksi)'; pre, suf = gt[:pos2], gt[pos2 + len(pt):]
        else: kind = 'tumpang tindih sebagian (geser/campur)'; pre, suf = [], []
    rows.append({'id': i, 'kind': kind, 'q': QV[i]['question'], 'gold': g, 'pred': a, 'gl': len(gt), 'pl': len(pt), 'pre': pre, 'suf': suf})
d = pd.DataFrame(rows)
print('batas salah (c) pada voting:', len(d)); print(d.kind.value_counts().to_string())
tp = d[d.kind.str.startswith('terlalu panjang')]; tpd = d[d.kind.str.startswith('terlalu pendek')]
def top(lst, n=8): return collections.Counter(w for L_ in lst for w in L_).most_common(n)
print('terlalu panjang: kelebihan di awal:', top(tp.pre), '| di akhir:', top(tp.suf), '| rata-rata kata lebih awal %.2f akhir %.2f' % (tp.pre.map(len).mean(), tp.suf.map(len).mean()))
print('terlalu pendek: kekurangan di awal:', top(tpd.pre), '| di akhir:', top(tpd.suf), '| rata-rata kata kurang awal %.2f akhir %.2f' % (tpd.pre.map(len).mean(), tpd.suf.map(len).mean()))
print('panjang rata-rata (kata): gold %.2f pred %.2f' % (d.gl.mean(), d.pl.mean()))
# seluruh jawaban non-kosong voting pada soal berjawaban: panjang pred vs gold
al = [i for i in IDS440 if not QV[i]['is_impossible'] and normalize(vp[i])]
plen = np.array([len(tok(vp[i])) for i in al]); glen = np.array([len(tok(best_gold(i, vp[i]))) for i in al])
print('semua soal berjawaban dan dijawab (n=%d): pred rata-rata %.2f median %.0f; gold rata-rata %.2f median %.0f; pred>gold %d, pred<gold %d, sama %d' % (len(al), plen.mean(), np.median(plen), glen.mean(), np.median(glen), (plen > glen).sum(), (plen < glen).sum(), (plen == glen).sum()))
# kebiasaan gold di train
tg = [tok(x['answers'][0]['text']) for x in train if not x['is_impossible'] and x['answers'] and tok(x['answers'][0]['text'])]
tl = np.array([len(t) for t in tg])
print('train gold (n=%d): rata-rata %.2f median %.0f; persentil 25/75/90: %s' % (len(tg), tl.mean(), np.median(tl), np.percentile(tl, [25, 75, 90])))
tf = collections.Counter(t[0] for t in tg).most_common(8); tla = collections.Counter(t[-1] for t in tg).most_common(8)
print('train gold kata pertama:', tf); print('train gold kata terakhir:', tla)
pf = collections.Counter(tok(vp[i])[0] for i in al if tok(vp[i])).most_common(8); pla = collections.Counter(tok(vp[i])[-1] for i in al if tok(vp[i])).most_common(8)
print('voting kata pertama:', pf); print('voting kata terakhir:', pla)
FW = set('yang di pada dengan untuk dari ke dan sebagai oleh dalam adalah akan telah sudah ini itu atau tetapi karena'.split())
print('persen gold diawali kata fungsi: train %.1f%%, voting-pred %.1f%%; diakhiri kata fungsi: train %.1f%%, pred %.1f%%' % (
  100 * np.mean([t[0] in FW for t in tg]), 100 * np.mean([tok(vp[i])[0] in FW for i in al if tok(vp[i])]), 100 * np.mean([t[-1] in FW for t in tg]), 100 * np.mean([tok(vp[i])[-1] in FW for i in al if tok(vp[i])])))
# gold train: berapa persen gold diawali angka, memuat tahun
print('gold train mulai dengan angka: %.1f%%; voting: %.1f%%' % (100 * np.mean([t[0].isdigit() for t in tg]), 100 * np.mean([tok(vp[i])[0].isdigit() for i in al if tok(vp[i])])))
d.to_pickle('parts/p2_rows.pkl')
ex = d.sample(n=min(30, len(d)), random_state=0)
print(ex[['kind', 'q', 'gold', 'pred']].to_string(max_colwidth=60))

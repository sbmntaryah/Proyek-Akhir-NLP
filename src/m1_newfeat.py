"""M1 fitur baru untuk ablation (Langkah 3): dihitung dari tabel kandidat lengkap (src/m1_cv.py).

Fitur baru tidak mengubah 22 fitur baseline dan tidak mengubah `m1_features.py`; dihitung terpisah dari
offset (start, end) tiap kandidat dan teks passage, jadi tabel kandidat tidak perlu dibangun ulang.

Kelompok (tiap kelompok diuji sebagai satu paket di atas baseline):
- N2 kutip dan kurung : in_quote, in_paren, enclosed
    in_quote  = 1 jika awal kandidat berada di dalam tanda kutip (jumlah tanda kutip sebelumnya ganjil,
                atau pasangan kutip lengkung terbuka belum tertutup)
    in_paren  = 1 jika awal kandidat berada di dalam tanda kurung ( ... ) yang belum tertutup
    enclosed  = 1 jika karakter tepat sebelum kandidat adalah pembuka (" “ ( ) dan karakter tepat sesudahnya
                penutup (" ” ) ), yaitu kandidat persis isi kutipan atau kurung
- N3 panjang relatif  : sent_len, n_words_rel
    sent_len    = jumlah kata di kalimat asal kandidat (= jumlah kandidat 1 kata di kalimat itu)
    n_words_rel = n_words / sent_len
- N5 kapitalisasi     : cap_frac, all_cap
    cap_frac = bagian kata kandidat yang diawali huruf kapital
    all_cap  = 1 jika semua kata kandidat diawali huruf kapital
"""
import numpy as np
import pandas as pd

from src.m1_spans import word_tokens

NEW_GROUPS = {
    "N2 kutip dan kurung": ["in_quote", "in_paren", "enclosed"],
    "N3 panjang relatif": ["sent_len", "n_words_rel"],
    "N5 kapitalisasi": ["cap_frac", "all_cap"],
}
NEW_FEATURES = sum(NEW_GROUPS.values(), [])

_OPEN, _CLOSE = '"“(', '"”)'


def _char_state(context):
    """Array (len+1): status kutip dan kurung sebelum tiap posisi. Return (in_quote, in_paren)."""
    n = len(context)
    arr = np.frombuffer(context.encode("utf-32-le"), dtype=np.uint32)
    q_straight = np.cumsum(np.r_[0, arr == ord('"')])
    q_open = np.cumsum(np.r_[0, arr == ord("“")]) - np.cumsum(np.r_[0, arr == ord("”")])
    p_open = np.cumsum(np.r_[0, arr == ord("(")]) - np.cumsum(np.r_[0, arr == ord(")")])
    assert len(q_straight) == n + 1
    return ((q_straight % 2 == 1) | (q_open > 0)).astype(np.int8), (p_open > 0).astype(np.int8)


def new_feature_table(table, records):
    """DataFrame float32 (baris sejajar `table`) berisi NEW_FEATURES.

    Juga mengembalikan jumlah kandidat yang jumlah kata dari tokenisasi passage-nya tidak sama dengan
    `n_words` (harus 0 atau sangat kecil; ini cek konsistensi tokenisasi untuk N5).
    """
    q = table["qidx"].to_numpy()
    st = table["start"].to_numpy()
    en = table["end"].to_numpy()
    nw = table["n_words"].to_numpy()
    out = {c: np.zeros(len(table), dtype=np.float32) for c in NEW_FEATURES}

    # N3: panjang kalimat dari jumlah kandidat 1 kata per (soal, kalimat)
    key = q.astype(np.int64) * 100000 + table["sent_idx"].to_numpy()
    sent_len = pd.Series((nw == 1).astype(np.int32)).groupby(key).transform("sum").to_numpy()
    out["sent_len"][:] = sent_len
    out["n_words_rel"][:] = nw / np.maximum(sent_len, 1)

    bounds = np.flatnonzero(np.r_[True, q[1:] != q[:-1], True])
    mismatch = 0
    for a, b in zip(bounds[:-1], bounds[1:]):
        ctx = records[int(q[a])]["context"]
        s, e = st[a:b], en[a:b]
        # N2
        in_q, in_p = _char_state(ctx)
        out["in_quote"][a:b] = in_q[s]
        out["in_paren"][a:b] = in_p[s]
        prev = np.array([ctx[i - 1] if i > 0 else "" for i in s], dtype=object)
        nxt = np.array([ctx[i] if i < len(ctx) else "" for i in e], dtype=object)
        out["enclosed"][a:b] = [int(p != "" and p in _OPEN and n != "" and n in _CLOSE)
                                for p, n in zip(prev, nxt)]
        # N5: kapitalisasi per kata passage, dijumlahkan dengan jumlah kumulatif
        toks = word_tokens(ctx, 0, len(ctx))
        ts = np.array([t[0] for t in toks])
        te = np.array([t[1] for t in toks])
        cum = np.r_[0, np.cumsum([ctx[t[0]].isupper() for t in toks])]
        i = np.minimum(np.searchsorted(ts, s), len(toks) - 1)
        j = np.minimum(np.searchsorted(te, e), len(toks) - 1)                # indeks kata terakhir (kata berakhir tepat di e)
        n_tok = j - i + 1
        mismatch += int((n_tok != nw[a:b]).sum())
        caps = cum[j + 1] - cum[i]
        out["cap_frac"][a:b] = caps / np.maximum(n_tok, 1)
        out["all_cap"][a:b] = (caps == n_tok).astype(np.float32)
    return pd.DataFrame(out, columns=NEW_FEATURES), mismatch

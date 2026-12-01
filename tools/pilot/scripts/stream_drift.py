"""Signed (provided - MFA split) start offset per segment along one stream: is it MFA or a timestamp drift?"""
import difflib, json, os, sys, statistics as st, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split_report import tg_words, norm
O, D, stream = sys.argv[1], sys.argv[2], sys.argv[3]
m = os.path.join(O, "mfa")
rows = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(O, "filtered.jsonl"))}
pieces = collections.defaultdict(list)
for l in open(os.path.join(m, "split_map.jsonl")):
    p = json.loads(l); pieces[p["seg"]].append(p)
conv, spk = stream.rsplit("_", 1)
pw_all = [(w["start"], w["end"], norm(w["word"])) for w in json.load(open(f"{D}/{conv}/speaker_{spk}_transcript.json"))["words"]]
for sid in sorted(s for s in pieces if s.startswith(stream)):
    r = rows[sid]; mw = []
    for p in sorted(pieces[sid], key=lambda p: p["start"]):
        w = tg_words(os.path.join(m, "aligned_split", stream, p["piece"] + ".TextGrid"), p["start"]); mw += w or []
    pw = [w for w in pw_all if r["start"] - 0.5 <= w[0] < r["end"] + 0.5]
    sm = difflib.SequenceMatcher(a=[w[2] for w in mw], b=[w[2] for w in pw], autojunk=False)
    d = [pw[b.b + i][0] - mw[b.a + i][0] for b in sm.get_matching_blocks() for i in range(b.size)]
    if d:
        print(f"{r['start']:7.1f}s  n={len(d):3d}  median(prov-mfa)={1000*st.median(d):+5.0f} ms  {'*' if abs(st.median(d))>0.2 else ''}")

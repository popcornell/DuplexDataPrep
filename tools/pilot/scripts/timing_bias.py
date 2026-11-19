import json,glob,os,re,difflib,statistics as st
from praatio import textgrid
O='/groups/gai51740/aci19134xt/openyap-relabel/pilot'; D='/home/aci19134xt/code/openyap-relabel/data'
n=lambda w:re.sub(r"[^a-z']","",w.lower())
rows={json.loads(l)['id']:json.loads(l) for l in open(O+'/filtered.jsonl')}
P={}; ds=[]; de=[]; dur_m=[]; dur_p=[]; per=[]
for p in glob.glob(O+'/mfa/aligned/*/*.TextGrid'):
    r=rows[os.path.basename(p)[:-9]]
    if r['status']!='trusted': continue
    k=(r['conv'],r['spk'])
    if k not in P: P[k]=[(w['start'],w['end'],n(w['word'])) for w in json.load(open(f"{D}/{k[0]}/speaker_{k[1]}_transcript.json"))['words']]
    mw=[(r['start']+e.start,r['start']+e.end,n(e.label)) for e in textgrid.openTextgrid(p,includeEmptyIntervals=False).getTier('words').entries if n(e.label)]
    pw=[w for w in P[k] if r['start']-.5<=w[0]<r['end']+.5]
    sm=difflib.SequenceMatcher(a=[w[2] for w in mw],b=[w[2] for w in pw],autojunk=False)
    for b in sm.get_matching_blocks():
        for i in range(b.size):
            m,q=mw[b.a+i],pw[b.b+i]; ds.append(q[0]-m[0]); de.append(q[1]-m[1]); dur_m.append(m[1]-m[0]); dur_p.append(q[1]-q[0]); per.append((k,q[0]-m[0]))
q=lambda v:[round(1000*x) for x in (sorted(v)[len(v)//10],st.median(v),sorted(v)[9*len(v)//10])]
print('matched words',len(ds))
print('provided-MFA start ms p10/50/90',q(ds)); print('provided-MFA end ms p10/50/90',q(de))
print('word dur ms MFA p10/50/90',q(dur_m),' provided',q(dur_p))
import collections; g=collections.defaultdict(list)
for k,d in per: g[k].append(d)
for k,v in sorted(g.items()): print(k, 'median start offset ms', round(1000*st.median(v)), 'spread(IQR) ms', round(1000*(sorted(v)[3*len(v)//4]-sorted(v)[len(v)//4])))

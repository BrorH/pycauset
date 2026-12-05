import json,collections,sys,glob
sig=collections.Counter(); ex={}; docs=collections.Counter(); nprog=0; cover=collections.Counter(); steps=0
only=sys.argv[2] if len(sys.argv)>2 else None
for f in glob.glob(sys.argv[1]):
  for l in open(f,encoding='utf-8'):
    try: r=json.loads(l)
    except Exception: continue
    if r['kind']=='_digest': nprog+=1; steps+=r['nsteps']; continue
    if r['kind']=='_summary':
        docs.update(r['docs']); cover.update(r['cover']); continue
    sig[r['sig']]+=1; ex.setdefault(r['sig'],[]).append(r)
print('programs',nprog,'trace lines',steps,'cover',dict(cover))
for s,c in sorted(sig.items(), key=lambda t:t[0]):
    if only and only not in s: continue
    e=ex[s][0]
    print('%5d %s | seeds %s | %s | %s'%(c,s,[x['seed'] for x in ex[s][:4]],e['detail'][:260].replace('\n',' '),e['operands']))
if not only:
    print('DOCS'); 
    for k,v in docs.most_common(): print('  ',v,k)

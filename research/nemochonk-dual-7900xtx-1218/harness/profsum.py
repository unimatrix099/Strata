import sqlite3,sys,re
c=sqlite3.connect(sys.argv[1]+'/run_results.db')
rows=c.execute('select agent_abs_index,name,count(*),sum(duration)/1e6,min(start),max("end") from kernels group by 1,2').fetchall()
import collections
tot=collections.defaultdict(float); span={}
for a,n,k,d,s,e in rows:
    tot[a]+=d; span[a]=(min(span.get(a,(s,e))[0],s),max(span.get(a,(s,e))[1],e))
for a in sorted(tot):
    print(f'== agent {a}: {tot[a]:.0f} ms in kernels, span {(span[a][1]-span[a][0])/1e6:.0f} ms')
    for aa,n,k,d,s,e in sorted(rows,key=lambda r:-r[3]):
        n2=re.sub(r'\(.*','',n).replace('strata::nemochonk::','').replace('void ','')
        if aa==a and d>tot[a]*0.012: print(f'  {d:9.1f} ms {100*d/tot[a]:5.1f}%  {k:7d}x  {n2[:80]}')

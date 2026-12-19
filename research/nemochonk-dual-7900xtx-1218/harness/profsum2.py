import sqlite3,sys,re,collections
c=sqlite3.connect(sys.argv[1]+'/run_results.db'); ntok=float(sys.argv[2]) if len(sys.argv)>2 else 1
rows=c.execute('select agent_abs_index,name,count(*),sum(duration)/1e6,avg(grid_x*grid_y*grid_z),avg(workgroup_x) from kernels group by 1,2').fetchall()
tot=collections.defaultdict(float)
for r in rows: tot[r[0]]+=r[3]
for a in sorted(tot):
    print(f'== agent {a}: {tot[a]:.0f} ms in kernels = {tot[a]/ntok:.2f} ms/token')
    for aa,n,k,d,g,w in sorted(rows,key=lambda r:-r[3]):
        n2=re.sub(r'\(.*','',n).replace('strata::nemochonk::','').replace('void ','')
        if aa==a and d>tot[a]*0.008: print(f'  {d:8.1f} ms {100*d/tot[a]:5.1f}%  {k/ntok:7.1f}/tok  {1000*d/k:8.1f} us  thr {g:9.0f}  {n2[:70]}')

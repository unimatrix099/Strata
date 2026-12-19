import sqlite3,sys,re,statistics as st
d=sys.argv[1]; ntok=float(sys.argv[2]); topn=int(sys.argv[3]) if len(sys.argv)>3 else 30
c=sqlite3.connect(f'/workspace/nc-work/{d}/run_results.db')
def short(n):
    n=n.replace('strata::nemochonk::','').replace('(anonymous namespace)::','').replace('void ','')
    m=re.match(r'([\w:]+)(<[^(]*>)?\(',n)
    if not m: return n[:44]
    t=(m.group(2) or '').replace('(NcQuantType)4','Q8_0').replace('(NcKvType)0','BF16').replace('__hip_bfloat16','bf16').replace(' ','')
    return (m.group(1)+t)[:46]
for agent,label in ((2,'MAIN card'),(1,'SECOND card')):
    rows={}
    for name,dur,gx,gy,wx in c.execute('select name,duration,grid_x,grid_y,workgroup_x from kernels where agent_abs_index=?',(agent,)):
        r=rows.setdefault(short(name),[[],0.0]); r[0].append(dur/1e3); r[1]+=gx*gy/max(wx,1)
    tot=sum(sum(v[0]) for v in rows.values()); n=sum(len(v[0]) for v in rows.values())
    print(f'== {label}: {tot/1e3/ntok:.2f} ms kernel time per token, {n/ntok:.0f} launches per token')
    print(f'{"kernel":46s} {"n/tok":>6s} {"mean us":>8s} {"median":>7s} {"ms/tok":>7s} {"share":>6s} {"cum":>5s} {"blocks":>8s}')
    cum=0
    for k,(v,b) in sorted(rows.items(),key=lambda x:-sum(x[1][0]))[:topn]:
        s=sum(v); cum+=s
        print(f'{k:46s} {len(v)/ntok:6.1f} {s/len(v):8.1f} {st.median(v):7.1f} {s/1e3/ntok:7.3f} {100*s/tot:5.1f}% {100*cum/tot:4.0f}% {b/len(v):8.0f}')

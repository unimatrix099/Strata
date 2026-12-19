#!/usr/bin/env python3
"""gguf_hdr.py FILE_OR_URL [--list]: tensor formats of a GGUF from its header (local file, or a URL read by range requests)."""
import sys,struct,urllib.request,collections,os
src=sys.argv[1]
class R:
    def __init__(s,src):
        s.src=src; s.buf=b''; s.pos=0; s.url=src.startswith('http')
        if not s.url: s.f=open(src,'rb')
    def need(s,n):
        while len(s.buf)-s.pos<n:
            if s.url:
                a=len(s.buf); rq=urllib.request.Request(s.src,headers={'Range':f'bytes={a}-{a+(8<<20)-1}'})
                s.buf+=urllib.request.urlopen(rq,timeout=120).read()
            else: s.buf+=s.f.read(8<<20)
    def rd(s,n): s.need(n); b=s.buf[s.pos:s.pos+n]; s.pos+=n; return b
    def u32(s): return struct.unpack('<I',s.rd(4))[0]
    def u64(s): return struct.unpack('<Q',s.rd(8))[0]
    def st(s): return s.rd(s.u64()).decode('utf8','replace')
r=R(src)
assert r.rd(4)==b'GGUF'; ver=r.u32(); nt=r.u64(); nkv=r.u64()
SZ={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def val(t):
    if t in SZ: return r.rd(SZ[t])
    if t==8: return r.st()
    if t==9:
        et=r.u32(); n=r.u64()
        if et in SZ: r.rd(SZ[et]*n); return f'[{n}]'
        return [val(et) for _ in range(n)][:3]
meta={}
for _ in range(nkv):
    k=r.st(); t=r.u32(); v=val(t); meta[k]=(t,v)
T={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',29:'IQ1_M',30:'BF16',34:'TQ1_0',35:'TQ2_0',39:'MXFP4'}
BPW={'F32':32,'F16':16,'BF16':16,'Q8_0':8.5,'Q6_K':6.5625,'Q5_K':5.5,'Q4_K':4.5,'Q3_K':3.4375,'Q2_K':2.625,'IQ4_XS':4.25,'IQ4_NL':4.5,'IQ3_S':3.4375,'IQ3_XXS':3.0625,'IQ2_S':2.5625,'IQ2_XS':2.3125,'IQ2_XXS':2.0625,'IQ1_M':1.75,'IQ1_S':1.5625,'MXFP4':4.25,'Q4_0':4.5,'Q5_0':5.5}
agg=collections.defaultdict(lambda:[0,0]); rows=[]
for _ in range(nt):
    name=r.st(); nd=r.u32(); dims=[r.u64() for _ in range(nd)]; t=r.u32(); off=r.u64()
    ne=1
    for d in dims: ne*=d
    ty=T.get(t,str(t)); grp='experts' if ('exps' in name or 'expert' in name) else ('mtp' if 'mtp' in name or name.startswith('blk.40') else ('head/embd' if name in('output.weight','token_embd.weight') else 'dense'))
    agg[(grp,ty)][0]+=1; agg[(grp,ty)][1]+=ne*BPW.get(ty,0)/8; rows.append((name,dims,ty))
print(os.path.basename(src),'tensors',nt)
for (g,ty),(n,b) in sorted(agg.items()): print(f'  {g:10s} {ty:8s} {n:5d} tensors {b/1e9:7.2f} GB')
if '--list' in sys.argv:
    for n,d,t in rows[:int(os.environ.get('N','80'))]: print('   ',t,d,n)

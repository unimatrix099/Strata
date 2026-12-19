#!/usr/bin/env python3
"""klcheck2.py: last-position logits after real-text prompts, old prompt kernels (NC_HIP_WMMA=0 NC_IDX_SAMPLE=0
NC_MTP_KVONLY=0) against the new defaults; a second old run gives the run-to-run noise floor."""
import subprocess,os,math,array
M='/workspace/mroc_llama_workspace/llm-rig/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf'
B='/workspace/strata-nc/build-nc/strata-nemochonk'
docs=''.join(open('/workspace/strata-nc/docs/'+f,errors='ignore').read() for f in ['DETAILS.md','SETTINGS.md','AMD_HIP.md'])
P=[docs[5000:6500],docs[40000:47000],docs[60000:132000],docs[10000:82000]]
OLD={'NC_HIP_WMMA':'0','NC_IDX_SAMPLE':'0','NC_MTP_KVONLY':'0'}
def run(tag,i,env):
    d=f'/workspace/nc-work/kl/{tag}-{i}'; os.makedirs(d,exist_ok=True)
    e=dict(os.environ); e.update(env)
    subprocess.run([B,'--model',M,'--gpu-ids','1','--peer-device','0','--peer-reserve-gb','1.5','--ctx','32768','--chunk','1024','--cpu-threads','12','--dense-q8','1','--mtp','1','--prompt',P[i],'--gen','1','--dump-taps',d],capture_output=True,timeout=1200,env=e)
    a=array.array('f'); a.frombytes(open(d+'/last_logits.bin','rb').read()); return a
def stats(a,b):
    ma=max(a); mb=max(b)
    za=sum(math.exp(x-ma) for x in a); zb=sum(math.exp(x-mb) for x in b)
    kl=0.0
    for x,y in zip(a,b):
        p=math.exp(x-ma)/za
        if p>1e-12: kl+=p*((x-ma-math.log(za))-(y-mb-math.log(zb)))
    ta=max(range(len(a)),key=a.__getitem__); tb=max(range(len(b)),key=b.__getitem__)
    return kl,ta==tb,math.exp(a[ta]-ma)/za
res=[]
for i in range(len(P)):
    a=run('old-a',i,OLD); a2=run('old-b',i,OLD); n=run('new',i,{})
    kn,tn,_=stats(a,a2); kq,tq,p1=stats(a,n)
    res.append((kn,kq,tn,tq)); print(f"prompt {i} ({len(P[i])} chars): top-1 p={p1:.3f} | noise KL {kn:.5f} top1 same {tn} | new KL {kq:.5f} top1 same {tq}",flush=True)
print(f"MEAN noise KL {sum(r[0] for r in res)/len(res):.5f} | new KL {sum(r[1] for r in res)/len(res):.5f} | top-1 agreement new {sum(r[3] for r in res)}/{len(res)}, noise {sum(r[2] for r in res)}/{len(res)}")

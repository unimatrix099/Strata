#!/usr/bin/env python3
"""klcheck.py: last-position logits (engine --dump-taps) with BF16 dense vs --dense-q8, on text prompts.
KL(P_bf16 || P_q8), top-1 agreement; a second BF16 run gives the run-to-run noise floor."""
import subprocess,os,struct,math,sys,array,json
M='/workspace/mroc_llama_workspace/llm-rig/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf'
B='/workspace/strata-nc/build-nc/strata-nemochonk'
docs=open('/workspace/strata-nc/docs/DETAILS.md',errors='ignore').read()
P=["The capital of France is","def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
   docs[5000:6200],docs[40000:41500],"Once upon a time, in a small village by the sea, there lived an old fisherman who",
   "The three laws of thermodynamics state that energy"]
def run(tag,i,extra):
    d=f'/workspace/nc-work/kl/{tag}-{i}'; os.makedirs(d,exist_ok=True)
    subprocess.run([B,'--model',M,'--gpu-ids','1','--peer-device','0','--peer-reserve-gb','1.5','--ctx','8192','--cpu-threads','12','--prompt',P[i],'--gen','1','--dump-taps',d,*extra],capture_output=True,timeout=900)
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
    a=run('bf16a',i,[]); a2=run('bf16b',i,[]); q=run('q8',i,['--dense-q8','1'])
    kn,tn,_=stats(a,a2); kq,tq,p1=stats(a,q)
    res.append((kn,kq,tn,tq)); print(f"prompt {i}: top-1 p={p1:.3f} | noise KL {kn:.5f} top1 same {tn} | q8 KL {kq:.5f} top1 same {tq}",flush=True)
print(f"MEAN noise KL {sum(r[0] for r in res)/len(res):.5f} | q8 KL {sum(r[1] for r in res)/len(res):.5f} | top-1 agreement q8 {sum(r[3] for r in res)}/{len(res)}")

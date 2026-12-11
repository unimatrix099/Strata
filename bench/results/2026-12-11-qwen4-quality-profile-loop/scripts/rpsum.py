import re, sys
f=sys.argv[1]; rows=[]
for l in open(f):
    p=[x.strip() for x in l.split('|')]
    if len(p)>8 and p[2]=='KERNEL_DISPATCH':
        n=p[1].replace('(anonymous namespace)::','').replace('strata::kernels::','').replace('strata::','').replace('void ','')
        n=re.sub(r'\(.*','',n)
        rows.append((n[:72],int(p[3]),int(p[4])))
wait=sum(d for n,c,d in rows if 'wait_flag' in n); tot=sum(d for n,c,d in rows)-wait
def cat(n):
    for k,pat in [('routed experts','s27_gu|native_down|native_gu_fused|resident_plan|swiglu_quant|expert|moe'),('dense Q8 GEMV (proj/shared)','q8_0_packed|mmvq|quantize_q8'),
                  ('hyper-connection','^gr_|hc_'),('attention','attn|apply<|rope|qsa|select'),('GDN','gdn'),('router','router'),('head/bf16','bf16|mmvf'),('sampler','sampler|argmax|topk')]:
        if re.search(pat,n): return k
    return 'other'
c={}
for n,k,d in rows:
    if 'wait_flag' in n: continue
    c[cat(n)]=c.get(cat(n),0)+d
print('kernel time %.0f ms (excluding cross-card wait kernels %.0f ms)'%(tot/1e6,wait/1e6))
for k,v in sorted(c.items(),key=lambda x:-x[1]): print('  %-30s %6.1f%%'%(k,100*v/tot))
for n,k,d in sorted(rows,key=lambda r:-r[2])[:int(sys.argv[2]) if len(sys.argv)>2 else 25]:
    if 'wait_flag' in n: continue
    print('  %-72s %7d calls %6.1f%% %6.1f us avg'%(n,k,100*d/tot,d/k/1e3))

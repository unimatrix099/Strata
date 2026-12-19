import sys,array,math,itertools,subprocess,os
exec(open('/workspace/nc-work/klcheck2.py').read().split("res=[]")[0])
i=int(sys.argv[1]); L={}
for tag,env in [('old-a',None),('old-b',None),('old-c',OLD),('new',None),('new-b',{}),('new-c',{})]:
    if env is None:
        a=array.array('f'); a.frombytes(open(f'/workspace/nc-work/kl/{tag}-{i}/last_logits.bin','rb').read()); L[tag]=a
    else: L[tag]=run(tag,i,env)
for x,y in itertools.combinations(L,2): print(f"{x:6s} vs {y:6s}: KL {stats(L[x],L[y])[0]:.5f}")

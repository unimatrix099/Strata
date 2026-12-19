import re,sys
rows=[]
for l in open(sys.argv[1]):
    if '[nc-pt]' not in l: continue
    T=int(re.search(r'T=(\d+)',l).group(1))
    if T!=int(sys.argv[2]) if len(sys.argv)>2 else T<512: continue
    d={k:float(v) for k,v in re.findall(r'\| (\w+) ([\d.]+)',l)}
    d['total']=float(re.search(r'total=([\d.]+)',l).group(1)); d['pos']=int(re.search(r'pos=(\d+)',l).group(1)); d['T']=T; rows.append(d)
keys=['total','embed','router','gdp','dsa','dense','shared','dispatch','routed','final','mtp']
print('pos      '+' '.join('%8s'%k for k in keys)+'   tok/s')
for lo,hi in [(0,3000),(8000,20000),(60000,70000),(118000,128000),(180000,190000),(234000,244000)]:
    sel=[r for r in rows if lo<=r['pos']<hi]
    if sel: print('%6dK  '%(lo//1000)+' '.join('%8.1f'%(sum(r[k] for r in sel)/len(sel)) for k in keys)+'  %6.0f'%(sum(r['T'] for r in sel)/sum(r['total'] for r in sel)*1000))

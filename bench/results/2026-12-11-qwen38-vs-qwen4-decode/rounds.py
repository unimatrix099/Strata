import re,sys
for f in sys.argv[1:]:
    G=A=O=MS=0; n=0
    for l in open(f,errors='replace'):
        m=re.search(r'(\d+) generated in (\d+) ms.*drafts accepted (\d+) of (\d+)',l)
        if not m: continue
        g,ms,a,o=map(int,m.groups())
        if g<100: continue
        G+=g;MS+=ms;A+=a;O+=o;n+=1
    if not n: print(f,'no lines'); continue
    R=G-A
    print(f"{f}: {n} requests, {G} tokens, {G/MS*1000:.1f} tok/s, drafts accepted {A}/{O} = {A/O:.0%}, drafts offered per round {O/R:.2f}, tokens per round {G/R:.2f}, ms per round {MS/R:.1f}")

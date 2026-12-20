from swap import *
@torch.no_grad()
def run():
 e=Simulator(get_adapter(),'valid')
 rows=[]
 for fb,m,seq,base in paths(e):
    if m!='kc':continue
    end=replay(e,fb,seq,base)
    for d in read(o/'swap_sets.csv'):
        if d['rule'] not in ['module','probe'] or float(d['max_gap'])>.02:continue
        j=int(d['window'])
        for group in ['original','replacement']:
            ix=[e.ki[k] for k in d[group].split()]
            init=e.init[j].numpy()[ix]>=.5
            final=end[:,j,ix]>=.5
            n=(~init).sum()
            up=(final&~init).sum(1).mean()/n
            down=(~final&init).sum(1).mean()/n
            rows.append(dict(feedback=fb,window=j,group=d['rule']+group,up=up,down=down,ep=up-down,probes=np.mean([len(e.ad.probes[e.ks[a]]) for a in ix])))
    for group in sorted({r['group'] for r in rows}):
        print(fb,group,np.mean([[r[k] for k in ['up','down','ep','probes']] for r in rows if r['feedback']==fb and r['group']==group],0))
 save('swap_crossings.csv',rows)
run()

from prefix import o,np
from annotate import save
import pandas as pd
data=pd.read_csv(o/'swap_paths.csv')
sets=pd.read_csv(o/'swap_sets.csv')
summary=[]
for rule,cut in [('module',.02),('module',1),('module',.01),('family',.02),('probe',.02)]:
 d=data[(data.rule==rule)&(data.gap<=cut)]
 s=sets[(sets.rule==rule)&(sets.max_gap<=cut)]
 print(rule,cut,len(s),s.mean_gap.mean(),s.weak.median())
 _,ix=np.unique(s.student,return_inverse=True)
 n=max(ix)+1
 weights=np.random.default_rng(390).multinomial(n,np.full(n,1/n),4000)[:,ix]
 weights=weights/weights.sum(1,keepdims=True)
 for fb in ['threshold','bernoulli']:
    for policy in ['kc','old','expanded','old-kc','expanded-kc']:
        df=d[(d.feedback==fb)&(d.policy==policy.split('-')[0])].sort_values(['window','rep'])
        assert np.array_equal(df.student.values.reshape(-1,9)[:,0],s.student.values)
        vals=df[['ep','swap','gain','swap_gain']].to_numpy()
        if policy=='kc':base=vals.copy()
        if '-' in policy:vals=vals-base
        a,b,g,h=vals.T
        diff=a-b
        ave=diff.reshape(-1,9).mean(1)
        lo,hi=np.quantile(weights@ave,[.025,.975])
        row=dict(rule=rule,cut=cut,windows=len(s),students=n,feedback=fb,policy=policy,original=a.mean(),swapped=b.mean(),delta=diff.mean(),lo=lo,hi=hi,same=np.mean(abs(diff)<1e-8),higher=np.mean(diff>1e-8),lower=np.mean(diff< -1e-8),mae=abs(diff).mean(),window_mae=abs(ave).mean(),corr=np.corrcoef(a,b)[0,1],gain=g.mean(),swap_gain=h.mean())
        summary.append(row)
        if cut==.02 and rule=='module':print(fb,policy,*np.round(list(row.values())[6:],5))
        elif policy in ['kc','old-kc']:print(fb,policy,*np.round(list(row.values())[6:11],5))
save('swap_summary.csv',summary)

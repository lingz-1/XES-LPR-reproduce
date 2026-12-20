from ppo import *
def rows(f):return list(csv.DictReader(read(out/f).splitlines()))
def ci(u,v):
    us,idx,sizes=np.unique(u,return_inverse=True,return_counts=True)
    b=np.random.default_rng(134).integers(len(us),size=(2000,len(us)))
    sums=np.bincount(idx,weights=v)
    return *np.quantile(sums[b].sum(1)/sizes[b].sum(1),[.025,.975]),(sums/sizes).mean()
index=rows('cohort.csv');n=len(index)
us=np.array([i['student_id'] for i in json.loads(read(td/'lpr_valid_tasks.json')) if i['status']=='eligible'])
assert len(us)==n
coverage=np.array([int(i['covered']) for i in index])
unmet=np.array([int(i['targets'])-int(i['initial']) for i in index])
paths=rows('sample_paths.csv')
assert len(paths)==6*n
results=[];details=[];pathstats=[]
for group,keep in [('all',coverage>=0),('covered',coverage>0),('no_coverage',coverage==0),('unmet2+',unmet>=2)]:
    pairs=[(paths[2*i*n+j],paths[(2*i+1)*n+j]) for i in range(3) for j in np.flatnonzero(keep)]
    assert all(x['window']==y['window'] and x['seed']==y['seed'] for x,y in pairs)
    diff=[(x['path'].split(),y['path'].split()) for x,y in pairs]
    assert all(len(x)==len(y)==20 for x,y in diff)
    pathstats.append(dict(group=group,total=len(pairs),identical=sum(x==y for x,y in diff),same_set=sum(set(x)==set(y) for x,y in diff),shared_unique=np.mean([len(set(x)&set(y)) for x,y in diff]),same_ep=sum(x['ep']==y['ep'] for x,y in pairs)))
    for fb in ['threshold','bernoulli']:
        z=np.load(out/('sample_'+fb+'.npy'))
        assert np.isfinite(z).all()
        a=z.mean(0)[:,:,keep,:]
        m=a.mean((0,2))
        dif=(a[:,1,:,0]-a[:,0,:,0]).mean(0)
        lo,hi,s=ci(us[keep],dif)
        result=dict(group=group,feedback=fb,n=keep.sum(),students=len(set(us[keep])),kc=m[0,0],ability=m[1,0],delta=dif.mean(),low=lo,high=hi,student_delta=s)
        for j,attr in enumerate(['gain','correct','targetkc','match','repeat','all_mastered','weak_gain','labelled'],1):
            for i in [0,1]:result[attr+str(i)]=m[i,j]
        results.append(result)
        print(group,fb,keep.sum(),*[round(float(r),5) for r in [*m[:,0],dif.mean(),lo,hi,*m[:,2],*m[:,4],*m[:,5]]])
        for i,seed in enumerate(seeds):
            b=a[i,:,:,0].mean(1)
            details.append(dict(group=group,feedback=fb,seed=seed,kc=b[0],ability=b[1],delta=b[1]-b[0]))
save('sample_results.csv',results);save('sample_seeds.csv',details);save('sample_path_stats.csv',pathstats)
print('goal coverage',coverage.sum(),sum(int(i['targets']) for i in index))

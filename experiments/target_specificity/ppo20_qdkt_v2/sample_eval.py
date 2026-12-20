from ppo import *
def load_model(seed,arm):
    policy=Policy()
    policy.load_state_dict(torch.load(out/f'actor_critic_{seed}_{arm}.pt',map_location='cpu',weights_only=True))
    return policy.eval()
def draws(tasks,seed):
    def one(task):
        h=hashlib.sha256(f'{seed}:{task.task_id}'.encode()).digest()
        rng=random.Random(int.from_bytes(h[:8],'big'))
        return [rng.random() for j in range(H)]
    return torch.tensor([one(t) for t in tasks],dtype=torch.float64)
@torch.no_grad()
def evaluate():
    ad=get_adapter()
    env=Simulator(ad,'valid');pub=Public(env)
    rows=[];paths=[]
    save('catalog.csv',[dict(q=q,kc=' '.join(catalog[q]),labels=' '.join('A'+str(j+1) for j,x in enumerate(pub.tags[i]) if x),question=items[q]) for i,q in enumerate(env.Q)])
    save('cohort.csv',[dict(window=j,targets=len(t.targets),covered=int(pub.count[j]),initial=t.initial_mastered_count,goal=' '.join(t.targets)) for j,t in enumerate(env.tasks)])
    for fb in ['threshold','bernoulli']:
        outs=[]
        for s in seeds:
            unif=draws(env.tasks,s) if fb=='bernoulli' else None
            vals=[]
            for seed in seeds:
                for arm in (0,1):
                    net=load_model(seed,arm); draw=torch.Generator().manual_seed(10000+s)
                    stats=[];routes=[];answers=[]
                    for ids in torch.arange(len(env.tasks)).split(64):
                        a,b,c=play(env,pub,ids,net,arm,False,None if unif is None else unif[ids],draw)
                        stats.append(a);routes.append(b);answers.append(c)
                    met=torch.cat(stats);r=torch.cat(routes);y=torch.cat(answers)
                    labelled=(pub.tags.sum(1)>0)[r].float().mean(1)
                    met=torch.cat([met,labelled[:,None].double()],1)
                    log(fb,s,seed,arm,np.round(met.mean(0).numpy(),4).tolist())
                    vals.append(met.numpy())
                    if fb=='threshold' and s==42:
                        for j,(seq,ans) in enumerate(zip(r.tolist(),y.tolist())):
                            paths.append(dict(window=j,seed=seed,policy=['KC','KC+A'][arm],ep=float(met[j,0]),goal=' '.join(env.tasks[j].targets),path=' '.join(env.Q[ix] for ix in seq),feedback=''.join(map(str,ans)),distinct=len(set(seq))))
                    if s==42:
                        public_env=LPREnv(ad,env.tasks,feedback=fb)
                        for j in np.linspace(0,len(env.tasks)-1,8,dtype=int):
                            obs=public_env.reset(env.tasks[j].task_id,20,s)
                            assert 'probability' not in obs
                            total=0.
                            for pos,ix in enumerate(r[j].tolist()):
                                obs,reward,term,trunc,info=public_env.step(env.Q[ix])
                                assert info['response']==int(y[j,pos]) and trunc==(pos==H-1)
                                total+=reward
                            ev=public_env.evaluate()
                            assert abs(ev['ep']-float(met[j,0]))<1e-7 and abs(total-float(met[j,1]))<1e-5
                            rows.append(dict(window=j,seed=seed,arm=arm,feedback=fb,steps=20,ep=ev['ep'],error=abs(total-float(met[j,1]))))
            outs.append(vals)
        np.save(out/('sample_'+fb+'.npy'),np.array(outs).reshape(-1,3,2,len(env.tasks),9))
        if fb=='threshold':save('sample_paths.csv',paths)
        save('sample_checks.csv',rows)
    log('verified',len(rows)*20)
if __name__=='__main__':
    items={r['question_id']:r['question'] for r in map(json.loads,read(data/'questions/items.jsonl').splitlines())}
    catalog=json.loads(read(data/'questions/question_kc.json'))
    evaluate()

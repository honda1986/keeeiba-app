"""そのレースのオッズをまったく使わずに買い目を選ぶ(中央 2022〜2026年。払戻は確定。2026-12-30)
  KEIBA_CACHE=/path/to/cache.pkl BASE=/path/to/dir python tools/experiments/no_odds.py
  先に同じ BASE で oshi2_preodds.py(preodds_base.pkl)と use_base.py nerai(nr.npy)を回しておく
使うのは、モデルの確率(1着・3着内)・後押し2つ・狙い目の点数と、材料から出した推定の売れ方だけ。どれも、その年を除いて作る。1レース1点で、点の高いレースから選ぶ。
決まり(結果を見る前に決めた): 2022〜2024年で 100%以上・どの年も90%以上・大きい払戻3つを除いて100%以上・300点以上 → 2025・2026年でも合計100%以上・どちらも90%以上。
最後に、後押し・狙い目の点数を推定人気の近い馬どうしで入れ替えて、同じ手順を偶然に通る数を見る。結果は README「オッズを使わない選び方」"""
import os, pickle, sys, time
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", ".."); BASE = os.environ["BASE"]
sys.path[:0] = [os.path.join(HERE, ".."), R]; os.chdir(R)
B=pickle.load(open(os.path.join(BASE,'preodds_base.pkl'),'rb')); PRED=os.path.join(BASE,'noodds_pred.npz')


def build():
    """1着・3着内の確率と推定の売れ方。その年を除いて学ぶ。材料にそのレースのオッズ・人気は無い(3コアで11分)"""
    import lightgbm as lgb, train_model as T, keiba_model as M
    rows=pickle.load(open(T.CACHE,'rb'))[1]
    G=np.repeat(np.arange(len(B['sizes'])),B['sizes']); at={(B['rid'][g],int(u)):i for i,(g,u) in enumerate(zip(G,B['u']))}
    rs=[None]*len(G)
    for r in rows:
        i=at.get((r['rid'],r['u']))
        if i is not None: rs[i]=r
    assert all(r is not None for r in rs); feats=sorted({k for r in rs for k in r['f']}); bad=[k for k in feats if 'odds' in k or 'ninki' in k]
    X=np.empty((len(rs),len(feats)),np.float32)
    for i,r in enumerate(rs): X[i]=[M._num(r['f'].get(k)) for k in feats]
    assert not bad; y3=np.array([r['y'] for r in rs]); fe=feats
    sz=B['sizes']; G=np.repeat(np.arange(len(sz)),sz); yr=np.array([d[:4] for d in B['date']])[G]; win=np.array([int(u==B['order'][g][0]) for g,u in zip(G,B['u'])]); inv=1/B['odds']; tgt=np.log(inv/np.bincount(G,inv)[G]*sz[G]); cat=[fe.index(k) for k in ('venue','style') if k in fe]
    base={"min_data_in_leaf":80,"feature_fraction":.7,"bagging_fraction":.8,"bagging_freq":1,"lambda_l2":5.0,"verbose":-1,"num_threads":3,"seed":1}
    P={'pw':(dict(base,objective='binary',learning_rate=.04,num_leaves=31),win),'p3':(dict(base,objective='binary',learning_rate=.04,num_leaves=31),y3),'est':(dict(base,objective='regression',learning_rate=.08,num_leaves=63),tgt)}
    t=time.time(); out={}
    for k,(p,yy) in P.items():
        tr=np.where(yr!='2026')[0]; c=int(len(tr)*.9); a,b=tr[:c],tr[c:]
        n=int(lgb.train(p,lgb.Dataset(X[a],yy[a],categorical_feature=cat),2000,valid_sets=[lgb.Dataset(X[b],yy[b],categorical_feature=cat)],callbacks=[lgb.early_stopping(60,verbose=False)]).best_iteration*1.1)
        o=np.zeros(len(yy))
        for Y in ('2022','2023','2024','2025','2026'): te=yr==Y; o[te]=lgb.train(p,lgb.Dataset(X[~te],yy[~te],categorical_feature=cat),n).predict(X[te])
        out[k]=o; np.savez(PRED,**out); print(k,n,round(time.time()-t),flush=True)


if not os.path.exists(PRED): build()
z=np.load(PRED); SZ=B['sizes']; ST=np.r_[0,np.cumsum(SZ)[:-1]]; G=np.repeat(np.arange(len(SZ)),SZ); YR=np.array([int(d[:4]) for d in B['date']]); U=B['u']; N=len(SZ)
nr=np.load(os.path.join(BASE,'nr.npy')); pw=z['pw']/np.bincount(G,z['pw'])[G]; p3=z['p3']; es=np.exp(z['est']); es/=np.bincount(G,es)[G]
def lse(v,wt): return np.log(np.bincount(G,wt*np.exp(v))[G])
def shuf(seed):
    # 点数(後押し・狙い目)を、同じ年・推定人気の近い馬どうしで入れ替える(= 点数に意味が無いとして)
    if seed is None: return B['w'],B['q'],nr
    rg=np.random.default_rng(seed); o=np.lexsort((es,YR[G])); p=np.arange(len(o))
    for a in range(0,len(o),200): i=o[a:a+200]; p[i]=rg.permutation(i)
    return B['w'][p],B['q'][p],nr[p]
FR=(1,.3,.1,.05); TK=(3,5,8)
def cand(w,q,n_):
    """形ごとに [レース, 点の高さ, 馬(1〜3頭)] を、1レース1点で作る。-> {名前: (券種, 点, 馬番の組)}"""
    V={'後押し(1着)':w,'後押し(2頭)':q,'狙い目':n_,'後押し+狙い目':(w/w.std()+n_/n_.std())*w.std()}; out={}
    VN={}
    for k,v in V.items(): VN[k]=v; VN[k+'・ほかの馬とくらべて']=v-lse(v,es)      # ほかの馬が買われすぎなほど高くなる = 期待値の見込み
    rk=np.zeros(len(G),int)
    for g in range(N): a=slice(ST[g],ST[g]+SZ[g]); rk[a][np.argsort(-p3[a],kind='stable')]=np.arange(SZ[g])
    for k,v in VN.items():
        for t in TK:
            sc=np.full(N,-9.); H=np.zeros((N,3),int); sax=np.full(N,-9.); X=np.zeros((N,2),int)
            for g in range(N):
                a=ST[g]; i=np.where(rk[a:a+SZ[g]]<t)[0]; j=i[np.argsort(-v[a+i],kind='stable')]; H[g]=a+j[:3]; ax=a+i[np.argmin(rk[a+i])]; x=[a+m for m in j if a+m!=ax][0]; X[g]=(ax,x); sax[g]=v[x]+v[ax]
            v1=v[H[:,0]]; v2=v1+v[H[:,1]]; v3=v2+v[H[:,2]]; nm=f'{k}/モデル上位{t}頭'
            out[nm+'の1番']=(('単勝','複勝'),v1,H[:,:1]); out[nm+'の1・2番']=(('馬連','ワイド'),v2,H[:,:2])
            if t>3: out[nm+'の1〜3番']=(('3連複',),v3,H)
            out[nm+'の1番と◎']=(('馬連','ワイド'),sax,X)
    # モデルだけ(後押しも使わない)
    o3=np.zeros((N,3),int); ow=np.zeros((N,3),int)
    for g in range(N): a=slice(ST[g],ST[g]+SZ[g]); o3[g]=ST[g]+np.argsort(-p3[a],kind='stable')[:3]; ow[g]=ST[g]+np.argsort(-pw[a],kind='stable')[:3]
    out['モデルだけ/3着内の確率']=(('複勝','ワイド','馬連','3連複'),p3[o3[:,0]],o3); out['モデルだけ/◎と○の差']=(('複勝','ワイド','馬連','3連複'),p3[o3[:,0]]-p3[o3[:,1]],o3); out['モデルだけ/1着の確率']=(('単勝','馬連','3連複'),pw[ow[:,0]],ow)
    gp=p3*1; out['モデルだけ/推定の人気より確率が高い']=(('単勝','複勝'),*(lambda e:(np.maximum.reduceat(e,ST),(ST+np.array([np.argmax(e[a:a+n]) for a,n in zip(ST,SZ)]))[:,None]))(np.where(es>=.04,np.log(pw/es),-9)))
    return out
NH={'単勝':1,'複勝':1,'馬連':2,'ワイド':2,'3連複':3}
def table(seed=None):
    R=[]
    for nm,(tks,sc,H) in cand(*shuf(seed)).items():
        for tk in tks:
            h=H[:,:NH[tk]]; pay=np.array([(B['pay'][g].get(tk) or {}).get('-'.join(map(str,sorted(U[h[g]].tolist()))),0) if B['pay'][g].get(tk) else np.nan for g in range(N)],float)
            for f in FR:
                m=(sc>=np.quantile(sc,1-f))&np.isfinite(pay); p,y=pay[m],YR[m]; ys=[p[y==k].mean() if (y==k).any() else 0 for k in range(2022,2027)]; a,b=p[y<=2024],p[y>=2025]
                x=lambda v:(v.sum()-np.sort(v)[-3:].sum())/max(len(v),1)
                R.append(dict(nm=nm,tk=tk,f=f,n=len(p),hit=(p>0).mean(),all=p.mean(),x3=x(p),a=a.mean(),b=b.mean(),ys=ys,s1=a.mean()>=100 and min(ys[:3])>=90 and x(a)>=100 and len(a)>=300,s2=b.mean()>=100 and min(ys[3:])>=90,ok=p.mean()>=100 and min(ys)>=90 and x(p)>=100 and len(p)>=300))
    return R
if __name__=='__main__':
    t=time.time(); R=table(); sh=lambda r:print(f"{r['nm']:42s} {r['tk']:3s} 上{r['f']:4.0%} {r['n']:5d}点 的中{r['hit']:5.1%} {r['all']:5.1f}% 大3除{r['x3']:5.1f} | 22-24 {r['a']:5.1f} 25-26 {r['b']:5.1f} | {' '.join('%3.0f'%v for v in r['ys'])}")
    print('形',len(R),'前半を通る',sum(r['s1'] for r in R),'後半も',sum(r['s1'] and r['s2'] for r in R),'5年の決まりも',sum(r['s1'] and r['s2'] and r['ok'] for r in R))
    print('■ 前半(2022-24)を通った形'); [sh(r) for r in sorted(R,key=lambda r:-r['a']) if r['s1']]
    print('■ 5年の合計が高い順(300点以上)'); [sh(r) for r in sorted([r for r in R if r['n']>=300],key=lambda r:-r['all'])[:15]]
    print('■ 券種ごとの、全部のレースで買ったとき・上10%の平均')
    for tk in NH: print(tk,*[f"上{f:.0%} {np.mean([r['all'] for r in R if r['tk']==tk and r['f']==f]):.0f}%(いちばん良い {max(r['all'] for r in R if r['tk']==tk and r['f']==f):.0f})" for f in FR])
    print('■ モデルだけ'); [sh(r) for r in R if r['nm'].startswith('モデルだけ')]
    with Pool(3) as P:
        for i,Q in enumerate(P.map(table,range(6))): print('入れ替え',i,'前半を通る',sum(r['s1'] for r in Q),'後半も',sum(r['s1'] and r['s2'] for r in Q),'5年の決まりも',sum(r['s1'] and r['s2'] and r['ok'] for r in Q),'いちばん良い5年(300点以上)',round(max(r['all'] for r in Q if r['n']>=300)))
    print(round(time.time()-t),'秒')

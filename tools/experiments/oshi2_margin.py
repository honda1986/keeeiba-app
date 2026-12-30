"""後押しの買い目を、直前にオッズが動いても替わりにくい決め方にできるか(中央 2022〜2026年。払戻は確定。馬連とワイドの2点。2026-12-30)
  KEIBA_CACHE=/path/to/cache.pkl BASE=/path/to/dir python tools/experiments/oshi2_margin.py [回数]   … 決め方をくらべる(先に oshi2_preodds.py を回して preodds_base.pkl を作る)
  KEIBA_CACHE=/path/to/cache.pkl BASE=/path/to/dir python tools/experiments/oshi2_margin.py fav       … 1番人気のオッズの下限だけを、前の年までの式でも
発走前に見えるオッズ(oshi2_preodds.py と同じまね方)で選んで、今の決め方と同じずれどうしでくらべる。「確定で選ばれる見込み」は、見えているオッズから
確定までの動きを60回まねて、その組が確定オッズで選ばれる割合。差の幅はレースを引き直した 5〜95%。結果は README「オッズが動いても替わりにくい決め方」"""
import glob, json, os, pickle, sys, time
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", ".."); BASE = os.environ["BASE"]
sys.path[:0] = [os.path.join(HERE, ".."), R]; os.chdir(R)
import keiba as K
from multiprocessing import Pool
B=pickle.load(open(os.path.join(BASE, 'preodds_base.pkl'), 'rb')); SZ=B['sizes']; ST=np.r_[0,np.cumsum(SZ)[:-1]]; YR=np.array([int(d[:4]) for d in B['date']]); O=B['odds']; W=B['w']; Q=B['q']; U=B['u']
m20=O<=20; FC=np.quantile(W[m20],.2); QC={k:np.quantile(Q[m20],1-k/100) for k in (3,4,5,7,10)}
BIN=np.log([1.5,2,2.5,3,4,5,7,10,14,20,30,50,80,150]); NB=len(BIN)+1
def tab(a,b):
    P,F=[],[]
    for f in sorted(glob.glob('keiba/days/2026*.json')):
        d=os.path.basename(f)[:8]
        if not a<=d<=b: continue
        for rid,rc in json.load(open(f))['races'].items():
            fo={int(k):v for k,v in ((rc.get('result') or {}).get('odds') or {}).items() if v and v>1}
            if K.center_of(rid)!='jra' or len(fo)<5 or not rc.get('odds_at') or not rc.get('start'): continue
            s=int(rc['start'][:2])*60+int(rc['start'][3:]); t=rc['odds_at'][11:16]
            if s-int(t[:2])*60-int(t[3:])>15 or rc['odds_at'][:10].replace('-','')!=d: continue
            for h in rc['horses']:
                if h.get('odds') and h['odds']>1 and h['umaban'] in fo: P.append(h['odds']); F.append(fo[h['umaban']])
    P,F=np.log(P),np.log(F); g=lambda key,v:[v[key==k] if (key==k).sum()>=15 else v[np.abs(key-k)<=2] for k in range(NB)]
    return g(np.digitize(F,BIN),P-F),g(np.digitize(P,BIN),F-P)      # 確定→発走前(まね用)、発走前→確定(見込み用)
# x になりうる馬がいるレースだけ
RC=[g for g in range(len(SZ)) if (Q[ST[g]:ST[g]+SZ[g]]>=QC[10]).any()]
def draw(rg,T,key,size=None):
    k=np.digitize(key,BIN); d=np.zeros(k.shape)
    for j,t in enumerate(T):
        m=k==j
        if m.any(): d[m]=t[rg.integers(0,len(t),m.sum())]
    return d
KD=60
def run(a):
    T,TF,seed,mode=a; rg=np.random.default_rng(seed); po=O if mode=='確定' else np.maximum(np.round(O*np.exp(draw(rg,T,np.log(O))),1),1.1); rec=[]
    for g in RC:
        a0,n=ST[g],SZ[g]; o=po[a0:a0+n]; w=W[a0:a0+n]; q=Q[a0:a0+n]; r=np.lexsort((U[a0:a0+n],o)); i1,i2,i3=r[0],r[1],r[2]
        if min(w[i1],w[i2],w[i3])>FC: continue
        pay=B['pay'][g]; um,wi=pay.get('馬連') or {},pay.get('ワイド') or {}; us=U[a0:a0+n]
        val=lambda x,m:(lambda k:(um.get(k,0),wi.get(k,0)))('-'.join(map(str,sorted((int(us[x]),int(us[m]))))))
        pr=None
        if mode!='確定' and (q>=QC[5]).any():      # 見えているオッズから、確定で選ばれる見込みを組ごとに
            f=o*np.exp(draw(rg,TF,np.log(np.tile(o,(KD,1))))); rr=np.argsort(f,axis=1)[:,:3]; pr={}
            for k in range(KD):
                j1=rr[k,0]
                if w[j1]>FC or f[k,j1]<=2: continue
                for x in np.where((q>=QC[5])&(f[k]<=20))[0]:
                    if x!=j1: m=rr[k,1] if x!=rr[k,1] else rr[k,2]; pr[x,m]=pr.get((x,m),0)+1/KD
            for (x,m),p in pr.items():
                if p>=.2: rec.append((g,YR[g],1,p,0,0,0,0,0,0,0,*val(x,m),0,0))
        for x in np.where((q>=QC[10])&(o<=60))[0]:
            if x==i1: continue
            z=[v for v in r[:4] if v!=x]; m,m2=z[1],z[2]
            rec.append((g,YR[g],0,0,q[x],o[x],w[i1],w[i2],o[i1],o[i2]/o[i1],o[m2]/o[m],*val(x,m),*val(x,m2)))
    return np.array(rec,float)
C=dict(g=0,y=1,kind=2,p=3,q=4,o=5,w1=6,w2=7,f=8,r12=9,r23=10,um=11,wi=12,um2=13,wi2=14)
def rules():
    c=lambda A,k:A[:,C[k]]; R={}
    def rule(cap=20,fm=2.0,qk=5,amb=None,both=False,clear=None,mc=None,m2=None):
        def f(A):
            s=(c(A,'kind')==0)&(c(A,'q')>=QC[qk])&(c(A,'o')<=cap)&(c(A,'w1')<=FC)&(c(A,'f')>fm)
            if amb: s&=(c(A,'r12')>=amb)|(c(A,'w2')<=FC)       # 1番人気が替わりそうなら2頭とも弱い
            if clear: s&=c(A,'r12')>=clear                       # 1番人気がはっきりしている
            if mc: s&=c(A,'r23')>=mc                            # 相手がはっきりしている
            P=A[s][:,[0,1,11,12]]
            if m2: e=s&(c(A,'r23')<m2); P=np.r_[P,A[e][:,[0,1,13,14]]]   # 相手が替わりそうなら次の人気も買う
            return P
        return f
    R['今の決め方']=rule()
    for v in (12,15,17,25,30,50): R[f'xは{v}倍以下']=rule(cap=v)
    for v in (2.2,2.5): R[f'1番人気は{v}倍より上']=rule(fm=v)
    for v in (3,4,7,10): R[f'後押しは上{v}%']=rule(qk=v)
    for v in (1.1,1.2,1.3): R[f'1・2番人気が{v}倍以内の差なら2頭とも弱い']=rule(amb=v); R[f'1・2番人気が{v}倍以内の差なら買わない']=rule(clear=v); R[f'相手の次の人気が{v}倍以内なら買わない']=rule(mc=v); R[f'相手の次の人気が{v}倍以内なら両方買う']=rule(m2=v)
    for cap in (15,17,25):
        for a in (1.1,1.2): R[f'xは{cap}倍以下・{a}倍以内なら2頭とも弱い']=rule(cap=cap,amb=a); R[f'xは{cap}倍以下・{a}倍以内なら両方の相手']=rule(cap=cap,m2=a)
    for a in (1.1,1.2): R[f'{a}倍以内なら2頭とも弱い・両方の相手']=rule(amb=a,m2=a)
    for p in (.2,.3,.4,.5,.6,.7,.8): R[f'確定で選ばれる見込み{p:.0%}以上']=(lambda p:lambda A:A[(A[:,2]==1)&(A[:,3]>=p-1e-9)][:,[0,1,11,12]])(p)
    return R
def stat(Ps):
    t=lambda P:(P[:,2]+P[:,3])/2; f=lambda s:np.mean([t(P)[s(P)].mean() for P in Ps]); ys=[f(lambda P:P[:,1]==y) for y in range(2022,2027)]
    x3=np.mean([(lambda a:(a.sum()-np.sort(a)[-3:].sum())/len(a))(np.r_[P[:,2],P[:,3]]) for P in Ps]); return dict(n=np.mean([len(P) for P in Ps]),um=np.mean([P[:,2].mean() for P in Ps]),wi=np.mean([P[:,3].mean() for P in Ps]),all=f(lambda P:P[:,0]>=0),a=f(lambda P:P[:,1]<=2024),b=f(lambda P:P[:,1]>=2025),ys=ys,x3=x3,hit=np.mean([(P[:,3]>0).mean() for P in Ps]))
def prior():
    """前の年までだけで作った後押しの点数(2023〜2026年)と、その年に使えた境目(1分半)"""
    import train_model as T, train_push as TP
    races=T.load_races(); rows=pickle.load(open(T.CACHE,'rb'))[1]
    D=TP.build(rows,races,log=lambda *a:None); del rows,races
    h,p,Z=D['H'],D['P'],D['Z']; ZP=Z[p['ia']]+Z[p['ib']]; kb=D['BP'].shape[1]; w=np.zeros(len(Z)); q=np.zeros(len(Z)); yr=np.array(D['year']); cut={}; m20=h['odds']<=20
    for y in ('2023','2024','2025','2026'):
        te,tr,tp=D['hyear']==y,D['hyear']<y,D['pyear']<y; bw=TP.fit_win(D['BW'][tr],Z[tr],h['win'][tr],D['sizes'][yr<y]); bp=TP.fit_pair(D['BP'][tp],ZP[tp],p['y'][tp],full=True)[kb:]
        w[te]=Z[te]@bw; q[te]=Z[te]@bp; m=tr&m20; cut[int(y)]=(float(np.quantile(Z[m]@bw,.2)),float(np.quantile(Z[m]@bp,.95)))
    pickle.dump(dict(w=w,q=q,cut=cut),open(os.path.join(BASE,'preodds_prior.pkl'),'wb'))


def setp():
    global W, Q, FC, QC, RC; G = np.repeat(np.arange(len(SZ)), SZ); y = YR[G]; PR = pickle.load(open(os.path.join(BASE, 'preodds_prior.pkl'), 'rb'))
    # 境目を引いて、どの年も同じ境目(0)で切れるようにする
    c=np.array([PR['cut'].get(k,(9,9)) for k in range(2022,2027)]); W=PR['w']-c[y-2022,0]; Q=PR['q']-c[y-2022,1]; W[y==2022]=9; Q[y==2022]=-9; FC=0.; QC={k:0. for k in QC}; RC=[g for g in range(len(SZ)) if (Q[ST[g]:ST[g]+SZ[g]]>=0).any()]
def job(a):
    p,T,s=a
    if p: setp()
    r=run((T,T,s,'前' if T else '確定')); return r[r[:,2]==0]
def show_fav(nm,S,p):
    qc=0. if p else QC[5]; fc=0. if p else FC; ys=range(2023 if p else 2022,2027); print('■',nm)
    base=None; rg=np.random.default_rng(0)
    for th in TH:
        Ps=[A[(A[:,4]>=qc)&(A[:,5]<=20)&(A[:,6]<=fc)&(A[:,8]>th)][:,[0,1,11,12]] for A in S]; t=lambda P:(P[:,2]+P[:,3])/2; n=np.mean([len(P) for P in Ps]); al=np.mean([t(P).mean() for P in Ps]); yy=[np.mean([t(P)[P[:,1]==k].mean() for P in Ps]) for k in ys]
        g=np.mean([np.bincount(P[:,0].astype(int),t(P)-100,len(SZ)) for P in Ps],0); c=np.mean([np.bincount(P[:,0].astype(int),minlength=len(SZ)) for P in Ps],0)
        if base is None: base=(g,c)
        u=np.where(base[1]>0)[0]; D=[(lambda i:g[i].sum()/max(c[i].sum(),1e-9)-base[0][i].sum()/base[1][i].sum())(u[rg.integers(0,len(u),len(u))]) for _ in range(500)]
        x=np.mean([(lambda a:(a.sum()-np.sort(a)[-3:].sum())/len(a))(np.r_[P[:,2],P[:,3]]) for P in Ps])
        print(f"  1番人気 {th}倍より上 {n:5.0f}頭 馬連{np.mean([P[:,2].mean() for P in Ps]):4.0f} ワイド{np.mean([P[:,3].mean() for P in Ps]):4.0f} 2点{al:6.1f}% 大3除{x:4.0f} | {' '.join('%4.0f'%v for v in yy)} | 2.0との差{al-100-base[0].sum()/base[1].sum():+5.1f}({np.quantile(D,.05):+.0f}〜{np.quantile(D,.95):+.0f}) もうけ{g.sum()*2:+.0f}円")

TH = (2.0, 2.2, 2.5, 2.8, 3.0, 3.5)
if __name__=='__main__' and sys.argv[1:2]==['fav']:
    if not os.path.exists(os.path.join(BASE,'preodds_prior.pkl')): prior()
    T=tab('20261226','20261227')[0]; T2=tab('20261129','20261220')[0]; 
    with Pool(3,maxtasksperchild=None) as P: a=P.map(job,[(0,T,s) for s in range(30)]); c=[job((0,None,0))]
    with Pool(3) as P: b=P.map(job,[(1,T,s) for s in range(30)]); d=P.map(job,[(1,T2,s) for s in range(30)]); e=P.map(job,[(1,None,0)])
    show_fav('その年を除く式・確定オッズ',c,0); show_fav('その年を除く式・JRA公式のずれ',a,0); show_fav('前の年までの式・確定オッズ',e,1); show_fav('前の年までの式・JRA公式のずれ',b,1); show_fav('前の年までの式・前の取り方のずれ',d,1)
elif __name__=='__main__':
    t0=time.time(); RU=rules(); A=run((None,None,0,'確定')); NS=int(sys.argv[1]) if len(sys.argv)>1 else 20
    show=lambda k,s,d='':print(f"{k:30s} {s['n']:5.0f}頭 馬連{s['um']:4.0f} ワイド{s['wi']:4.0f} 2点{s['all']:6.1f}% | 22-24年{s['a']:6.1f} 25-26年{s['b']:6.1f} | {' '.join('%4.0f'%v for v in s['ys'])} 大3除{s['x3']:4.0f} 的中{s['hit']:.0%}{d}")
    print('■ 確定オッズ'); 
    for k in RU:
        if '見込み' not in k: show(k,stat([RU[k](A)]))
    for nm,a,b in (('JRA公式のずれ(12/26-27)','20261226','20261227'),('前の取り方のずれ(11/29-12/20)','20261129','20261220')):
        T,TF=tab(a,b)
        with Pool(3) as P: S=P.map(run,[(T,TF,s,'前') for s in range(NS)])
        print('■',nm); base=[RU['今の決め方'](x) for x in S]; rg=np.random.default_rng(0); res={}
        gb=[np.bincount(p[:,0].astype(int),(p[:,2]+p[:,3])/2-100,len(SZ)) for p in base]; gb=np.mean(gb,0); nb=np.mean([np.bincount(p[:,0].astype(int),minlength=len(SZ)) for p in base],0)
        for k in RU:
            Ps=[RU[k](x) for x in S]; s=stat(Ps); gm=np.mean([np.bincount(p[:,0].astype(int),(p[:,2]+p[:,3])/2-100,len(SZ)) for p in Ps],0); nm_=np.mean([np.bincount(p[:,0].astype(int),minlength=len(SZ)) for p in Ps],0)
            use=np.where((nb>0)|(nm_>0))[0]; D=[]
            for _ in range(400): i=use[rg.integers(0,len(use),len(use))]; D.append(gm[i].sum()/nm_[i].sum()-gb[i].sum()/nb[i].sum())
            show(k,s,f" 今との差{s['all']-(gb.sum()/nb.sum()+100):+5.1f}({np.quantile(D,.05):+.0f}〜{np.quantile(D,.95):+.0f}) もうけ{gm.sum()*2:+7.0f}円")
    print(round(time.time()-t0),'秒')

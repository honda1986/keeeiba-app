"""展開のセット確率(scenario.py)の中身を見る(2026-12-27)
  python tools/experiments/scenario_look.py DIR style [形]   # 2頭とも3着内に来た組の数 ÷ その形の見込み(脚質の組み合わせごと)
  python tools/experiments/scenario_look.py DIR lead         # 逃げる馬・ペースの当たり方
  python tools/experiments/scenario_look.py DIR pay          # 8番人気までの2頭の組を全部買ったときの回収率(脚質の組み合わせごと)
  馬場の傾向(scenario.py bias DIR のあと):
  python tools/experiments/scenario_look.py DIR corner DS    # 実際の4角の位置で測った前残りが、次のレースに続くか
  python tools/experiments/scenario_look.py DIR waku         # 枠の傾向(内が来ている・外が来ている)が続くか
  python tools/experiments/scenario_look.py DIR pairs        # 傾向ごとの、脚質の組み合わせの来方と回収率(corner のあと)
  python tools/experiments/scenario_look.py DIR picks        # 後押しの馬・狙い目の馬を、枠の傾向に合うかで分ける"""
import glob, gzip, json, os, pickle, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scenario as E
S = sys.argv[1]


def style():
    form=sys.argv[3] if len(sys.argv)>3 else 'base'; D=E.load(S); d=D['date']; nm=['逃げ','先行','差し','追込']; O=np.zeros((4,4,3)); X=np.zeros((4,4,3)); V=np.zeros((4,4,3))
    for h in range(6):
        te=np.flatnonzero((d>=E.HALF[h])&(d<E.HALF[h+1])); P=pickle.load(open(f'{S}/r_{form}_{h}.pkl','rb'))['p']
        for i,g in enumerate(te):
            n=D['M'][g].sum(); T=E.TC.trio_idx(n); p=P[i]; pr=np.zeros((n,n)); sy=D['SY'][g,:n]; t=set(D['I'][g]); c=int(min((sy==0).sum(),3)); c=0 if c==0 else 1 if c<3 else 2
            for a,b in ((0,1),(0,2),(1,2)): np.add.at(pr,(T[a],T[b]),p)
            for a,b in zip(*np.triu_indices(n,1)):
                if sy[a]<0 or sy[b]<0: continue
                u,v=sorted((sy[a],sy[b])); O[u,v,c]+=a in t and b in t; X[u,v,c]+=pr[a,b]; V[u,v,c]+=pr[a,b]*(1-pr[a,b])
    print(form,'組: 実際/見込み(±ぶれ)   逃げ馬0頭 / 1〜2頭 / 3頭以上')
    for u in range(4):
        for v in range(u,4):
            o,x,s=O[u,v].sum(),X[u,v].sum(),V[u,v].sum()**.5; print(f'{nm[u]}-{nm[v]} {o:.0f}/{x:.0f} = {o/x:.3f}±{s/x:.3f}  ',' '.join('%.2f±%.2f'%(O[u,v,c]/X[u,v,c],V[u,v,c]**.5/X[u,v,c]) if X[u,v,c]>20 else '-' for c in range(3)))


def lead():
    D=E.load(S); d=D['date']; a=[];b=[];pc=[];pp=[];ll=[];rk=[]
    for h in range(6):
        te=np.flatnonzero((d>=E.HALF[h])&(d<E.HALF[h+1])); v=pickle.load(open(f'{S}/r_scen_{h}.pkl','rb'))['v']; pl=v['pl']; L=D['L'][te]; k=L>=0; r=np.arange(len(te)); a+=list(pl.argmax(1)[k]==L[k]); b+=list(pl.max(1)[k]); rk+=list((np.argsort(-pl,1)[:,:3]==L[:,None]).any(1)[k]); q=D['PC'][te]; k=q>=0; pc+=list(v['pace'].argmax(1)[k]==q[k]); pp+=list(v['pace'][k]); ll+=list(q[k])
    a,b=np.array(a),np.array(b); print('逃げ馬: 1番手予想の的中 %.1f%% (見込み %.1f%%)・上位3頭に入る %.1f%%'%(100*a.mean(),100*b.mean(),100*np.mean(rk)))
    for lo,hi in ((0,.2),(.2,.3),(.3,.45),(.45,1)): k=(b>=lo)&(b<hi); print('  見込み %d〜%d%%: %dR 実際 %.1f%%'%(lo*100,hi*100,k.sum(),100*a[k].mean()))
    pp=np.array(pp); ll=np.array(ll); print('ペース: 当たり %.1f%%(3つから。いちばん多いものを毎回言うと %.1f%%)'%(100*np.mean(pc),100*np.bincount(ll).max()/len(ll)))
    for q,n in enumerate(('ハイ','平均','スロー')): k=pp[:,q]>=.45; print('  %s が45%%以上の見込み: %dR 実際 %.1f%%'%(n,k.sum(),100*(ll[k]==q).mean()))
    th=v['th']; nm=['前に行く度','逃げ','差し','追込','外枠','逃げた馬']; print('1着・3着の重み(ハイ/平均/スロー)'); [print('  ',n,(th[0,8+i::6]).round(2),(th[2,8+i::6]).round(2)) for i,n in enumerate(nm)]


def pay_():
    D=E.load(S); pay=pickle.load(open(S+'/pay.pkl','rb')); d=D['date']; nm=['逃げ','先行','差し','追込']; A={}
    for g in range(len(d)):
        n=D['M'][g].sum(); od=np.argsort(D['O'][g,:n],kind='stable')[:8]; w,u=pay[g].get('ワイド') or {},pay[g].get('馬連') or {}
        if not w or not u: continue
        for i in range(len(od)):
            for j in range(i+1,len(od)):
                a,b=od[i],od[j]; s=(D['SY'][g,a],D['SY'][g,b])
                if min(s)<0: continue
                k='-'.join(map(str,sorted((int(D['U'][g,a]),int(D['U'][g,b]))))); v=(w.get(k,0),u.get(k,0)); z=A.setdefault(tuple(sorted(s)),[[0]*5,[0]*5,[0]*5]); y=0 if d[g]<'20240101' else 1 if d[g]<'20250701' else 2
                for q,x in enumerate((1,v[0]>0,v[0],v[1]>0,v[1])): z[y][q]+=x
    print('8番人気までの組 | ワイド回収率 2022-23 / 24-25前 / 25後-26 / 全部 | 馬連 同じ')
    T=[sum(z[y][q] for z in A.values() for y in range(3)) for q in range(5)]; print('全部の組 ワイド %.1f 馬連 %.1f'%(T[2]/T[0],T[4]/T[0]))
    for k,z in sorted(A.items()):
        f=lambda q:' '.join('%.0f'%(z[y][q]/max(z[y][0],1)) for y in range(3))+' / %.1f'%(sum(z[y][q] for y in range(3))/sum(z[y][0] for y in range(3))); print(nm[k[0]]+'-'+nm[k[1]],sum(z[y][0] for y in range(3)),'組 |',f(2),'|',f(4))
    x2=json.load(open(E.ROOT + '/keiba/oshi_past.json'))['x2']; at={r:g for g,r in enumerate(D['rid'])}; B={}
    for rid,ps in x2.items():
        g=at.get(rid)
        if g is None: continue
        n=D['M'][g].sum(); pos={int(u):i for i,u in enumerate(D['U'][g,:n])}
        for p in ps:
            if p[0] in pos and p[1] in pos:
                s=(D['SY'][g,pos[p[0]]],D['SY'][g,pos[p[1]]])
                if min(s)<0: continue
                c='前と前' if max(s)<2 else '後ろと後ろ' if min(s)>=2 else '前と後ろ'; k='-'.join(map(str,sorted(p[:2]))); z=B.setdefault(c,[0]*5); w,u=(pay[g].get('ワイド') or {}).get(k,0),(pay[g].get('馬連') or {}).get(k,0)
                for q,x in enumerate((1,w>0,w,u>0,u)): z[q]+=x
    print('後押しの買い目(軸と2番人気)'); [print(' ',c,z[0],'組 ワイド 的中%.1f%% 回収%.0f%% / 馬連 的中%.1f%% 回収%.0f%%'%(100*z[1]/z[0],z[2]/z[0],100*z[3]/z[0],z[4]/z[0])) for c,z in B.items()]


def corner():
    D=E.load(S); at={r:g for g,r in enumerate(D['rid'])}; _,res=pickle.load(open(sys.argv[3],'rb')); by=defaultdict(list)
    for rid,m in res.items():
        if rid in at: by[m['d'],m['venue'],m['surface'],m['dist']].append((at[rid],m['result']['order']))
    seen={}
    for f in sorted(glob.glob(E.ROOT+'/keiba/past/*.json.gz')):
        for rid,hs in json.load(gzip.open(f,'rt',encoding='utf-8')).items():
            for runs in hs.values():
                for r in runs:
                    if r.get('pass') and r.get('rank') and r['rank']<=3 and r.get('umaban') and (r.get('n') or 0)>5: seen[r['date'].replace('-',''),r['venue'],r['surface'],r['dist'],r.get('race_name'),r['n'],r['umaban']]=(r['rank'],(r['pass'][-1]-1)/(r['n']-1))
    grp=defaultdict(dict)
    for k,v in seen.items(): grp[k[:6]][k[6]]=v
    A=np.full(len(at),np.nan)
    for k,hs in grp.items():
        for g,o in by.get(k[:4],()):
            if len(hs)>=2 and all(v[0]<=len(o) and o[v[0]-1]==u for u,v in hs.items()): A[g]=np.mean([v[1] for v in hs.values()])
    ck=np.array([str(r)[4:6] for r in D['rid']]); print('位置が分かるレース %.1f%%'%(100*np.isfinite(A).mean()))
    key=np.array([f"{c}{int(s)}{round(float(x),2)}" for c,s,x in zip(ck,D['G'][:,4],D['G'][:,5])]); R=np.full(len(A),np.nan)
    for c in np.unique(key):
        k=(key==c)&np.isfinite(A)
        if k.sum()>=15: R[k]=A[k]-A[k].mean()                          # 競馬場・芝ダ・距離ごとの普通との差
    grp=defaultdict(list)
    for g in range(len(R)): grp[D['date'][g],ck[g],D['G'][g,4]].append((str(D['rid'][g])[-2:],g))
    T,H,NB=np.zeros(len(R)),np.zeros(len(R)),np.zeros(len(R),int)
    for xs in grp.values():
        gs=[g for _,g in sorted(xs)]
        for i,g in enumerate(gs):
            a=[-R[x] for x in gs[:i] if np.isfinite(R[x])]; b=[-R[x] for x in gs if x!=g and np.isfinite(R[x])]; T[g]=np.sum(a)/(len(a)+3); H[g]=np.sum(b)/(len(b)+3); NB[g]=len(a)
    k=(NB>=2)&np.isfinite(R); c=lambda a,b:np.corrcoef(a,b)[0,1]
    print('前残りの強さ → 次のレース: 実際の前残りとの相関 先のレース %.3f・ほかの全レース %.3f / オッズを差し引いた「ふだん前に行く馬の来方」との相関 %.3f・%.3f (n=%d)'%(c(T[k],-R[k]),c(H[k],-R[k]),c(T[k],D['BV'][k,0]),c(H[k],D['BV'][k,0]),k.sum()))
    for nm,j in (('芝',0),('ダ',1)): q=k&(D['G'][:,4]==j); print(' ',nm,'%.3f %.3f / %.3f %.3f'%(c(T[q],-R[q]),c(H[q],-R[q]),c(T[q],D['BV'][q,0]),c(H[q],D['BV'][q,0])))
    z=dict(np.load(S+'/bias.npz')); z['BA']=T; z['BAH']=H; z['NA']=NB; np.savez(S+'/bias.npz',**z)
    q=np.quantile(T[k],(1/3,2/3)); lab=np.where(T<=q[0],0,np.where(T<=q[1],1,2)); print('前残りの3つのクラスでの、このレースの3着内の馬の4角位置(普通との差。−ほど前)',[round(float(R[k&(lab==i)].mean()),3) for i in range(3)])


def waku():
    D=E.load(S); y=np.array([x[:4] for x in D['date']]); V=D['BV'][:,1]; c=lambda a,b:np.corrcoef(a,b)[0,1]
    print('枠の傾向 → このレースの(オッズを差し引いた)外枠の来方 との相関'); 
    for n,x,k in (('先のレース2つ以上',D['BT'][:,1],D['NB']>=2),('前の開催日',D['BP'][:,1],D['BP'][:,1]!=0),('両方の合計',D['BT'][:,1]+D['BP'][:,1],D['NB']>=2)):
        print(' ',n,'全部 %.3f±%.3f'%(c(x[k],V[k]),k.sum()**-.5),{str(q):round(c(x[k&(y==q)],V[k&(y==q)]),3) for q in np.unique(y)},'芝 %.3f ダ %.3f'%tuple(c(x[k&(D['G'][:,4]==j)],V[k&(D['G'][:,4]==j)]) for j in (0,1)))
    pay=pickle.load(open(S+'/pay.pkl','rb')); b=D['BT'][:,1]+D['BP'][:,1]; q=np.quantile(b,(.2,.8)); 
    P=E.Mix(0,1).fit(D).trio(D)
    for n,k in (('内が来ている(上位2割)',b<=q[0]),('ふつう',(b>q[0])&(b<q[1])),('外が来ている(上位2割)',b>=q[1])):
        o=[]
        for lo,hi,w in ((0,.34,'内の1/3'),(.34,.67,'中'),(.67,1.1,'外の1/3')):
            z=np.zeros(5)
            for g in np.flatnonzero(k):
                m=D['M'][g].sum(); u=D['Z'][g,:m,2]+.5; T=E.TC.trio_idx(m); p=np.bincount(np.concatenate(T),np.tile(P[g],3),m); t=set(D['I'][g]); tp=pay[g].get('単勝') or {}; od=D['O'][g,:m]
                for i in np.flatnonzero((u>lo)&(u<=hi)):
                    z[:3]+=[i in t,p[i],p[i]*(1-p[i])]
                    if od[i]<=50: z[3:]+=[1,tp.get(str(int(D['U'][g,i])),0)]
            o.append('%s 来方%.2f±%.2f 単勝%.0f%%'%(w,z[0]/z[1],z[2]**.5/z[1],z[4]/z[3]))
        print(n,k.sum(),'R',' | '.join(o))


def pairs():
    D=E.load(S); pay=pickle.load(open(S+'/pay.pkl','rb')); d=D['date']; nm=['逃げ','先行','差し','追込']
    def cls(b,k): 
        q=np.quantile(b[k],(1/3,2/3)); return np.where(~k,-1,np.where(b<=q[0],0,np.where(b<=q[1],1,2)))
    C={'実際の4角の位置で測った、先のレース(2つ以上)':(cls(D['BA'],D['NA']>=2),('差し馬場','ふつう','前残り')),'同じく、その日のほかの全レース(上限)':(cls(D['BAH'],D['NA']>=0),('差し馬場','ふつう','前残り')),'その日の先のレース(2つ以上)':(cls(D['BT'][:,0],D['NB']>=2),('差し馬場','ふつう','前残り')),'先のレース+前の開催日':(cls(D['BT'][:,0]+D['BP'][:,0],D['NB']>=2),('差し馬場','ふつう','前残り')),
     'その日のほかの全レース(上限)':(cls(D['BH'][:,0],D['NB']>=0),('差し馬場','ふつう','前残り')),'馬場状態':(np.where(D['G'][:,7]>0,1,0),('良','稍重〜不良')),'芝ダ':(D['G'][:,4].astype(int),('芝','ダート'))}
    P={}; 
    for h in range(6):
        te=np.flatnonzero((d>=E.HALF[h])&(d<E.HALF[h+1])); P.update(zip(te,pickle.load(open(f'{S}/r_base_{h}.pkl','rb'))['p']))
    A={k:np.zeros((len(v[1]),4,4,7)) for k,v in C.items()}; O={k:np.zeros((len(v[1]),4,3)) for k,v in C.items()}
    for g in range(len(d)):
        n=D['M'][g].sum(); sy=D['SY'][g,:n]; w,u=pay[g].get('ワイド') or {},pay[g].get('馬連') or {}; od=set(np.argsort(D['O'][g,:n],kind='stable')[:8].tolist()); t=set(D['I'][g]); pr=None
        if g in P:
            T=E.TC.trio_idx(n); pr=np.zeros((n,n)); [np.add.at(pr,(T[a],T[b]),P[g]) for a,b in ((0,1),(0,2),(1,2))]; m=np.bincount(np.concatenate(T),np.tile(P[g],3),n)
            for k,(c,_) in C.items():
                if c[g]>=0:
                    for i in range(n):
                        if sy[i]>=0: O[k][c[g],sy[i]]+=[i in t,m[i],m[i]*(1-m[i])]
        for i in range(n):
            for j in range(i+1,n):
                if min(sy[i],sy[j])<0: continue
                a,b=sorted((sy[i],sy[j])); v=np.zeros(7)
                if pr is not None: v[:3]=[i in t and j in t,pr[i,j],pr[i,j]*(1-pr[i,j])]
                if w and u and i in od and j in od:
                    k='-'.join(map(str,sorted((int(D['U'][g,i]),int(D['U'][g,j]))))); x=w.get(k,0); v[3:]=[1,x,u.get(k,0),x*x]
                for q,(c,_) in C.items():
                    if c[g]>=0: A[q][c[g],a,b]+=v
    for q,(c,l) in C.items():
        print('■',q,{x:int((c==i).sum()) for i,x in enumerate(l)}); print('  1頭 3着内 実際/見込み:',' | '.join(x+' '+' '.join('%s%.2f±%.2f'%(nm[s],O[q][i,s,0]/O[q][i,s,1],O[q][i,s,2]**.5/O[q][i,s,1]) for s in range(4)) for i,x in enumerate(l)))
        for a,b in ((0,3),(0,2),(0,1),(1,1),(2,2),(3,3)):
            print('  %s-%s'%(nm[a],nm[b]),' | '.join('%s 来方%.2f±%.2f ワイド%.0f±%.0f%% 馬連%.0f%%'%(x,z[0]/z[1],z[2]**.5/z[1],z[4]/z[3],(z[6]/z[3]-(z[4]/z[3])**2)**.5/z[3]**.5,z[5]/z[3]) for i,x in enumerate(l) for z in [A[q][i,a,b]]))


def picks():
    D=E.load(S); pay=pickle.load(open(S+'/pay.pkl','rb')); at={r:g for g,r in enumerate(D['rid'])}; b=(D['BT'][:,1]+D['BP'][:,1])/.1; x2=json.load(open(E.ROOT + '/keiba/oshi_past.json'))['x2']; per=lambda g:0 if D['date'][g]<'20240101' else 1 if D['date'][g]<'20250701' else 2
    A={}
    def add(k,l,g,v): z=A.setdefault(k,{}).setdefault(l,np.zeros((3,4))); z[per(g)]+=[1,v>0,v,(v/100)**2]
    L=lambda f:'合う' if f>.15 else '合わない' if f<-.15 else 'どちらでもない'
    for rid,ps in x2.items():
        g=at.get(rid)
        if g is None: continue
        m=D['M'][g].sum(); pos={int(u):i for i,u in enumerate(D['U'][g,:m])}; w,u=pay[g].get('ワイド') or {},pay[g].get('馬連') or {}; t=pay[g].get('単勝') or {}; key=lambda a,c:'-'.join(map(str,sorted((a,c))))
        for p in ps:
            f=D['Z'][g,pos[p[0]],2]*b[g]; l=L(f); add('後押しの馬 単勝',l,g,t.get(str(p[0]),0)); 
            if p[1] in pos: add('後押し 馬連・ワイド(軸の枠)',l,g,(w.get(key(p[0],p[1]),0)+u.get(key(p[0],p[1]),0))/2)
            for c in p[1:3]:
                if c in pos: add('後押し ワイド全部(2頭の枠)',L((D['Z'][g,pos[p[0]],2]+D['Z'][g,pos[c],2])/2*b[g]),g,w.get(key(p[0],c),0))
    q=D['X'][:,:,6]; nr=D['X'][:,:,7]; m20=D['O']<=20; hi=np.quantile(nr[m20],.9)
    for g in range(len(at)):
        t=pay[g].get('単勝') or {}
        if not t or not D['live'][g]: continue
        for i in np.flatnonzero(m20[g]&(nr[g]>=hi)): add('狙い目の馬 単勝',L(D['Z'][g,i,2]*b[g]),g,t.get(str(int(D['U'][g,i])),0))
        for i in np.flatnonzero(m20[g]): add('単勝20倍以下の全部の馬 単勝',L(D['Z'][g,i,2]*b[g]),g,t.get(str(int(D['U'][g,i])),0))
    for k,z in A.items():
        print(k,' | '.join('%s %d 回収%.0f±%.0f%% [%s]'%(l,v[:,0].sum(),v[:,2].sum()/v[:,0].sum(),100*(v[:,3].sum()/v[:,0].sum()-(v[:,2].sum()/v[:,0].sum()/100)**2)**.5/v[:,0].sum()**.5,' '.join('%.0f'%(a[2]/max(a[0],1)) for a in v)) for l in ('合う','どちらでもない','合わない') for v in [z[l]]))


{"style": style, "lead": lead, "pay": pay_, "corner": corner, "waku": waku, "pairs": pairs, "picks": picks}[sys.argv[2]]()

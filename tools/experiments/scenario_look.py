"""展開のセット確率(scenario.py)の中身を見る(2026-12-27)
  python tools/experiments/scenario_look.py DIR style [形]   # 2頭とも3着内に来た組の数 ÷ その形の見込み(脚質の組み合わせごと)
  python tools/experiments/scenario_look.py DIR lead         # 逃げる馬・ペースの当たり方
  python tools/experiments/scenario_look.py DIR pay          # 8番人気までの2頭の組を全部買ったときの回収率(脚質の組み合わせごと)"""
import json, os, pickle, sys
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


{"style": style, "lead": lead, "pay": pay_}[sys.argv[2]]()

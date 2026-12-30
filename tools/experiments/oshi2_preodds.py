"""後押しの買い目を、発走前に見えるオッズで選んだら5年でどうなるか(中央 2022〜2026年。払戻は確定。馬連とワイドの2点。2026-12-30)
  KEIBA_CACHE=/path/to/cache.pkl BASE=/path/to/dir python tools/experiments/oshi2_preodds.py
確定オッズで選ぶ成績は、発走前には分からない最後の人気と20倍の線を使っている。発走前に見えるオッズと確定オッズのずれを、日別ファイルに残っている
本物の記録(発走15分前より後に取ったものだけ)から取り先ごとの3つの期間で集め、昔のレースの馬に確定オッズの近い馬どうしで当てはめて選び直す(90回)。
前提: 確定オッズが同じなら、発走前に高かったか低かったかは着順と関係ない。馬ごとのずれは別々に引く。後押しは、その年を除いて作った式。
結果は README「後押しの買い目の不調をもう一度調べた(2026-12-30)」"""
import glob, json, os, pickle, sys
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "..")
sys.path[:0] = [os.path.join(HERE, ".."), R]; os.chdir(R)
import keiba as K, keiba_logic as L
FN = os.path.join(os.environ["BASE"], "preodds_base.pkl")


def prep():
    """馬ごとの後押し・確定オッズ・払戻の表を作る(1分半)"""
    import train_model as T, train_push as TP
    races = T.load_races(); rows = pickle.load(open(T.CACHE, "rb"))[1]; D = TP.build(rows, races, log=lambda *a: None)
    w, q, _, _ = TP.loyo(D, log=lambda *a: None); h = D["H"]
    pickle.dump({"sizes": np.array(D["sizes"]), "u": h["u"].astype(int), "odds": h["odds"], "w": w, "q": q, "rid": D["rid"], "date": D["date"],
                 "order": [D["info"][r]["result"]["order"] for r in D["rid"]], "pay": [D["info"][r]["result"].get("payout") or {} for r in D["rid"]]}, open(FN, "wb"))


if not os.path.exists(FN):
    prep()
B=pickle.load(open(FN, 'rb')); st=np.r_[0,np.cumsum(B['sizes'])[:-1]]
m20=B['odds']<=20; FC,XC=np.quantile(B['w'][m20],.2),np.quantile(B['q'][m20],.95)
BIN=np.log([1.5,2,2.5,3,4,5,7,10,14,20,30,50,80,150])
def tab(a,b):
    X,Kk=[],[]
    for f in glob.glob('keiba/days/2026*.json'):
        d=os.path.basename(f)[:8]
        if not a<=d<=b: continue
        for rid,rc in json.load(open(f))['races'].items():
            fo={int(k):v for k,v in ((rc.get('result') or {}).get('odds') or {}).items() if v and v>1}
            if K.center_of(rid)!='jra' or len(fo)<5 or not rc.get('odds_at') or not rc.get('start'): continue
            s=int(rc['start'][:2])*60+int(rc['start'][3:]); t=rc['odds_at'][11:16]
            if s-int(t[:2])*60-int(t[3:])>15 or rc['odds_at'][:10].replace('-','')!=d: continue
            for h in rc['horses']:
                if h.get('odds') and h['odds']>1 and h['umaban'] in fo: X.append(np.log(h['odds']/fo[h['umaban']])); Kk.append(np.digitize(np.log(fo[h['umaban']]),BIN))
    X,Kk=np.array(X),np.array(Kk); return [X[Kk==k] if (Kk==k).sum()>=15 else X[np.abs(Kk-k)<=2] for k in range(len(BIN)+1)],len(X)
def pick(od):
    out={}
    for g in range(len(B['sizes'])):
        a,n=st[g],B['sizes'][g]; us=B['u'][a:a+n]; o=od[a:a+n]
        i=int(np.lexsort((us,o))[0])
        if B['w'][a+i]>FC or o[i]<=2: continue
        for p in L.oshi2_picks(dict(zip(us.tolist(),B['w'][a:a+n])),dict(zip(us.tolist(),B['q'][a:a+n])),dict(zip(us.tolist(),o)),FC,XC, margin=1):
            k='-'.join(map(str,sorted((p['u'],p['mate'])))); pay=B['pay'][g]; out[g,p['u']]=(p['mate'],(pay.get('馬連') or {}).get(k,0),(pay.get('ワイド') or {}).get(k,0))
    return out
def run(a):
    T,seed=a; rg=np.random.default_rng(seed); k=np.digitize(np.log(B['odds']),BIN); d=np.zeros(len(k))
    for j,t in enumerate(T): m=k==j; d[m]=t[rg.integers(0,len(t),m.sum())]
    return pick(np.maximum(np.round(B['odds']*np.exp(d),1),1.1))
if __name__=='__main__':
    F=pick(B['odds']); r=lambda v:(sum(x[1] for x in v)/len(v),sum(x[2] for x in v)/len(v))
    print('確定で選ぶ',len(F),'頭 馬連 %.0f%% ワイド %.0f%%'%r(list(F.values())),'2点 %.0f%%'%(sum(r(list(F.values())))/2))
    with Pool(3) as P:
        for nm,a,b in (('11/1〜11/28','20261101','20261128'),('11/29〜12/20','20261129','20261220'),('12/26〜12/27','20261226','20261227')):
            T,n=tab(a,b); S=P.map(run,[(T,s) for s in range(90)])
            f=lambda g:np.array([sum(r(g(s)))/2 for s in S]); same=lambda s:[v for k,v in s.items() if F.get(k,(None,))[0]==v[0]]
            al=np.array([r(list(s.values())) for s in S]); print(nm,n,'頭のずれ | 選ぶ',round(np.mean([len(s) for s in S])),'頭 馬連 %.0f%% ワイド %.0f%% 2点 %.0f%%(90回の幅 %.0f〜%.0f)'%(al[:,0].mean(),al[:,1].mean(),al.mean(),*np.quantile(al.mean(1),[.05,.95])),
              '| 確定と馬も相手も同じ %.0f%%'%(100*np.mean([len(same(s))/len(s) for s in S])),'その2点 %.0f%%'%f(same).mean(),'| 発走前だけ %.0f%%'%f(lambda s:[v for k,v in s.items() if k not in F]).mean(),'| 確定だけ %.0f%%'%f(lambda s:[v for k,v in F.items() if k not in s]).mean())
            # 続いた約31頭の区間で、確定 − 発走前 の差
            G=[]; pr=[]
            for s in S:
                gs=sorted({k[0] for k in s}|{k[0] for k in F}); pp={g:[0,0] for g in gs}; ff={g:[0,0] for g in gs}
                for k,v in s.items(): pp[k[0]][0]+=1; pp[k[0]][1]+=v[1]+v[2]
                for k,v in F.items(): ff[k[0]][0]+=1; ff[k[0]][1]+=v[1]+v[2]
                A=np.array([pp[g]+ff[g] for g in gs]); W=38
                for i in range(0,len(A)-W,7): c=A[i:i+W].sum(0); G.append(c[3]/2/max(c[2],1)-c[1]/2/max(c[0],1)); pr.append(c[1]/2/max(c[0],1))
            print('    同じ長さの区間で、確定のほうが 50ポイント以上良い %.0f%%・50ポイント以上悪い %.0f%% | 発走前が 71%%以下 %.0f%%'%(100*np.mean(np.array(G)>=50),100*np.mean(np.array(G)<=-50),100*np.mean(np.array(pr)<=71)))

"""「タイムの数値」(keiba_time.py)で、直す条件を1つずつ足したときの当たり方(README の表)。1回の計算の内訳から引いて作る。
  python tools/experiments/time_steps.py [FROM] [TO]   # 3日おき。約1分"""
import glob, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
from concurrent.futures import ProcessPoolExecutor
import keiba as K, keiba_time as T, time_check as TC
W=(5,4,3,2,1); avg=lambda v:sum(w*x for w,x in zip(W,v))/sum(W[:len(v)])
NAMES=('タイムそのまま','コース','馬場・天気','斤量','ペース','相手','人気')
def one(d):
    races=K.load_day(d)['races']; fg=T.figures(RS,d); out=[]; tm=[]
    for rid,rc in races.items():
        res=rc.get('result') or {}; od=res.get('order') or []; fo=res.get('odds') or {}
        if rc.get('center')!='jra' or rc.get('surface') not in('芝','ダ') or len(od)<5: continue
        rows=[]
        for h in rc.get('horses') or []:
            if h['umaban'] not in od: continue
            v=[]
            for r in (h.get('past') or [])[:5]:
                i=RS.ix.get(T.run_key(r)) if T.usable(r) else None; j=fg['at'][i] if i is not None else -1
                if j<0 or r['surface']!=rc['surface']: continue
                t,b,k,p,o=(float(x) for x in fg['p'][j]); v.append((-r['time']/r['dist']*1e4,t-o-p-k-b,t-o-p-k,t-o-p,t-o,t))
            if v:
                k=10*T.KIN*((h.get('kinryo') or 55)-55)
                rows.append(([avg([x[c] for x in v])-(k if c>=3 else 0) for c in range(6)]+[-(fo.get(str(h['umaban'])) or 1e9)],od.index(h['umaban'])+1))
        if len(rows)>=5:
            z=[]
            for c in range(7):
                xs=sorted(((r[0][c],r[1]) for r in rows),key=lambda x:-x[0]); a,n=TC.pair(xs); z+=[a,n,xs[0][1]==1,xs[0][1]<=3]
            out.append(z)
    return out
if __name__=='__main__':
    A,B=(sys.argv[1:]+['20250701','20261227'][len(sys.argv)-1:])[:2]; RS=T.load(K.OUT,B,T.YEARS+int(B[:4])-int(A[:4])); days=[os.path.basename(f)[:8] for f in sorted(glob.glob(K.OUT+'/past/*.gz'))]
    days=[d for d in days if A<=d<=B and any('01'<=r[4:6]<='10' for r in K.load_day(d)['races'])][::3]
    with ProcessPoolExecutor(4) as ex: R=[x for o in ex.map(one,days,chunksize=3) for x in o]
    s=[sum(x[i] for x in R) for i in range(28)]; print(len(days),'日',len(R),'レース')
    for c,nm in enumerate(NAMES): a,n,w,t=s[4*c:4*c+4]; print(nm,'%.1f%% 勝率%.1f%% 3着内%.1f%%'%(100*a/n,100*w/len(R),100*t/len(R)))

"""後押しの式(1着。3つの材料 + 癖)に、浅い木のモデルを重ねると伸びるか(2026-12-22。push_better.py の続き)
  TAB=... RUNS=... python tools/experiments/push_gbm.py   # 2分ほど
結果: 対数尤度 +16(5年とも)。効くが、仕組みが重くなるので後回し"""
import os,sys,pickle,time
os.environ["OMP_NUM_THREADS"]="1"
sys.argv=['x','none']; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, lightgbm as lgb
import push_better as B
from multiprocessing import Pool
D,pos,hy,rid=B.D,B.pos,B.hy,B.rid
Z,_=B.cols(True,(),('基本',1,True,None,'z')); X=np.hstack([Z.astype(np.float32),D['RAW'],np.column_stack([B.RC[c] for c in ('surface','dist','cls_now','n','venue','baba','age')]).astype(np.float32)])
def one(a):
    Y,kind=a; te=hy==Y; b0,b=B.fit_stages(Z,np.full(Z.shape[1],3000.),~te,(1,)); off=D['BW']@b0+(Z@b if kind=='line' else 0)
    tr=np.flatnonzero(~te); r=rid[tr]; st=np.flatnonzero(np.r_[True,r[1:]!=r[:-1]]); sz=np.diff(np.r_[st,len(r)]); y=(pos[tr]==1).astype(float)
    def obj(pred,ds):
        s=pred+off[tr]; s=s-np.repeat(np.maximum.reduceat(s,st),sz); e=np.exp(s); p=e/np.repeat(np.add.reduceat(e,st),sz); return p-y,np.maximum(p*(1-p),1e-6)
    bst=lgb.train({'objective':obj,'learning_rate':.03,'num_leaves':8,'max_depth':4,'min_data_in_leaf':2000,'min_sum_hessian_in_leaf':60,'lambda_l2':200,'feature_fraction':.3,'bagging_fraction':.7,'bagging_freq':1,'num_threads':1,'verbose':-1,'seed':1,'max_bin':63},lgb.Dataset(X[tr],label=y),300)
    out=[B.ll_win(off,te)]
    for n in (25,50,100,150,200,300): out.append(B.ll_win(off+np.where(te,1,0)*0+np.r_[bst.predict(X,num_iteration=n)],te))
    return kind,Y,np.array(out)
if __name__=='__main__':
    t=time.time(); R={}
    with Pool(2) as p:
        for k,Y,o in p.imap_unordered(one,[(Y,k) for k in ('line',) for Y in B.YS]): R[k,Y]=o
    for k in ('line',):
        M=np.array([R[k,Y]-R['line',Y][0] for Y in B.YS]); print(k,'土台のみ / 木 25 50 100 150 200 300 本: 今+3材料+癖(L2=3000)との差'); print('  合計',M.sum(0).round(1)); print(M.round(1))
    print(time.time()-t)

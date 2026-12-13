"""(Copied from the fresh-route work/sa_lib.py; data path made a parameter.) Shared loader: SA backgrounds as clock-minute grids per recorder (linear energy, NaN for gaps)."""
import pandas as pd, numpy as np, glob
B=['31.6','39.8','50.1','63.1','79.4','100','125.9','158.5','199.5','251.2','316.2','398.1','501.2','631','794.3','1000','1258.9','1584.9','1995.3','2511.9','3162.3','3981.1','5011.9','6309.6','7943.3']
COLS=['TOL_'+b for b in B]
def load_grids(data_dir='data/inputs/South_African_Real_Acoustics', min_obs=5):
    out=[]
    for f in sorted(glob.glob(data_dir.rstrip('/')+'/acoustics/*.parquet')):
        d=pd.read_parquet(f,columns=['site','recorder','t','dur','file_kind']+COLS)
        st=f.split('/')[-1][:-8]
        for rec,g in d.groupby('recorder'):
            g=g.copy(); g['m']=g.t.dt.floor('min'); g=g.drop_duplicates('m',keep='first').set_index('m').sort_index()
            bad=(g.file_kind!='MinRes')|(g[COLS]<20).any(axis=1)|(g[COLS]>160).any(axis=1)
            idx=pd.date_range(g.index.min(),g.index.max(),freq='min')
            X=g[COLS].reindex(idx).to_numpy(np.float32)            # dB, NaN gaps
            badm=bad.reindex(idx,fill_value=False).to_numpy()
            out.append(dict(station=st,recorder=rec,t0=idx[0],X=X,bad=badm))
    return out
def window_starts(gr,min_obs=5):
    obs=np.isfinite(gr['X'][:,0]).astype(np.int32); bad=gr['bad'].astype(np.int32)
    c=np.convolve(obs,np.ones(15,int),'valid'); cb=np.convolve(bad,np.ones(15,int),'valid')
    ok=(c>=min_obs)&(cb==0)&(obs[:len(c)]==1)
    return np.nonzero(ok)[0]

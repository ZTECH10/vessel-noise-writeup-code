"""Exact starter-notebook conversion of VTUAD strict clips -> minute x 25-band mean-square (plus 2-s segment powers).
Reads WAV members straight from the zip archives (no extraction). Usage: python -I convert_vtuad.py <audio_dir> <out_npz>"""
import sys, io, zipfile, re, numpy as np
from scipy.io import wavfile
from scipy.signal import periodogram
CENTRES=10.0**(1.5+0.1*np.arange(25))
def seg_band_power(samples, fs):
    """Notebook minute_band_power, but returning the 2-s segment powers (n_seg_in_whole_minutes, 25)."""
    samples=np.asarray(samples,dtype=np.float64); fs=float(fs)
    seg=int(2*fs); minutes=samples.size//(30*seg)
    if minutes==0: return np.zeros((0,25))
    segs=samples[:minutes*30*seg].reshape(-1,seg)
    f,psd=periodogram(segs,fs=fs,window='hann',detrend='constant',return_onesided=True,scaling='density',axis=1)
    p=np.full((len(segs),25),np.nan); df=f[1]-f[0]
    for b,c in enumerate(CENTRES):
        lo,hi=c/10**0.05,c*10**0.05; bins=(f>=lo)&(f<hi)
        if hi<=fs/2 and bins.any(): p[:,b]=psd[:,bins].sum(axis=1)*df
    return p
def main(audio_dir,out):
    import glob,os
    vz=os.path.join(audio_dir,'vtuad_strict_wav_vessel.zip')
    if not os.path.exists(vz):
        with open(vz,'wb') as o:
            for k in (1,2,3): o.write(open(vz+'.part0%d'%k,'rb').read())
    res={}
    for z in (vz,os.path.join(audio_dir,'vtuad_strict_wav_background.zip')):
        with zipfile.ZipFile(z) as Z:
            for info in Z.infolist():
                if not info.filename.endswith('.wav'): continue
                m=re.search(r'/(vessel|background)/(\d+)\.wav$',info.filename)
                fs,x=wavfile.read(io.BytesIO(Z.read(info)))
                assert x.ndim==1, info.filename
                p=seg_band_power(x,fs)
                key='%s/%s'%(m.group(1),m.group(2))
                res[key]=dict(seg=p.astype(np.float64),fs=fs,n=len(x))
                print(key,fs,len(x)/fs,'s ->',len(p)//30,'min',flush=True)
    os.makedirs(os.path.dirname(out) or '.',exist_ok=True)
    np.savez_compressed(out,**{k+'|seg':v['seg'] for k,v in res.items()},**{k+'|meta':np.array([v['fs'],v['n']]) for k,v in res.items()})
if __name__=='__main__': main(sys.argv[1],sys.argv[2])

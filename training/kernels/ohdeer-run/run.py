
# Run the released ohdeer tool on the Snapshot Wisconsin scoring set and time it (3 runs).
import subprocess, sys, glob, os, json, time, shutil
subprocess.run([sys.executable,'-m','pip','install','-q','timm>=1.0.9','open_clip_torch'],check=False)
REL=os.path.dirname(glob.glob('/kaggle/input/**/ohdeer/predict.py',recursive=True)[0])+'/..'
REL=os.path.abspath(REL); print('release',REL,os.listdir(REL))
sys.path.insert(0,REL)
WEI=os.path.dirname(glob.glob('/kaggle/input/**/ohdeer.json',recursive=True)[0])
ROOT=glob.glob('/kaggle/input/**/Snapshot_WI-Oh_Deer_data-v2.csv',recursive=True)[0].rsplit('/',1)[0]
TEST=glob.glob(f'{ROOT}/*test*.csv')[0]; LOCS=f'{ROOT}/Snapshot_WI-Oh_Deer_locs-v2.csv'; IMG=f'{ROOT}/Snapshot_WI-Oh_Deer_Photos_Test'
import torch, platform
from ohdeer.predict import predict
info={'device':'cpu' if False else torch.cuda.get_device_name(0),'cpus':os.cpu_count(),'torch':torch.__version__,'test_csv':os.path.basename(TEST)}
# warm-up: downloads pretrained backbones once (not timed), on 8 photos
import pandas as pd
predict(IMG, meta=pd.read_csv(TEST).head(8), locs=LOCS, fast=False, device='cuda', weights=WEI)
runs=[]
for mode in (['full','fast']):
    for r in range(3):
        t=time.time(); df=predict(IMG, meta=TEST, locs=LOCS, fast=(mode=='fast'), device='cuda', weights=WEI, workers=4)
        runs.append({'mode':mode,'run':r,'seconds':round(time.time()-t,1),'photos':len(df)}); print(runs[-1],flush=True)
        if r==0:
            df.to_csv(f'/kaggle/working/predictions_{mode}.csv',index=False)
            df[['filename','antler_status','age_status']].to_csv(f'/kaggle/working/submission_{mode}.csv',index=False)
info['runs']=runs
json.dump(info,open('/kaggle/working/timing.json','w'),indent=1); print(json.dumps(info))

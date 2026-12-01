
# Extract crop + full-frame embeddings for every train/test image with several frozen backbones.
import os, glob, time, json, subprocess, sys
subprocess.run([sys.executable,'-m','pip','install','-q','open_clip_torch','timm>=1.0.9'],check=False)
import torch, numpy as np, pandas as pd, timm, open_clip
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from torch.utils.data import Dataset, DataLoader
ROOT=glob.glob('/kaggle/input/**/Snapshot_WI-Oh_Deer_data-v2.csv',recursive=True)[0].rsplit('/',1)[0]
print('ROOT',ROOT, os.listdir(ROOT))
tr=pd.read_csv(f'{ROOT}/Snapshot_WI-Oh_Deer_data-v2.csv'); te=[f for f in glob.glob(f'{ROOT}/*test*.csv')][0]; te=pd.read_csv(te)
paths={}
for p in glob.glob(f'{ROOT}/**/*.jpg',recursive=True): paths[os.path.basename(p)]=p
df=pd.concat([tr.assign(split='train'),te.assign(split='test')],ignore_index=True)
df['path']=df.filename.map(paths); print(df.path.isna().sum(),'missing'); df=df[df.path.notna()].reset_index(drop=True)
df[['filename','split']].to_csv('/kaggle/working/index.csv',index=False)
def crop(im,r,m=0.15):
    W,H=im.size; x,y,w,h=r.bbox_origin_x*W,r.bbox_origin_y*H,r.bbox_width*W,r.bbox_height*H
    cx,cy=x+w/2,y+h/2; s=max(w,h)*(1+2*m)
    return im.crop((int(cx-s/2),int(cy-s/2),int(cx+s/2),int(cy+s/2)))  # square, pads black outside
class DS(Dataset):
    def __init__(s,tf,mode): s.tf,s.mode=tf,mode
    def __len__(s): return len(df)
    def __getitem__(s,i):
        r=df.iloc[i]; im=Image.open(r.path).convert('RGB')
        im=crop(im,r) if s.mode=='crop' else im
        return s.tf(im)
dev='cuda'
def run(name,model,tf,mode,fn):
    t=time.time(); dl=DataLoader(DS(tf,mode),batch_size=32,num_workers=4)
    out=[]
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.float16):
        for x in dl:
            x=x.to(dev); f=fn(x)+fn(torch.flip(x,[3])); out.append(f.float().cpu().numpy())
    e=np.concatenate(out); np.save(f'/kaggle/working/{name}_{mode}.npy',e.astype(np.float16)); print(name,mode,e.shape,round(time.time()-t,1),'s',flush=True)
# 1 BioCLIP-2 (crop + full) + text features for zero-shot extras
m,_,pre=open_clip.create_model_and_transforms('hf-hub:imageomics/bioclip-2'); m=m.to(dev).eval()
run('bioclip2',m,pre,'crop',lambda x:m.encode_image(x)); run('bioclip2',m,pre,'full',lambda x:m.encode_image(x))
tok=open_clip.get_tokenizer('hf-hub:imageomics/bioclip-2')
prompts=json.load(open(glob.glob('/kaggle/input/**/prompts.json',recursive=True)[0])) if glob.glob('/kaggle/input/**/prompts.json',recursive=True) else {}
del m; torch.cuda.empty_cache()
# 2 DINOv2-L at 448
m=timm.create_model('vit_large_patch14_dinov2.lvd142m',pretrained=True,num_classes=0,img_size=448).to(dev).eval()
cfg=timm.data.resolve_data_config({},model=m); cfg['input_size']=(3,448,448); cfg['crop_pct']=1.0
run('dinov2L448',m,timm.data.create_transform(**cfg),'crop',lambda x:m(x))
del m; torch.cuda.empty_cache()
# 3 EVA02-L 448 (IN22k->1k fine-tuned)
m=timm.create_model('eva02_large_patch14_448.mim_m38m_ft_in22k_in1k',pretrained=True,num_classes=0).to(dev).eval()
cfg=timm.data.resolve_data_config({},model=m); cfg['crop_pct']=1.0
run('eva02L448',m,timm.data.create_transform(**cfg),'crop',lambda x:m(x))
print('done')

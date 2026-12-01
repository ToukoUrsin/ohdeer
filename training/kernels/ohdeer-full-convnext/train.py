
# 5-fold fine-tune of convnext_small.fb_in22k_ft_in1k_384 on deer crops; writes OOF + test logits.
import os, glob, time, json, sys, subprocess
subprocess.run([sys.executable,'-m','pip','install','-q','timm>=1.0.9'],check=False)
import torch, numpy as np, pandas as pd, timm, torch.nn as nn, torch.nn.functional as F
import torch.multiprocessing as mp
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
import torchvision.transforms as T
MODEL='convnext_small.fb_in22k_ft_in1k_384'; SIZE=384; EPOCHS=10; LR=2e-4; BS=24; NF=5
CLASSES=['ADULT_ANTLERED','ADULT_ANTLERLESS','YOUNG_ANTLERLESS']
def load():
    ROOT=glob.glob('/kaggle/input/**/Snapshot_WI-Oh_Deer_data-v2.csv',recursive=True)[0].rsplit('/',1)[0]
    tr=pd.read_csv(f'{ROOT}/Snapshot_WI-Oh_Deer_data-v2.csv'); te=pd.read_csv(glob.glob(f'{ROOT}/*test*.csv')[0])
    b=pd.read_csv(glob.glob('/kaggle/input/**/bursts.csv',recursive=True)[0])[['filename','b']]
    paths={os.path.basename(p):p for p in glob.glob(f'{ROOT}/**/*.jpg',recursive=True)}
    tr=tr.merge(b,on='filename'); te=te.merge(b,on='filename')
    tr['y']=(tr.age_status+'_'+tr.antler_status).map({c:i for i,c in enumerate(CLASSES)})
    for d in (tr,te): d['path']=d.filename.map(paths)
    return tr,te
def crop(im,r,m=0.15):
    W,H=im.size; x,y,w,h=r.bbox_origin_x*W,r.bbox_origin_y*H,r.bbox_width*W,r.bbox_height*H
    cx,cy=x+w/2,y+h/2; s=max(w,h)*(1+2*m)
    return im.crop((int(cx-s/2),int(cy-s/2),int(cx+s/2),int(cy+s/2))).resize((int(SIZE*1.15),int(SIZE*1.15)),Image.BICUBIC)
def cache(df):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex: return list(ex.map(lambda r: crop(Image.open(r.path).convert('RGB'),r), [r for _,r in df.iterrows()]))
class DS(torch.utils.data.Dataset):
    def __init__(s,ims,y,tf): s.ims,s.y,s.tf=ims,y,tf
    def __len__(s): return len(s.ims)
    def __getitem__(s,i): return s.tf(s.ims[i]), s.y[i]
def worker(gpu, folds, tr_ims, te_ims, tr, out):
    dev=f'cuda:{gpu}'; torch.manual_seed(0)
    m0=timm.create_model(MODEL,pretrained=True,num_classes=3); cfg=timm.data.resolve_data_config({},model=m0)
    norm=T.Normalize(cfg['mean'],cfg['std'])
    ttr=T.Compose([T.RandomResizedCrop(SIZE,scale=(0.6,1),ratio=(0.85,1.15)),T.RandomHorizontalFlip(),T.RandomApply([T.ColorJitter(.3,.3,.3,.05)],p=.7),T.RandomGrayscale(.2),T.ToTensor(),norm])
    tev=T.Compose([T.CenterCrop(int(SIZE*1.15)),T.Resize(SIZE),T.ToTensor(),norm])
    sgk=StratifiedGroupKFold(NF,shuffle=True,random_state=42)
    splits=list(sgk.split(tr,tr.y,tr.b))
    y=tr.y.values
    for f in folds:
        t0=time.time(); tri,vai=splits[f]
        m=timm.create_model(MODEL,pretrained=True,num_classes=3,drop_path_rate=0.2).to(dev)
        opt=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=0.05)
        dl=torch.utils.data.DataLoader(DS([tr_ims[i] for i in tri],y[tri],ttr),batch_size=BS,shuffle=True,num_workers=4,drop_last=True)
        steps=EPOCHS*len(dl); sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=LR,total_steps=steps,pct_start=0.1)
        scaler=torch.cuda.amp.GradScaler()
        w=torch.tensor(len(tri)/(3*np.bincount(y[tri])),dtype=torch.float).to(dev)
        for ep in range(EPOCHS):
            m.train()
            for x,t in dl:
                x,t=x.to(dev),t.to(dev)
                with torch.autocast('cuda',dtype=torch.float16): loss=F.cross_entropy(m(x),t,weight=w,label_smoothing=0.1)
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        def pred(ims):
            m.eval(); dl=torch.utils.data.DataLoader(DS(ims,np.zeros(len(ims),int),tev),batch_size=BS*2,num_workers=4); o=[]
            with torch.no_grad(), torch.autocast('cuda',dtype=torch.float16):
                for x,_ in dl: x=x.to(dev); o.append(((m(x)+m(torch.flip(x,[3])))/2).float().cpu().numpy())
            return np.concatenate(o)
        oof=pred([tr_ims[i] for i in vai]); tp=pred(te_ims)
        f1=f1_score(y[vai],oof.argmax(1),average='macro')
        np.save(f'/kaggle/working/oof_f{f}.npy',oof); np.save(f'/kaggle/working/vai_f{f}.npy',vai); np.save(f'/kaggle/working/test_f{f}.npy',tp)
        print(f'fold {f} f1 {f1:.4f} {time.time()-t0:.0f}s',flush=True)
def train_full(gpu, tr_ims, te_ims, tr, te):
    dev=f'cuda:{gpu}'; torch.manual_seed(0)
    m0=timm.create_model(MODEL,pretrained=True,num_classes=3); cfg=timm.data.resolve_data_config({},model=m0)
    norm=T.Normalize(cfg['mean'],cfg['std'])
    ttr=T.Compose([T.RandomResizedCrop(SIZE,scale=(0.6,1),ratio=(0.85,1.15)),T.RandomHorizontalFlip(),T.RandomApply([T.ColorJitter(.3,.3,.3,.05)],p=.7),T.RandomGrayscale(.2),T.ToTensor(),norm])
    tev=T.Compose([T.CenterCrop(int(SIZE*1.15)),T.Resize(SIZE),T.ToTensor(),norm])
    y=tr.y.values; t0=time.time()
    m=timm.create_model(MODEL,pretrained=True,num_classes=3,drop_path_rate=0.2).to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=0.05)
    dl=torch.utils.data.DataLoader(DS(tr_ims,y,ttr),batch_size=BS,shuffle=True,num_workers=4,drop_last=True)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=LR,total_steps=EPOCHS*len(dl),pct_start=0.1); scaler=torch.cuda.amp.GradScaler()
    w=torch.tensor(len(y)/(3*np.bincount(y)),dtype=torch.float).to(dev)
    for ep in range(EPOCHS):
        m.train()
        for x,t in dl:
            x,t=x.to(dev),t.to(dev)
            with torch.autocast('cuda',dtype=torch.float16): loss=F.cross_entropy(m(x),t,weight=w,label_smoothing=0.1)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        print('epoch',ep,round(time.time()-t0),flush=True)
    m.eval(); torch.save({k:v.half() for k,v in m.state_dict().items()}, '/kaggle/working/convnext_small_384.pt')
    dl=torch.utils.data.DataLoader(DS(te_ims,np.zeros(len(te_ims),int),tev),batch_size=BS*2,num_workers=4); o=[]
    t1=time.time()
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.float16):
        for x,_ in dl: x=x.to(dev); o.append(((m(x)+m(torch.flip(x,[3])))/2).float().cpu().numpy())
    np.save('/kaggle/working/test_full.npy',np.concatenate(o)); print('test infer',time.time()-t1)
    te[['filename']].to_csv('/kaggle/working/test_order.csv',index=False)
    json.dump({'model':MODEL,'size':SIZE,'mean':list(cfg['mean']),'std':list(cfg['std']),'classes':CLASSES,'margin':0.15},open('/kaggle/working/convnext_small_384.json','w'))
if __name__=='__main__' and os.environ.get('FULL','1')=='1':
    tr,te=load(); tr_ims=cache(tr); te_ims=cache(te); train_full(0,tr_ims,te_ims,tr,te)
elif __name__=='__main__':
    tr,te=load(); t=time.time(); tr_ims=cache(tr); te_ims=cache(te); print('cached',time.time()-t,flush=True)
    ng=torch.cuda.device_count(); print('gpus',ng)
    ps=[mp.Process(target=worker,args=(g,list(range(g,NF,ng)),tr_ims,te_ims,tr,None)) for g in range(ng)]
    [p.start() for p in ps]; [p.join() for p in ps]
    oof=np.zeros((len(tr),3)); 
    for f in range(NF): oof[np.load(f'/kaggle/working/vai_f{f}.npy')]=np.load(f'/kaggle/working/oof_f{f}.npy')
    np.save('/kaggle/working/oof.npy',oof); np.save('/kaggle/working/test.npy',np.mean([np.load(f'/kaggle/working/test_f{f}.npy') for f in range(NF)],0))
    tr[['filename']].to_csv('/kaggle/working/train_order.csv',index=False); te[['filename']].to_csv('/kaggle/working/test_order.csv',index=False)
    print('OOF macroF1',f1_score(tr.y,oof.argmax(1),average='macro'))

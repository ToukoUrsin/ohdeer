"""End-to-end prediction: images (+ optional bbox CSV) -> antler/age + ecological extras per photo."""
import os, json, time, glob
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T

from .crops import load_rgb, crop_box
from .exif import read_exif
from .sun import sun_elevation, light_class
from .bursts import burst_ids
from .heads import LinearHead
from .weights import weights_dir

CLASSES = ['ADULT_ANTLERED', 'ADULT_ANTLERLESS', 'YOUNG_ANTLERLESS']
BOX = ['bbox_origin_x', 'bbox_origin_y', 'bbox_width', 'bbox_height']


def _device(d):
    if d == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return d


class _Images(torch.utils.data.Dataset):
    """Decodes each photo once; returns the deer crop at each size needed plus the whole frame."""
    def __init__(self, df, tfs_crop, tf_full):
        self.df, self.tfs_crop, self.tf_full = df, tfs_crop, tf_full

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        im = load_rgb(r.path)
        box = tuple(r[c] for c in BOX) if all(c in r for c in BOX) else None
        c = crop_box(im, box)
        out = {k: tf(c) for k, tf in self.tfs_crop.items()}
        if self.tf_full is not None:
            out['full'] = self.tf_full(im)
        return out


def _timm_classifier(wdir, name, dev):
    import timm
    cfg = json.load(open(os.path.join(wdir, name + '.json')))
    m = timm.create_model(cfg['model'], pretrained=False, num_classes=len(cfg['classes']))
    m.load_state_dict({k: v.float() for k, v in torch.load(os.path.join(wdir, name + '.pt'), map_location='cpu').items()})
    s = cfg['size']
    BI = T.InterpolationMode.BICUBIC
    tf = T.Compose([T.Resize((int(s * 1.15), int(s * 1.15)), interpolation=BI), T.Resize(s, interpolation=BI), T.ToTensor(), T.Normalize(cfg['mean'], cfg['std'])])
    return m.to(dev).eval(), tf


def _timm_backbone(model_name, size, dev):
    import timm
    m = timm.create_model(model_name, pretrained=True, num_classes=0)
    c = timm.data.resolve_data_config({}, model=m)
    tf = T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(c['mean'], c['std'])])
    return m.to(dev).eval(), tf


def _bioclip(dev):
    import open_clip
    m, _, pre = open_clip.create_model_and_transforms('hf-hub:imageomics/bioclip-2')
    return m.to(dev).eval(), pre


def _l2(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def find_images(images):
    if os.path.isdir(images):
        ps = sorted(glob.glob(os.path.join(images, '**', '*.jp*g'), recursive=True) + glob.glob(os.path.join(images, '**', '*.JPG'), recursive=True))
    else:
        ps = [images]
    return pd.DataFrame({'filename': [os.path.basename(p) for p in ps], 'path': ps})


def predict(images, meta=None, locs=None, fast=False, extras=True, device='auto', batch_size=32, workers=4, weights=None, log=print):
    t0 = time.time()
    dev = _device(device)
    wdir = weights_dir(weights)
    cfg = json.load(open(os.path.join(wdir, 'ohdeer.json')))
    df = find_images(images)
    if meta is not None:
        m = pd.read_csv(meta) if isinstance(meta, str) else meta
        df = m.merge(df, on='filename', how='left') if 'filename' in m else df
        missing = df.path.isna().sum()
        if missing:
            log(f'warning: {missing} rows in the CSV have no image file; they are skipped')
            df = df[df.path.notna()]
    df = df.reset_index(drop=True)
    log(f'{len(df)} photos, device {dev}')
    # 1) camera metadata from EXIF: time, temperature, burst position
    ex = pd.DataFrame([read_exif(p) for p in df.path])
    df = pd.concat([df, ex], axis=1)

    # 2) models
    clf, tf_clf = _timm_classifier(wdir, cfg['classifier'], dev)
    tfs = {'clf': tf_clf}
    if not fast:
        bb, tf_bb = _timm_backbone(cfg['backbone']['model'], cfg['backbone']['size'], dev)
        tfs['bb'] = tf_bb
        head_main = LinearHead(os.path.join(wdir, cfg['backbone']['head']))
    if extras:
        bc, tf_bc = _bioclip(dev)
        tfs['bc'] = tf_bc
        heads = {k: LinearHead(os.path.join(wdir, f)) for k, f in cfg['extras'].items()}
    dl = torch.utils.data.DataLoader(_Images(df, tfs, tf_bc if extras else None), batch_size=batch_size, num_workers=workers)
    logits, emb_bb, emb_bc_crop, emb_bc_full = [], [], [], []
    amp = torch.autocast('cuda', dtype=torch.float16) if dev == 'cuda' else torch.autocast('cpu', enabled=False)
    with torch.no_grad(), amp:
        for b in dl:
            x = b['clf'].to(dev)
            logits.append(((clf(x) + clf(torch.flip(x, [3]))) / 2).float().cpu().numpy())
            if not fast:
                x = b['bb'].to(dev)
                emb_bb.append((bb(x) + bb(torch.flip(x, [3]))).float().cpu().numpy())
            if extras:
                for key, store in (('bc', emb_bc_crop), ('full', emb_bc_full)):
                    x = b[key].to(dev)
                    store.append((bc.encode_image(x) + bc.encode_image(torch.flip(x, [3]))).float().cpu().numpy())
    lg = np.concatenate(logits)
    lp = lg - lg.max(1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    if not fast:
        pb = head_main.proba(_l2(np.concatenate(emb_bb)))
        w = cfg['ensemble_weight']
        lp = w * lp + (1 - w) * np.log(pb + 1e-6)

    # 3) burst consensus: frames of one trigger (same camera, <=60 s apart) share their evidence
    if 'camera_location_seq_no' in df and df.exif_datetime.notna().any():
        df['burst_id'] = burst_ids(df).values
        lp = pd.DataFrame(lp).groupby(df.burst_id.values).transform('mean').values
    lp = lp + np.array(cfg['class_bias'])
    p = np.exp(lp - lp.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    k = p.argmax(1)
    df['deer_class'] = [CLASSES[i] for i in k]
    df['age_status'] = [CLASSES[i].split('_')[0] for i in k]
    df['antler_status'] = [CLASSES[i].split('_')[1] for i in k]
    df['confidence'] = p.max(1).round(4)
    for i, c in enumerate(CLASSES):
        df['p_' + c.lower()] = p[:, i].round(4)
    df['needs_review'] = df.confidence < cfg['review_threshold']

    # 4) ecological extras
    if extras:
        X = np.hstack([_l2(np.concatenate(emb_bc_full)), _l2(np.concatenate(emb_bc_crop))])
        for name, h in heads.items():
            lab, conf = h.predict(X)
            df[name] = lab
            df[name + '_conf'] = np.round(conf, 3)
    if locs is not None and 'camera_location_seq_no' in df:
        L = pd.read_csv(locs)[['camera_location_seq_no', 'll_lat_dd_centroid_amt', 'll_long_dd_centroid_amt']]
        df = df.merge(L, on='camera_location_seq_no', how='left')
        from datetime import datetime
        el = []
        for t, la, lo in zip(df.exif_datetime, df.ll_lat_dd_centroid_amt, df.ll_long_dd_centroid_amt):
            try:
                el.append(round(sun_elevation(datetime.strptime(t, '%Y:%m:%d %H:%M:%S'), la, lo), 2))
            except Exception:
                el.append(np.nan)
        df['sun_elevation_deg'] = el
        df['light_from_clock'] = [light_class(e) if e == e else None for e in el]
    df.attrs['seconds'] = time.time() - t0
    log(f'done in {df.attrs["seconds"]:.1f} s')
    return df.drop(columns=['path'])

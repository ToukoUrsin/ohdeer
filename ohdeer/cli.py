"""Command line: ohdeer predict PHOTOS [--meta CSV] [--locs CSV] --out predictions.csv [--submission submission.csv]"""
import argparse, json, sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog='ohdeer', description='Antler/age + ecological extras for Snapshot Wisconsin deer photos.')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('predict', help='predict every photo in a folder')
    p.add_argument('photos', help='folder of .jpg photos (searched recursively) or one photo')
    p.add_argument('--meta', help='CSV with filename + bbox_origin_x/y, bbox_width/height (+ camera_location_seq_no for burst grouping). Without it the whole frame is used.')
    p.add_argument('--locs', help='camera locations CSV (camera_location_seq_no, lat, long) -> sun elevation per photo')
    p.add_argument('--out', default='predictions.csv', help='full per-photo table')
    p.add_argument('--submission', help='also write the 3-column Kaggle submission.csv')
    p.add_argument('--fast', action='store_true', help='skip EVA02-L (about 4.5x faster on a T4, 1.8 macro-F1 points lower in our CV)')
    p.add_argument('--no-extras', action='store_true', help='skip season/light/snow/fawn/vigilance heads')
    p.add_argument('--device', default='auto', help='auto | cpu | cuda')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--weights', help='folder with model files (default: download v1.0 release to ~/.cache/ohdeer)')
    a = ap.parse_args(argv)
    from .predict import predict
    df = predict(a.photos, meta=a.meta, locs=a.locs, fast=a.fast, extras=not a.no_extras, device=a.device,
                 batch_size=a.batch_size, workers=a.workers, weights=a.weights, log=lambda m: print(m, file=sys.stderr))
    df.to_csv(a.out, index=False)
    if a.submission:
        df[['filename', 'antler_status', 'age_status']].to_csv(a.submission, index=False)
    print(json.dumps({'photos': len(df), 'seconds': round(df.attrs['seconds'], 1), 'out': a.out, 'needs_review': int(df.needs_review.sum())}))


if __name__ == '__main__':
    main()

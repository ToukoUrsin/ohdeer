"""Model weights: a local folder, or downloaded once from the GitHub release into ~/.cache/ohdeer."""
import os, urllib.request

RELEASE = 'https://github.com/ToukoUrsin/ohdeer/releases/download/v1.0/'
FILES = ['ohdeer.json', 'convnext_small_384.pt', 'convnext_small_384.json', 'head_main_eva02L.npz',
         'head_season.npz', 'head_light.npz', 'head_snow.npz', 'head_fawn_spots.npz', 'head_vigilant.npz']


def weights_dir(path=None):
    if path:
        return path
    d = os.environ.get('OHDEER_WEIGHTS') or os.path.expanduser('~/.cache/ohdeer/v1.0')
    os.makedirs(d, exist_ok=True)
    for f in FILES:
        p = os.path.join(d, f)
        if not os.path.exists(p):
            print('downloading', f)
            urllib.request.urlretrieve(RELEASE + f, p + '.part')
            os.replace(p + '.part', p)
    return d

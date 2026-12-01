"""Square crop around the deer bounding box (MegaDetector-style normalised x, y, w, h)."""
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True  # a few Snapshot Wisconsin JPEGs are truncated


def load_rgb(path):
    return Image.open(path).convert('RGB')


def crop_box(im, box, margin=0.15, size=None):
    """box = (x, y, w, h) in 0-1 image fractions. Returns a square crop with margin, padded black at edges."""
    W, H = im.size
    if box is None or any(v != v for v in box):  # no box -> whole frame
        x, y, w, h = 0.0, 0.0, 1.0, 1.0
    else:
        x, y, w, h = box
    x, y, w, h = x * W, y * H, w * W, h * H
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * (1 + 2 * margin)
    c = im.crop((int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2)))
    return c.resize((size, size), Image.BICUBIC) if size else c

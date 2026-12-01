"""Read the trail-camera metadata stamp (time, temperature, burst position) from JPEG EXIF."""
import re
from PIL import Image

def read_exif(path):
    ex = Image.open(path).getexif()
    make = str(ex.get(271, '')).strip('\x00 ')
    dt = str(ex.get(306, '')).strip('\x00 ') or None
    t = re.search(r'Temp\((-?\d+)\)', make)
    s = re.search(r'sequence \((\d+)/(\d+)\)', make)
    return {
        'exif_datetime': dt,
        'exif_hour': int(dt[11:13]) if dt and len(dt) >= 13 else None,
        'exif_temp_f': int(t.group(1)) if t else None,
        'burst_pos': int(s.group(1)) if s else None,
        'burst_len': int(s.group(2)) if s else None,
        'camera_model': str(ex.get(305, '')).strip('\x00 ') or None,
    }

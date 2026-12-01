"""Group photos into camera triggers (bursts): same camera location, taken within GAP seconds."""
import pandas as pd

def burst_ids(df, gap_s=60):
    """df needs camera_location_seq_no and exif_datetime ('YYYY:MM:DD HH:MM:SS'). Returns a Series of burst ids."""
    t = pd.to_datetime(df['exif_datetime'], format='%Y:%m:%d %H:%M:%S', errors='coerce')
    o = pd.DataFrame({'loc': df['camera_location_seq_no'].values, 't': t.values}, index=df.index).sort_values(['loc', 't'])
    new = (o['loc'] != o['loc'].shift()) | ((o['t'] - o['t'].shift()).dt.total_seconds().abs() > gap_s) | o['t'].isna()
    return new.cumsum().reindex(df.index).rename('burst')

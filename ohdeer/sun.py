"""Sun elevation (NOAA approximation, ~0.5 deg) from local camera time + camera coordinates."""
import math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

def sun_elevation(local_dt: datetime, lat: float, lon: float, tz: str = 'America/Chicago') -> float:
    if local_dt.tzinfo is None:
        local_dt = local_dt.replace(tzinfo=ZoneInfo(tz))
    u = local_dt.astimezone(timezone.utc)
    doy = u.timetuple().tm_yday
    hr = u.hour + u.minute / 60 + u.second / 3600
    g = 2 * math.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = 0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g)
    tst = hr * 60 + eqt + 4 * lon
    ha = math.radians(tst / 4 - 180)
    la = math.radians(lat)
    cz = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)
    return math.degrees(math.asin(max(-1, min(1, cz))))

def light_class(elev: float) -> str:
    """day: sun above horizon; twilight: 0 to -12 deg (civil+nautical); night: below -12 deg."""
    return 'day' if elev > 0 else ('twilight' if elev > -12 else 'night')

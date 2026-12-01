
# Silver labels for extras on a TRAINING-set sample (never test), from a vision LLM.
import sys, os, json, base64, io, random, concurrent.futures as cf
import pandas as pd
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import anthropic
D, OUT, N, MODEL = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
tr = pd.read_csv(D+'/Snapshot_WI-Oh_Deer_data-v2.csv')
s = tr.groupby('month', group_keys=False).apply(lambda g: g.sample(min(len(g), N//12+1), random_state=0)).head(N)
done = set()
if os.path.exists(OUT):
    for l in open(OUT): done.add(json.loads(l)['filename'])
c = anthropic.Anthropic()
Q = """You are labelling a trail-camera photo from Wisconsin for wildlife research. Answer ONLY with JSON:
{"deer_count": int (all deer visible, including partial),
 "snow_on_ground": true/false,
 "head_posture": "down" (feeding/sniffing ground) | "up_alert" (head raised, looking around or at camera) | "neutral" (walking/head level) — for the most prominent deer,
 "fawn_spots_visible": true/false (white spotted coat on any deer),
 "antler_velvet": true/false/null (null if no antlers visible),
 "image_problem": "none" | "blurry" | "obstructed" | "overexposed" | "dark"}"""
def one(fn):
    im = Image.open(f'{D}/Snapshot_WI-Oh_Deer_Photos/Deer/{fn}').convert('RGB'); im.thumbnail((1024,1024))
    b = io.BytesIO(); im.save(b, 'JPEG', quality=85)
    for a in range(4):
        try:
            r = c.messages.create(model=MODEL, max_tokens=300, messages=[{'role':'user','content':[
                {'type':'image','source':{'type':'base64','media_type':'image/jpeg','data':base64.b64encode(b.getvalue()).decode()}},
                {'type':'text','text':Q}]}])
            t = ''.join(x.text for x in r.content if getattr(x,'type','')=='text'); j = json.loads(t[t.index('{'):t.rindex('}')+1]); j['filename']=fn; j['model']=MODEL; return j
        except Exception as e:
            err = str(e)[:200]
    return {'filename': fn, 'error': err}
todo = [f for f in s.filename if f not in done]
with open(OUT,'a') as fo, cf.ThreadPoolExecutor(6) as ex:
    def safe(fn):
        try: return one(fn)
        except Exception as e: return {'filename': fn, 'error': str(e)[:200]}
    for j in ex.map(safe, todo):
        fo.write(json.dumps(j)+'\n'); fo.flush()
print('done', len(todo))

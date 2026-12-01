
import sys, pandas as pd, numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from sklearn.ensemble import HistGradientBoostingClassifier
D=sys.argv[1]; b=pd.read_csv(sys.argv[2])[['filename','b']]
C=['ADULT_ANTLERED','ADULT_ANTLERLESS','YOUNG_ANTLERLESS']
tr=pd.read_csv(D+'/Snapshot_WI-Oh_Deer_data-v2.csv').merge(b,on='filename')
y=(tr.age_status+'_'+tr.antler_status).map({c:i for i,c in enumerate(C)}).values
print('majority',f1_score(y,np.full(len(y),1),average='macro',labels=[0,1,2]))
sp=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(tr,y,tr.b))
# month prior (argmax of balanced class prob per month)
o=np.zeros(len(y),int)
for a,v in sp:
    t=pd.crosstab(tr.month.iloc[a],y[a]); t=t/ t.sum(0); o[v]=t.reindex(tr.month.iloc[v]).fillna(0).values.argmax(1)
print('month prior (balanced)',f1_score(y,o,average='macro'))
X=tr[['month','bbox_origin_x','bbox_origin_y','bbox_width','bbox_height','bbox_confidence','year']].values
o=np.zeros(len(y),int)
for a,v in sp:
    m=HistGradientBoostingClassifier(class_weight='balanced',max_iter=200).fit(X[a],y[a]); o[v]=m.predict(X[v])
print('GBM month+bbox',f1_score(y,o,average='macro'))

import json
import numpy as np

data={}
for row in map(json.loads, open("routes.trace")):
    if 'summary' not in row or row["summary"]["run"]<0: continue
    for tag,layers in row["details"][0]["routing"].items():
        assert len(set(z['total_steps'] for z in layers))==1
        x=np.array([z["ids"] for z in layers],dtype=np.uint16).transpose(1,0,2)
        assert x.shape==((256,40,36) if tag=='target' else (256,3,15))
        assert x.max() < (384 if tag=='target' else 128)
        key=tag+str(row["summary"]["prompt"])
        data[key]=x
        print(key,x.shape,np.mean(1+(np.diff(np.sort(x,axis=-1),axis=-1)!=0).sum(-1)))
np.savez_compressed('routes.npz',**data)

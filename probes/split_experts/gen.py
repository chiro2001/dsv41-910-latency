"""Generate local candidate slices from the EP8 path. No vLLM config changes."""
from pathlib import Path
import argparse
import sys
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'w4a8'))
import ep8gen as g
from ep8gen import change

def source(ep,cores):
    assert ep in (2,4,8) and cores in (20,24)
    width=2304*ep//8
    first=384//ep
    draft=128//ep
    d=change(g.dispatch(),'e==48',f'e=={first}')
    s=g.stream(cores)
    s=s[:s.index('    if (k==5120 && n==4608)')]
    u=[(64,5120,1024),(128,2560,512),(128,1024,512),(192,1280,256),
       (192,1024,256),(384,1024,128),(64,2560,512),(128,1280,256)]
    if width%128==0:
        u.extend([(256,1280,256),(256,1024,256)])
    if ep==2:
        v=[(128,576,192),(256,576,192),(320,576,192),(512,576,64),
           (640,576,64),(1024,192,64),(512,192,64),(320,192,192)]
    elif ep==4:
        v=[(128,1152,384),(256,1152,192),(320,1152,192),(512,576,64),
           (640,576,64),(1024,384,64),(512,384,128),(256,576,192)]
    else:
        v=[(128,2304,384),(256,1152,192),(320,1152,192),(512,576,64),
           (640,576,64),(1024,384,64),(512,384,128),(256,576,192)]
    for k,n,waves in [(5120,width*2,u),(width,5120,v)]:
        s+=f'    if (k=={k} && n=={n}) {{\n'
        for i,(w,sl,vk) in enumerate(waves):
            assert n%w==k%sl==sl%vk==vk%64==0 and w*sl<=384*1024 and w*vk<=64*1024
            s+=f'        if(width=={i}) {{ STREAM_LAUNCH({k},{n},{w},{sl},{vk}); }}\n'
        s+='    }\n'
    s+='}\n'
    end=(g.base/'ep8end.asc').read_text()
    end=change(end,'e==48',f'e=={first}')
    end=change(end,'T==6 ? 48 : 16',f'T==6 ? {first} : {draft}')
    return {'dispatch':d,'stream':s,'act':g.activate(),'sum':end}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--ep',type=int,required=True,choices=[2,4,8])
    parser.add_argument('--cores',type=int,required=True,choices=[20,24])
    args=parser.parse_args()
    folder=base/f'gen_{args.ep}_{args.cores}'
    folder.mkdir(exist_ok=True)
    for name,s in source(args.ep,args.cores).items():
        (folder/f'{name}.asc').write_text(s)
    print(g.src)

"""Read the local ModelSlim index and headers without loading tensor data."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import struct

DIMS=dict(hidden_size=5120,moe_intermediate_size=2304,num_hidden_layers=40,
          n_routed_experts=384,num_experts_per_tok=6,num_nextn_predict_layers=3,
          dspark_block_size=5,dspark_n_routed_experts=128,dspark_num_experts_per_tok=3)


def require(ok,why):
    if not ok:raise ValueError(why)


def header(file,names,engram=None):
    size=file.stat().st_size
    with file.open('rb') as f:
        raw=f.read(8)
        require(len(raw)==8,f'{file.name} has no safetensors header')
        length,=struct.unpack('<Q',raw)
        require(2<=length<=min(size-8,100_000_000),f'{file.name} truncated or Git LFS pointer')
        table=json.loads(f.read(length))
    missing=names-table.keys()
    require(not missing,f'{file.name} is missing {next(iter(missing),None)}')
    end=0
    for k,entry in table.items():
        if k=='__metadata__':continue
        lo,hi=entry['data_offsets']
        require(0<=lo<=hi<=size-8-length,f'truncated tensor in {file.name}: {k}')
        if engram and k in names and k in engram:
            dtype,nbytes=engram[k]
            require(entry.get('dtype')==dtype and hi-lo==nbytes,
                    f'Unexpected Engram storage for {k}, expected {dtype} {nbytes} bytes')
        end=max(end,hi)
    require(end+length+8==size,f'file size mismatch: {file.name}')
    return size


def check_keys(mapping,engram,quant=None):
    for part,layers,e in [('layers',40,384),('mtp',3,128)]:
        for i in range(layers):
            for j in range(e):
                for w in ('w1','w2','w3'):
                    key=f'{part}.{i}.ffn.experts.{j}.{w}.weight'
                    require(key in mapping,'Missing expert weight '+key)
                    if quant is not None:
                        require(quant.get(key)=='W4A8_DYNAMIC','Expected W4A8_DYNAMIC for '+key)
    for layer in engram:
        for name in ('weight','scale'):
            key=f'layers.{layer}.engram.embed.{name}'
            require(key in mapping,'Missing '+key)


def validate(root):
    root=Path(root).resolve(strict=True)
    def local(name):
        p=root/name
        require(not Path(name).is_absolute() and '..' not in Path(name).parts and
                p.resolve().is_relative_to(root),f'Path outside model mount: {name}')
        if not p.is_file():
            hint=' Reassemble and verify the split Engram files first.' if 'engram' in name else ''
            raise ValueError('Missing '+name+'.'+hint)
        return p
    config=local('config.json').read_bytes()
    body=json.loads(config)
    text=body.get('text_config',body)
    require(body.get('model_type')=='deepseek_v41','Expected DeepSeek V4.1 model_type')
    for k,v in DIMS.items():require(text.get(k)==v,f'Expected {k}={v}, got {text.get(k)}')
    require(text.get('engram_layer_ids')==[1,14] and text.get('engram_vocab_size')==16000000,
            'Expected full Engram config, not reduced tables')
    tokenizer=local('tokenizer.json').read_bytes()
    tokenizer_config=local('tokenizer_config.json').read_bytes()
    json.loads(tokenizer)
    json.loads(tokenizer_config)
    desc=local('quant_model_description.json').read_bytes()
    q=json.loads(desc)
    rotation=q.get('optional',{}).get('quarot',{}).get('rotation_map',{}).get('global_rotation')
    require(rotation,'Missing ModelSlim global rotation path')
    rotation_bytes=header(local(rotation),set())
    index=next((n for n in ('quant_model_weights.safetensors.index.json','model.safetensors.index.json')
                if (root/n).is_file()),None)
    require(index,'Missing safetensors index')
    raw=local(index).read_bytes()
    mapping=json.loads(raw)['weight_map']
    check_keys(mapping,text['engram_layer_ids'],q)
    engram={}
    for layer,rows in zip(text['engram_layer_ids'],text['engram_num_embeddings']):
        n=rows*text['engram_head_dim']
        engram[f'layers.{layer}.engram.embed.weight']=('I8',n)
        engram[f'layers.{layer}.engram.embed.scale']=('F32',n//32*4)
    require(len(engram)==4,'Incomplete Engram layout')
    shards=defaultdict(set)
    for k,name in mapping.items():
        require(name.endswith('.safetensors'),'Only local safetensors are accepted')
        shards[name].add(k)
    paths={k:local(k) for k in shards}
    sizes={k:header(paths[k],names,engram) for k,names in shards.items()}
    total=sum(sizes.values())
    require(total>450*2**30,'Checkpoint too small for full W4A8')
    return dict(index=index,keys=len(mapping),shards=len(shards),bytes=total,
                engram_bytes=sum(size for dtype,size in engram.values()),rotation_bytes=rotation_bytes,
                metadata_sha256=hashlib.sha256(config+desc+raw+tokenizer+tokenizer_config).hexdigest())

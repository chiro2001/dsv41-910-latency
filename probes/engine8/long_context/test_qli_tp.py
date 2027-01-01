"""纯 CPU 验证。模拟 TP8 的主机投票、设备聚合、主流依赖和 RPC 生命周期。"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from threading import Barrier
from types import SimpleNamespace as NS
import unittest

import numpy as np
import qli_tp as c
from test_qli_mixed import fixture



class Tensor(np.ndarray):
    def new_zeros(self,shape):
        return tensor(np.zeros(shape,self.dtype))
    def numel(self):
        return self.size
    def view_as(self,x):
        return self.reshape(x.shape)
    def is_contiguous(self):
        return self.flags.c_contiguous

    @property
    def device(self):
        return NS(type='npu')

    def cpu(self):
        return self

    def contiguous(self):
        return self

    def to(self,dtype):
        return self.astype(dtype)

    def add_(self,values):
        self[:] += values

    def copy_(self, values):
        self[:] = values


def tensor(x):
    return np.asarray(x).view(Tensor)


class World:
    def __init__(self):
        self.barrier = Barrier(8, timeout=15)
        self.slots = [None]*8

    def exchange(self, rank, kind, value):
        self.slots[rank] = (kind,value)
        self.barrier.wait()
        items = list(self.slots)
        self.barrier.wait()
        assert all(k == kind for k,_ in items)
        return [v for k,v in items]


def setup(world, rank, fault=None, controller=c.Controller):
    log = []
    def vote(peers,msg,group):
        log.append('vote')
        for dst, value in zip(peers, world.exchange(rank, 'vote', msg.copy())):
            dst.copy_(value)
    def gather(local,dim):
        assert dim==0
        cap=258*512
        packed=controller!=c.Controller
        if packed:
            assert local.shape in ((1,cap+264),(1,2*cap+264))
        else:
            assert local.shape==(258,512)
        log.append('gather')
        merged = tensor(np.concatenate(world.exchange(rank, 'gather', local)))
        if packed and rank==4 and fault in ('raw','ordered','lengths'):
            merged[0,{'raw':cap+264,'ordered':0,'lengths':cap}[fault]]+=1
        elif rank == 4 and fault == 'raw':
            merged[0,0], merged[0,1] = merged[0,1], merged[0,0]
        return merged

    def ids(positions):
        return tensor(((positions[:,None] + np.arange(512)) % 997).astype(np.int32))
    def qli(q,key,w,s,ks,topk,tile,**kw):
        assert kw['block_table'].shape[0]==(2 if rank==0 else 1)
        assert kw['block_table'][:,0].tolist()==([0,1] if rank==0 else [1])
        assert kw['metadata'].shape==(1024,)
        cu=kw['cu_seqlens_q'].tolist()
        end=kw['seqused_k']*2+kw['cmp_residual_k']
        pos=np.concatenate([np.arange(e-b+a,e) for a,b,e in zip(cu,cu[1:],end)])
        assert len(pos) in (254,256,258)
        assert np.array_equal(q[:,0,0],pos.astype(np.int8))
        assert log[-1] in ('ready','native_read')
        log.append('slice')
        return ids(pos)[:,None,:],None,None,None
    ops = NS(npu_quant_lightning_indexer_v3=qli)
    tp = NS(cpu_group='cpu',world_size=8,rank_in_group=rank,all_gather=gather)
    t = NS(ops=NS(_C_ascend=ops),int8=np.int8,int32=np.int32,int64=np.int64,float16=np.float16,
           float32=np.float32,inference_mode=lambda _:nullcontext(),
           distributed=NS(get_world_size=lambda g: 8,get_rank=lambda g:rank,all_gather=vote),
           npu=NS(synchronize=lambda:log.append('sync'),is_current_stream_capturing=lambda:False,
                  current_stream=lambda:NS(wait_event=lambda event:log.append('wait'))),
           tensor=lambda x,device,dtype:tensor(np.array(x,dtype=dtype)),
           empty=lambda n,device,dtype:tensor(np.empty(n,dtype=dtype)),
           empty_like=lambda x:tensor(np.empty_like(x)),
           zeros=lambda shape,device,dtype:tensor(np.zeros(shape,dtype=dtype)),
           arange=lambda n,device,dtype:tensor(np.arange(n,dtype=dtype)),
           stack=lambda xs:tensor(np.stack(xs)))
    t.cat=lambda data,dim=0:tensor(np.concatenate(data,axis=dim))
    t.index_select=lambda x,dim,index:tensor(np.take(x,index,axis=dim))
    def prepare(raw,pos,r,indices_output,lengths_output):
        assert r==2
        indices_output.copy_(np.sort(raw,axis=1))
        lengths_output[:] = 512
        if log[-1] == 'gather' and rank == 4:
            if fault == 'lengths':
                lengths_output[0,0] -= 1
            if fault == 'ordered':
                indices_output[0,0] += 1
        return indices_output
    indexer = NS(prepare_indexer_indices=prepare)
    storage = tensor(np.zeros((8,64,1,128),np.int8)), tensor(np.zeros((8,64,1,1),np.float16))
    class Dsa:
        def _select_sparse_indices(self,attn,positions,metadata,*,prepared_indexer):
            if self.role.layer_idx == 20:
                log.append('c1')
                return None
            if positions.shape != (2048,):
                log.append('tail')
                return None
            shared = attn.shared_state
            raw = ids(positions)
            result = indexer.prepare_indexer_indices(raw, positions,2,
                indices_output=shared.topk_indices, lengths_output=shared.topk_lengths)
            log.append('native_read')
            return result
        def _read_index_cache(self,attn,src):
            return storage,src
        def _can_use_mqa(self,prep,md):
            return False
    def ready(stage, identity):
        assert log[-1]=='wait' and stage=='index' and identity
        log.append('ready')
    dsa = NS(AscendDSAV41Impl=Dsa,DeviceMetadataStage=NS(INDEXER='index'),wait_for_device_metadata=ready)
    ctl = controller(t,tp,rank,dsa,indexer,lambda:True)
    impl = Dsa()
    impl.role = NS(layer_idx=2,is_index_source=True,is_kv_source=True,compress_ratio=2,
                   is_candidate_source=False,uses_candidate_filter=False)
    impl.topology = NS(candidate_topk_blocks=2048,candidate_block_size=8)
    shared = NS(topk_indices=tensor(np.empty((2048,512),np.int32)),
                topk_lengths=tensor(np.zeros((2048,1),np.int32)))
    attn = NS(indexer=NS(packed_cache_ops=None,compress_ratio=2,index_topk=512),shared_state=shared)
    def frame(start=0,last=True):
        pos = tensor(np.arange(start,start+2048))
        swa = NS(causal=True,num_reqs=1,num_actual_reqs=1,num_prefills=1,num_decodes=0,
                 num_decode_tokens=0,num_actual_tokens=2048,num_prefill_tokens=2048,
                 num_input_tokens=2048,max_query_len=2048)
        src = NS(**vars(swa),cache_kind='index_k',compress_ratio=2,storage_block_size=64,logical_block_size=128,
                 global_metadata=None,dcp_read_layout=None,max_cache_seq_len=(start+2048)//2,
                 query_start_loc=tensor(np.array([0,2048],np.int32)),
                 cache_seq_lens=tensor(np.array([(start+2048)//2],np.int32)),
                 cmp_residual=tensor(np.array([0],np.int32)),block_table=tensor(np.zeros((1,4105),np.int32)),
                 qli_metadata=tensor(np.empty(1024,np.int32)))
        cu=[0,6,2048]
        ends=[131079+start,2042+start]
        pos=tensor(np.concatenate([np.arange(e-b+a,e) for a,b,e in zip(cu,cu[1:],ends)]))
        vec=lambda d:tensor(np.array(d,np.int32))
        for md in (src,swa):
            md.num_actual_reqs=md.num_reqs=2
            md.num_decodes=1
            md.num_prefill_tokens=md.max_query_len=2042
            md.num_decode_tokens=6
        src.max_cache_seq_len=ends[0]//2
        src.query_start_loc=vec(cu)
        src.cache_seq_lens=vec([e//2 for e in ends])
        src.cmp_residual=vec([e%2 for e in ends])
        src.block_table=vec([[i]*4105 for i in (0,1)])
        src.qli_metadata=vec(fixture(cu,ends))
        if fault == 'positions' and rank == 4:
            pos[100] += 1
        md = NS(swa=swa,indexer=NS(cache=src))
        prep = NS(quantized_query=tensor(np.broadcast_to(pos.astype(np.int8)[:,None,None],(2048,32,128))),
                  query_scale=tensor(np.zeros((2048,32),np.float16)),
                  weights=tensor(np.zeros((2048,32),np.float32)),quantize_done='done')

        if fault == 'bad_shape' and rank == 3:
            prep.query_scale = prep.query_scale[:100]
        for i in (2,8,14,20):
            impl.role.layer_idx = i
            actual = impl._select_sparse_indices(attn,pos,md,prepared_indexer=prep)
            if i != 20:
                assert np.shares_memory(actual,shared.topk_indices)
                assert np.array_equal(actual[0],np.sort(ids(pos[:1])[0]))
                assert np.all(shared.topk_lengths == 512)
        if not last:
            return
        for i in (2,8,14):
            impl.role.layer_idx = i
            impl._select_sparse_indices(attn,pos[:6],md,prepared_indexer=prep)
    return ctl, log, frame


def simulate(modes, fault=None, batch=2, chunks=2, controller=c.Controller):
    world = World()
    def runner(rank):
        ctl, log, frame = setup(world,rank,fault,controller)
        groups = []
        for case,mode in enumerate(modes):
            log.clear()
            ctl.arm(c.spec(case,mode,chunks*2048//batch,batch))
            for k in range(chunks):
                frame(start=k*2048,last=k==chunks-1)
            result = ctl.seal(case)
            groups.append((json.loads(json.dumps(result)), list(log)))
        return groups
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(zip(*pool.map(runner,range(8))))



class MixedControllerTest(unittest.TestCase):
    def test_modes(self):
        modes=('control','check','on','on','control')
        for i,(mode,group) in enumerate(zip(modes,simulate(modes),strict=True)):
            reports=[r for r,_ in group]
            c.validate(reports,i,mode,2048,2)
            for r,log in group:
                self.assertEqual(r['plans'],0 if mode=='control' else 2)
                self.assertEqual(r['reused'],0 if mode=='control' else 4)
                self.assertEqual(r['mixed'],0 if mode=='control' else 6)
                self.assertEqual(log.count('native_read'),0 if mode=='on' else 6)
                self.assertEqual(log.count('gather'),0 if mode=='control' else 6)
                self.assertEqual(log.count('tail'),3)

    def test_bad_results(self):
        for field in ('raw','ordered','lengths'):
            group,=simulate(['check'],fault=field)
            with self.subTest(field=field),self.assertRaises(RuntimeError):
                c.validate([r for r,_ in group],0,'check',2048,2)

    def test_on_requires_check(self):
        with self.assertRaises(RuntimeError):
            simulate(['on'])


class LocalControllerTest(unittest.TestCase):
    def test_modes(self):
        import qli_local as post
        modes=('control','check','on','on','control')
        for i,(mode,group) in enumerate(zip(modes,simulate(modes,controller=post.Controller),strict=True)):
            reports=[r for r,log in group]
            self.assertTrue(post.validate(reports,i,mode,2048,2))
            if mode!='control':
                self.assertEqual(sum(r['sorted_rows'] for r in reports),2048*6)
                self.assertEqual(reports[0]['wire_words'],6*(258*512*(2 if mode=='check' else 1)+264))
                reports[4]['wire_words']-=1
                with self.assertRaises(RuntimeError):
                    post.validate(reports,i,mode,2048,2)

    def test_fields(self):
        import qli_local as post
        for fault in ('raw','ordered','lengths'):
            with self.subTest(fault=fault),self.assertRaises(RuntimeError):
                group,=simulate(['check'],fault,controller=post.Controller)
                post.validate([r for r,log in group],0,'check',2048,2)

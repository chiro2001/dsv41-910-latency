"""先按单片位置排序，再将索引与长度放入一个集合通信。"""
import qli_tp
from qli_tp import TP, TOPK, N, require
from qli_fast import _row_layout


def local_fields(t, local, pos, job, prepare, check):
    """本路只按真实查询位置排序，长度紧接索引。校验模式在末尾附原始得分顺序。"""
    v,pitch=job[:2]
    rows=v.rows
    cap=pitch*TOPK
    aligned=(pitch+7)//8*8
    words=cap+aligned+(cap if check else 0)
    require(local.shape==(pitch,TOPK) and local.dtype==t.int32
            and 0<rows<=pitch<=1024 and 0<=v.first<v.stop<=N
            and v.stop-v.first==rows and pos.shape==(N,), '局部后处理输入异常')
    allocate=t.empty if rows==pitch==aligned else t.zeros
    packet=allocate((1,words),dtype=t.int32,device=local.device)
    indices=packet[0,:rows*TOPK].reshape(rows,TOPK)
    lengths=packet[0,cap:cap+rows].reshape(rows,1)
    if check:
        packet[0,cap+aligned:cap+aligned+rows*TOPK].reshape(rows,TOPK).copy_(local[:rows])
    prepare(local[:rows],pos[v.first:v.stop],2,indices_output=indices,lengths_output=lengths)
    return packet


def unpack_fields(t, merged, job, dst, counts, check):
    """逐路移除长度对齐字与通信补齐行，两个平面按同一真实行号覆写原有缓冲。"""
    pitch,remap=job[1:3]
    cap=pitch*TOPK
    aligned=(pitch+7)//8*8
    words=cap+aligned+(cap if check else 0)
    require(merged.shape==(TP,words) and merged.dtype==t.int32 and merged.is_contiguous()
            and dst.shape==(N,TOPK) and counts.shape==(N,1) and dst.dtype==counts.dtype==t.int32
            and dst.is_contiguous() and counts.is_contiguous(),'聚合结果或目标缓冲异常')
    def copy(src,out,width):
        if remap is None:
            require(pitch*TP==N,'行数不一致')
            out.reshape(TP,pitch*width).copy_(src)
        else:
            require(remap.shape==(N,) and remap.dtype==t.int64,'补齐映射异常')
            value=t.index_select(src.reshape(TP*pitch,width),0,remap)
            out.copy_(value)
    copy(merged[:,:cap],dst,TOPK)
    copy(merged[:,cap:cap+pitch],counts,1)
    if check:
        raw=t.empty_like(dst)
        copy(merged[:,cap+aligned:],raw,TOPK)
        return raw
    return None


class Controller(qli_tp.Controller):
    tag='_c2_local_controller'

    def arm(self,trial):
        self.sorted_rows=self.wire_words=0
        return super().arm(trial)

    def report(self):
        return dict(super().report(),sorted_rows=self.sorted_rows,wire_words=self.wire_words)

    def aggregate(self,job,local,pos,dst,counts,check):
        packet=local_fields(self.t,local,pos,job,self.prepare,check)
        merged=self.tp.all_gather(packet,dim=0)
        self.gathers+=1
        self.sorted_rows+=job[0].rows
        self.wire_words+=packet.shape[1]
        return unpack_fields(self.t,merged,job,dst,counts,check),dst


def arm(worker,case,mode,length,batch=1):
    return qli_tp.arm(worker,case,mode,length,batch,controller=Controller,attr='_c2_local_rows_controller')


def seal(worker,case):
    return worker._c2_local_rows_controller.seal(case)


def validate(reports,case,mode,length,batch=1):
    qli_tp.validate(reports,case,mode,length,batch)
    import ast
    expected_rows=[0]*TP
    expected_words=0
    for text,times in reports[0]['hist'].items():
        cu=ast.literal_eval(text)
        require(type(cu) is tuple and cu[0]==0 and cu[-1]==N and type(times) is int and times>0
                and all(type(a) is int and a<b for a,b in zip(cu,cu[1:])), '控件形状错误')
        cuts,pitch,_=_row_layout(cu)
        for i in range(TP):
            expected_rows[i]+=times*(cuts[i+1]-cuts[i])
        expected_words+=times*(pitch*TOPK*(2 if mode=='check' else 1)+(pitch+7)//8*8)
    require(all(r['sorted_rows']==expected_rows[r['rank']] and r['wire_words']==expected_words
                for r in reports),'局部排序行数或聚合长度错误')
    if mode!='control' and batch==1:
        require(length%N==0 and all(r['layers']==[length//N]*3 and not r['mixed'] for r in reports),
                '单请求覆盖不足')
    return True

"""A separate, untimed diagnostic for actual per-step expert footprints."""
import torch
import torch.nn.functional as F


def install():
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41MoE
    prev=DeepseekV41MoE.forward

    def forward(self, hidden_states, *args, **kw):
        if hidden_states.shape[0] in (5,6):
            if not hasattr(self,'_lx_probe') or self._lx_probe.shape!=hidden_states.shape:
                self._lx_probe=torch.empty_like(hidden_states)
            self._lx_probe.copy_(hidden_states)
        return prev(self,hidden_states,*args,**kw)

    DeepseekV41MoE.forward=forward


def report(r):
    out={}
    for tag,model in [('target',r.model),('draft',getattr(r.speculator,'model',None))]:
        if model is None:continue
        stats=[]
        for name,m in model.named_modules():
            if not hasattr(m,'_lx_probe'):continue
            x=m._lx_probe.float().cpu()
            if m.hash:
                stats.append({'name':name,'hash':True})
                continue
            w=m.gate.weight.float().cpu()
            if x.size(-1)!=w.shape[-1]:w=w.T
            scores=F.softplus(F.linear(x,w)).sqrt()+m.gate.e_score_correction_bias.float().cpu()
            k=6 if tag=='target' else 3
            ids=scores.topk(k,dim=-1).indices
            stats.append(dict(name=name,x_std=float(x.std()),x_same=bool((x[0]==x[-1]).all()),
                              unique=int(ids.unique().numel()),ids=ids.tolist()))
        out[tag]=stats
    return out

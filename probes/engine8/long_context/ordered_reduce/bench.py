"""七种实测路径的运算体。调用方提供后端和通信组，模块没有设备初始化入口。"""
if __package__:
    from . import checks as c
else:
    import checks as c

HALF,FULL,WIDTH=c.HALF,c.FULL,c.WIDTH


class Paths:
    def __init__(self,t,dist,group):
        self.t,self.dist,self.group=t,dist,group

    def reduce(self,x):
        self.dist.all_reduce(x,op=self.dist.ReduceOp.SUM,group=self.group)
        return x

    def run(self,arm,x):
        # 只有 split_ip 允许写原始输入。其余路径返回独立连续张量。
        if arm==c.REF:
            a=self.reduce(x[:HALF].clone())
            b=self.reduce(x[HALF:].clone())
            return self.t.cat((a,b),dim=0)
        if arm==c.INPLACE or arm==c.COPY:
            z=x if arm==c.INPLACE else x.clone()
            self.reduce(z[:HALF])
            self.reduce(z[HALF:])
            return z
        if arm==c.FULL_AR:
            return self.reduce(x.clone())
        k=c.PARTS[arm]
        # 扁平化每段的有效连续载荷，交换「半块」和「段」两个维度。
        z=x.view(2,k,-1).transpose(0,1).contiguous().view(FULL,WIDTH)
        self.reduce(z)
        return z.view(k,2,-1).transpose(0,1).contiguous().view(FULL,WIDTH)

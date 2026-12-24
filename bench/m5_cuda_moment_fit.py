"""CUDA moment-aware code selection, coordinate sweep and sensitivity ranking."""
import torch
import check_m5_cuda_panel as gpu


def gram(x):
    blocks = x.reshape(len(x),-1,32).transpose(0,1)
    g = (blocks.transpose(1,2)@blocks)*(.5/len(x))
    d = g.diagonal(dim1=1,dim2=2)
    d.add_(.5*d+.5*d.mean())
    return g


def select(codes,levels,books,g):
    nearest = (books[:,:,None]-levels).abs().argmin(1)
    residual = levels-books[torch.arange(16)[:,None],nearest]
    blocks = codes.reshape(-1,len(g),32).transpose(0,1).int().contiguous()
    best = torch.full(blocks.shape[:2],torch.inf)
    sel = torch.zeros_like(best,dtype=torch.long)
    for k in range(16):
        err = residual[k][blocks]
        score = ((err@g)*err).sum(2)
        sel = torch.where(score<best,k,sel)
        best = torch.minimum(best,score)
    chosen = books[sel]
    idx = nearest[sel[:,:,None],blocks]
    err = levels[blocks]-chosen.gather(2,idx)
    for j in range(32):
        dot = (err*g[:,None,:,j]).sum(2,keepdim=True)
        delta = chosen-chosen.gather(2,idx[:,:,j:j+1])
        change = delta*(delta*g[:,None,j,j,None]-2*dot)
        value,where = change.min(2)
        take = value<0
        err[:,:,j] -= torch.where(take,delta.gather(2,where[:,:,None]).squeeze(2),0.)
        idx[:,:,j] = torch.where(take,where,idx[:,:,j])
    final = ((err@g)*err).sum(2)
    if not torch.isfinite(final).all() or (final>best*1.0001+1e-5).any():
        raise ValueError("coordinate objective increased")
    return sel.T.flatten(),idx.transpose(0,1).reshape(-1,32),final.T.flatten()


def calibrator(store,trace="calwide"):
    from check_m5_cuda_gain import wide_data
    import json
    z,_,_ = wide_data(gpu.load("reserve_plan"),include_headers=True,trace=trace)
    model = gpu.Model(store,json.loads((gpu.ROOT/"params.json").read_bytes()))
    gx = gram(z)
    def calibrate(codes,books,original,factors):
        w1,w2 = [x.reshape(shape) for x,shape in zip((original*factors).chunk(2),gpu.codec.SHAPES,strict=True)]
        pre = z@w1.T
        hidden = gpu.ref.mxfp8_dynamic(model.relu2(pre))
        t = torch.tanh(pre/model.clamp)
        gain = (2*model.clamp*t.relu()*(1-t.square())).square().mean(0)*w2.square().sum(0)
        a,b = codes.chunk(2)
        s1,q1,l1 = select(a,store.grid,books,gx)
        s2,q2,l2 = select(b,store.grid,books,gram(hidden))
        l1 *= (.25*gain.mean()+.75*gain).repeat_interleave(24)
        loss = torch.cat((l1,l2))*factors.flatten().square()
        if not torch.isfinite(loss).all():
            raise ValueError("invalid ranking")
        return torch.cat((s1,s2)),torch.cat((q1,q2)),loss
    return calibrate

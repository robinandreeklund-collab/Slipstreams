"""Accept W1 changes only for 32-channel blocks improving actual MXFP8 activations."""
from check_m5_cuda_pregain import gpu,torch,solve_pre,main


def solve_block(model,z,mixed,original,regularization):
    q=solve_pre(model,z,mixed,original,regularization)
    def forward(w):
        return gpu.ref.mxfp8_dynamic(model.relu2(z@w.T))
    target=forward(original)
    def error(w):
        return (forward(w)-target).square().reshape(-1,128,32).sum((0,2))
    before=error(mixed)
    after=error(mixed*(1+q.float()[:,None]/1024))
    use=after<before
    filtered=torch.where(use.repeat_interleave(32),q,0)
    actual=error(mixed*(1+filtered.float()[:,None]/1024))
    if not torch.equal(actual,torch.minimum(before,after)):
        raise ValueError("MXFP8 block independence failed")
    return filtered


if __name__=="__main__":
    main("preblock",solve_block)

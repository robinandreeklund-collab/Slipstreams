"""Cold expert traffic only. No compute or reusable cache claim."""
import ctypes as ct
import json
from pathlib import Path
import sys
import torch
import check_m5_cuda_panel as gpu
from check_m5_cuda_jointrank import extra


def test(layer,stage,project=False,cold=False,exact=False,wide=None):
    store = gpu.Store({"records":{}})
    model = gpu.Model(store,json.loads((gpu.ROOT/"params.json").read_bytes()))
    if wide is None:
        z,r,_ = extra(layer)
    else:
        from check_m5_cuda_gain import wide_data
        z,r,_ = wide_data(gpu.load("reserve_plan"),True,"cal65" if layer==65 else "calwide")
    n = 64
    step = 3342336
    pre = 1769472
    host = torch.empty((n,step),device="cpu",dtype=torch.uint8,pin_memory=True)
    if exact:
        dense = torch.empty_like(host,pin_memory=True)
    dst = torch.empty_like(host,device="cuda")
    h = torch.empty(n,4096)
    if project:
        tmp = torch.empty_like(dst) if exact else torch.empty(n,64,768)
        out = torch.empty(n,768)
        reference = torch.empty_like(out)
    indices = torch.linspace(0,r.numel()-1,n).round().long()
    if wide is not None:
        indices = torch.linspace(0,r.numel()-1,n*8).round().long()[wide::8]
    inputs = z[indices//10].contiguous()
    experts = r.flatten()[indices].tolist()
    for i,e in enumerate(experts):
        if i%16==0:
            gpu.check()
        name = f"layers.{layer-1}"
        a,b = store.expert(name,e)
        x = z[indices[i]//10].view(1,-1)
        h[i] = gpu.ref.mxfp8_dynamic(model.relu2(x@a.T))[0]
        if project:
            reference[i] = h[i]@b.T
        def raw(k):
            return gpu.upload(store.raw(f"{name}.experts.{e}."+k)[0]).view(torch.uint8)
        row = torch.cat([raw(k).flatten() for k in ("w1.weight","w1.weight_scale","w2.weight_scale")]+
                        [raw("w2.weight").reshape(768,2048).T.flatten()])
        host[i].copy_(row)
        if exact:
            dense[i].copy_(torch.cat([raw(k).flatten() for k in ("w1.weight","w1.weight_scale","w2.weight","w2.weight_scale")]))
    if not torch.isfinite(h).all():
        raise ValueError("nonfinite")
    mask = h.reshape(n,2048,2).ne(0).any(2)
    stream = torch.cuda.current_stream().cuda_stream
    def call(i,count,mode):
        args = (tmp.data_ptr(),out[i].data_ptr()) if project else ()
        if cold:
            args += (inputs[i].data_ptr(),)
        src = dense if exact and mode==0 else host
        rc = stage(src[i].data_ptr(),dst[i].data_ptr(),h[i].data_ptr(),count,mode,stream,*args)
        if rc:
            raise RuntimeError(f"stage {rc}")
    ref = host.to("cuda")
    def verify(mode):
        sentinel = 173 if wide is None else 255-31*wide
        dst.fill_(sentinel)
        call(0,n,mode)
        if cold:
            if mode==0:
                mask.copy_(h.reshape(n,2048,2).ne(0).any(2))
                for i,e in enumerate(experts):
                    if i%16==0:
                        gpu.check()
                    _,b = store.expert(f"layers.{layer-1}",e)
                    reference[i] = h[i]@b.T
            elif not torch.equal(mask,h.reshape(n,2048,2).ne(0).any(2)):
                raise ValueError("mask drift")
        expected = dense.to("cuda") if exact and mode==0 else ref.clone()
        if mode==2:
            expected[:,pre:].fill_(sentinel)
        elif mode:
            expected[:,pre:].view(n,2048,768).masked_fill_(~mask[:,:,None],sentinel)
        torch.cuda.synchronize()
        if not torch.equal(dst,expected):
            raise ValueError("transfer mismatch")
    modes = (0,1,2) if project and not exact else (0,1)
    for mode in modes:
        verify(mode)
        if project:
            if mode==0:
                baseline = out.clone()
                torch.testing.assert_close(out,reference,atol=2e-5,rtol=2e-5)
            elif not torch.equal(out,baseline):
                raise ValueError("projection mismatch")
    times = {}
    for batch in (1,4,8):
        rows = [[] for _ in modes]
        for mode in (modes+modes[::-1])*3:
            gpu.check()
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(torch.cuda.current_stream()):
                start.record()
                for i in range(0,n,batch):
                    call(i,batch,mode)
                end.record()
            end.synchronize()
            if project and not torch.equal(out,baseline):
                raise ValueError("batch mismatch")
            rows[mode].append(start.elapsed_time(end)*1000/n)
        times[batch] = rows
    return dict(experts=experts,bytes_per_visit=step,skipped_bytes=int((~mask).sum())*768,
                us_per_expert=times,max_abs=float((baseline-reference).abs().max()) if project else None)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    stage = ct.CDLL(str((gpu.LAB/"w2stage.dll").resolve())).stage
    stage.argtypes = [ct.c_void_p]*3+[ct.c_int]*2+[ct.c_void_p]
    with torch.inference_mode(),torch.device("cuda"):
        rows = {layer:test(layer,stage) for layer in (65,67)}
    with Path("bench/m5_stream_cuda_w2stage.json").open("x") as f:
        json.dump(rows,f,indent=2,allow_nan=False)
        f.write("\n")

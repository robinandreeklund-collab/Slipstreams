"""Cold expert traffic only. No compute or reusable cache claim."""
import ctypes as ct
import json
from pathlib import Path
import sys
import torch
import check_m5_cuda_panel as gpu
from check_m5_cuda_jointrank import extra


def test(layer,stage):
    store = gpu.Store({"records":{}})
    model = gpu.Model(store,json.loads((gpu.ROOT/"params.json").read_bytes()))
    z,r,_ = extra(layer)
    n = 64
    step = 3342336
    pre = 1769472
    host = torch.empty((n,step),device="cpu",dtype=torch.uint8,pin_memory=True)
    dst = torch.empty_like(host,device="cuda")
    h = torch.empty(n,4096)
    indices = torch.linspace(0,r.numel()-1,n).round().long()
    experts = r.flatten()[indices].tolist()
    for i,e in enumerate(experts):
        if i%16==0:
            gpu.check()
        name = f"layers.{layer-1}"
        a,b = store.expert(name,e)
        x = z[indices[i]//10].view(1,-1)
        h[i] = gpu.ref.mxfp8_dynamic(model.relu2(x@a.T))[0]
        def raw(k):
            return gpu.upload(store.raw(f"{name}.experts.{e}."+k)[0]).view(torch.uint8)
        row = torch.cat([raw(k).flatten() for k in ("w1.weight","w1.weight_scale","w2.weight_scale")]+
                        [raw("w2.weight").reshape(768,2048).T.flatten()])
        host[i].copy_(row)
    if not torch.isfinite(h).all():
        raise ValueError("nonfinite")
    mask = h.reshape(n,2048,2).ne(0).any(2)
    stream = torch.cuda.current_stream().cuda_stream
    def call(i,count,mode):
        rc = stage(host[i].data_ptr(),dst[i].data_ptr(),h[i].data_ptr(),count,mode,stream)
        if rc:
            raise RuntimeError(f"stage {rc}")
    ref = host.to("cuda")
    def verify(mode):
        dst.fill_(173)
        call(0,n,mode)
        expected = ref.clone()
        if mode:
            expected[:,pre:].view(n,2048,768).masked_fill_(~mask[:,:,None],173)
        torch.cuda.synchronize()
        if not torch.equal(dst,expected):
            raise ValueError("transfer mismatch")
    for mode in (0,1):
        verify(mode)
    times = {}
    for batch in (1,4,8):
        rows = [[],[]]
        for mode in (0,1,1,0)*3:
            gpu.check()
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(torch.cuda.current_stream()):
                start.record()
                for i in range(0,n,batch):
                    call(i,batch,mode)
                end.record()
            end.synchronize()
            rows[mode].append(start.elapsed_time(end)*1000/n)
        times[batch] = rows
    return dict(experts=experts,bytes_per_visit=step,skipped_bytes=int((~mask).sum())*768,
                us_per_expert=times)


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

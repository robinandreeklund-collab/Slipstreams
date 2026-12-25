"""MXFP4-only static/dynamic split sweep, fixed 144-slot weight budget."""
import ctypes
import json
from pathlib import Path
import statistics
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_expand import Expand
from check_m5_cuda_jointrank import extra
from check_m5_cuda_overlap import reference
from check_m5_cuda_pairpanel import candidate


def run(layer=67,control_mode=False,second=True):
    store = candidate(layer)
    ex = Expand(store)
    if second:
        z,r,w = extra(layer)
    else:
        from check_m5_cuda_gain import wide_data
        z,r,w = wide_data(gpu.load("reserve_plan"),True,"calwide" if layer==67 else "cal65")
    trace,order = r.sort(1)
    w = w.gather(1,order).contiguous()
    n = len(z)
    stride = gpu.codec.N//2+gpu.codec.N//32
    if n!=(842 if second else 843) or trace.min()<0 or trace.max()>=512 or (trace.diff(dim=1)<=0).any():
        raise ValueError("invalid test trace")
    stream = torch.cuda.current_stream()
    copy = torch.cuda.Stream()
    dll = ctypes.CDLL(str((gpu.LAB/"m5_stream_split.dll").resolve()))
    ptr = ctypes.c_void_p
    plan = dll.make_split
    plan.argtypes = [ptr,ctypes.c_int,ctypes.c_int]+[ptr]*4
    fn = dll.project_split
    fn.argtypes = [ptr]*2+[ctypes.c_int]*2+[ptr]*10
    control = dll.project_linked
    control.argtypes = [ptr]*2+[ctypes.c_int]*3+[ptr]*10
    host = torch.empty(512,stride,device="cpu",dtype=torch.uint8,pin_memory=True)
    for e in range(512):
        if e%16==0:
            gpu.check()
        host[e].copy_(torch.frombuffer(bytearray(ex.frame(store.mixed_prefix,e,False)),dtype=torch.uint8))
    full = host.to("cuda")
    if ((full[:,:gpu.codec.N//32]==0)|(full[:,:gpu.codec.N//32]==255)).any():
        raise ValueError("exponent range")
    pool = torch.empty(144,stride,dtype=torch.uint8)
    x = z[:,None,:].expand(-1,10,-1).contiguous()
    h = torch.empty(n,10,4096)
    y = torch.empty(n*11,768)
    counts = torch.full((n,),10,device="cpu",dtype=torch.int32)
    ids = trace.int().contiguous()
    args = [counts,counts,ids,full,full,pool,x,w,h,y]
    if control(stream.cuda_stream,copy.cuda_stream,0,0,n,*[a.data_ptr() for a in args]):
        raise RuntimeError("resident control")
    drift = reference(store,z,trace,w,False,[h,y])
    ref = y.clone()
    del full,args
    policy = gpu.load("cuda_momentprotect" if layer==67 else "cuda_protect65")
    keep = sorted(range(512),key=lambda e:-policy["scores"][e])[:134]
    modes = (10,24,48,80,112,144)
    cases = {}
    for cap in modes:
        gpu.check()
        fixed = 144-cap
        rank = torch.arange(512,dtype=torch.int32)
        hot = torch.zeros(512,dtype=torch.bool)
        if fixed:
            rank[keep[:fixed]] = torch.arange(fixed,dtype=torch.int32)
            hot[keep[:fixed]] = True
        mask = hot[trace]
        perm = (~mask).int().argsort(dim=1,stable=True)
        cold = ~mask.gather(1,perm)
        table = rank[trace.gather(1,perm)].contiguous()
        sizes = mask.sum(1).int().contiguous()
        slots,cmd = torch.empty_like(ids),torch.empty_like(ids)
        if plan(stream.cuda_stream,cap,n,sizes.data_ptr(),table.data_ptr(),slots.data_ptr(),cmd.data_ptr()):
            raise RuntimeError("LRU plan")
        miss = cmd>=0
        if ((slots<0).any() or (slots[cold]>=cap).any() or (slots[~cold]>=fixed).any()
                or not torch.equal(cmd[miss]%512,table[miss]) or (cmd[~cold]!=-1).any()
                or not torch.equal(cmd[miss]//512,slots[miss])):
            raise ValueError("invalid plan")
        cases[cap] = (sizes.cpu(),cmd.cpu(),slots,w.gather(1,perm).contiguous(),perm,
                      dict(fixed=fixed,misses=int(miss.sum()),hits=int(cold.sum()-miss.sum())))
    # Keep one persistent pool. Reset staging logically on each replay.
    for j,e in enumerate(keep):
        pool[j].copy_(host[e])
    # Different splits share the initial static prefix. Restore it outside
    # timing when a preceding larger cache may have overwritten that prefix.
    def prepare(cap):
        for j,e in enumerate(keep[:144-(cap or 10)]):
            pool[j].copy_(host[e],non_blocking=True)
    def launch(cap):
        sizes,commands,slots,weights,_,_ = cases[cap]
        cap = cap or 10
        args = [sizes,commands,slots,pool,host,pool[144-cap:],x,weights,h,y]
        rc = fn(stream.cuda_stream,copy.cuda_stream,cap,n,*[v.data_ptr() for v in args])
        if rc:
            copy.synchronize()
            raise RuntimeError(f"CUDA launch {rc}")
    if control_mode:
        # Same order and same 134 static records as the 10-slot LRU,
        # but every requested nonresident record is recopied.
        sizes,_,_,weights,perm,meta = cases[10]
        table = trace.gather(1,perm).int().contiguous()
        lookup = torch.arange(512,dtype=torch.int32)
        lookup[keep] = torch.arange(134,dtype=torch.int32)
        raw_ids = lookup[table.long()]
        counts = sizes.to("cuda")
        dynamic = torch.arange(10)[None,:]>=counts[:,None]
        # The serialized/overlap control does not index the stage via ids.
        # Dense source IDs must be below 380 in the old ABI. Use the
        # exact same indexed kernel as cache mode and force every miss.
        offsets = (torch.arange(10,dtype=torch.int32)[None,:]-counts[:,None])
        slots = torch.where(dynamic,offsets,raw_ids)
        commands = torch.where(dynamic,512*offsets+table,-1).int().cpu()
        cases[0] = (sizes,commands,slots,weights,perm,
                    dict(fixed=134,misses=int(dynamic.sum()),hits=0))
        modes = (0,*modes)
    for cap in modes:
        gpu.check()
        prepare(cap)
        pool[144-(cap or 10):].fill_(255)
        y.fill_(torch.nan)
        launch(cap)
        perm = cases[cap][4]
        sorted_y = y[:n*10].view(n,10,768).gather(1,perm.argsort(1)[:,:,None].expand(-1,-1,768))
        err = float((ref[n*10:]-y[n*10:]).double().norm()/ref[n*10:].double().norm())
        if not torch.equal(sorted_y.view(torch.int32),ref[:n*10].view(torch.int32).view_as(sorted_y)) or not err<1e-6:
            raise ValueError("cache altered expert output")
        cases[cap][-1]["weighted_relative_l2"] = err
        print(cap,cases[cap][-1],flush=True)
    gpu.check()
    timers = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples = {c:[] for c in modes}
    for t in range(12):
        gpu.check()
        for j in range(len(modes)):
            cap = modes[(t+j)%len(modes)]
            prepare(cap)
            timers[0].record(stream)
            launch(cap)
            timers[1].record(stream)
            timers[1].synchronize()
            samples[cap].append(timers[0].elapsed_time(timers[1])*1000/n)
    return dict(layer=layer,device=torch.cuda.get_device_name(),positions=n,calls=10*n,bytes=pool.numel(),
                drift=drift,policies={c:cases[c][-1] for c in modes},
                median_us={c:statistics.median(v) for c,v in samples.items()},samples_us=samples)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.25)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        arg = sys.argv[2] if len(sys.argv)>2 else ""
        if arg=="repeat":
            result = [run(67,True),run(65,True,False),run(67,True,False)]
        else:
            result = run(65 if arg=="65" else 67,arg=="65")
    tag = "splitrepeat" if arg=="repeat" else "split65" if arg=="65" else "split"
    print([x["median_us"] for x in result] if arg=="repeat" else result["median_us"],flush=True)
    with Path(f"bench/m5_stream_cuda_{tag}.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")

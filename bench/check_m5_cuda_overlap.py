"""Replay all 8430 projections pairs, no lookahead, equal 132-expert resident set."""
import ctypes
import json
from pathlib import Path
import statistics
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_expand import Expand
from check_m5_cuda_pairpanel import candidate,digest
from check_m5_cuda_rotate import schedules


def reference(store,x,ids,weights,mixed,outputs):
    # Independent batched Torch CUDA reference for every routed call.
    store.hybrid = mixed
    model = gpu.Model(store,json.loads((gpu.ROOT/"params.json").read_bytes()))
    y = torch.zeros(len(ids),10,768)
    h = torch.zeros(len(ids),10,4096)
    for i,e in enumerate(ids.unique().tolist()):
        if i%16==0:
            gpu.check()
        rows,slots = torch.where(ids==e)
        w1,w2 = store.expert(store.mixed_prefix,e)
        hidden = gpu.ref.mxfp8_dynamic(model.relu2(x[rows]@w1.T))
        h[rows,slots] = hidden
        y[rows,slots] = hidden@w2.T
    total = (y*weights[:,:,None]).sum(1)
    actual = outputs[1][:10*len(ids)].view_as(y)
    reduced = outputs[1][10*len(ids):]
    def relative(a,b):
        return float((a-b).double().norm()/b.double().norm())
    # FMA vs sum over sorted hot/cold slots, same kernel outputs.
    reduction = relative(reduced,(actual*weights[:,:,None]).sum(1))
    result = dict(activation=relative(outputs[0],h),projection=relative(actual,y),
                  weighted=relative(reduced,total),reduction=reduction)
    print("relative L2",mixed,result,flush=True)
    if not (reduction<1e-6 and all(0<=v<.005 for v in result.values())):
        raise ValueError("linked numerical drift")
    return result


def run(linked=False,lru=False):
    store = candidate(67)
    ex = Expand(store)
    if linked:
        from check_m5_cuda_jointrank import extra
        z,trace,weights = extra(67)
        keep = gpu.load("cuda_momentprotect")["keep"]
        store.records = {e:r for e,r in gpu.load("cuda_momentpack")["experts"].items() if int(e) not in keep}
        if digest(store.records)!=gpu.load("cuda_momentprotect")["records_sha256"] or len(z)!=842:
            raise ValueError("linked trace")
    else:
        trace = schedules()["recorded"]
        keep = gpu.load("cuda_layerprotect")["keep"]
    is_hot = torch.isin(trace,torch.tensor(keep))
    reorder = (~is_hot).int().argsort(dim=1,stable=True)
    sorted_ids = trace.gather(1,reorder)
    counts = is_hot.sum(1).int().contiguous().cpu()
    cold_ids = sorted(map(int,store.records))
    sent = sorted_ids[~is_hot.gather(1,reorder)].unique().tolist()
    if (not linked and (len(keep)!=132 or len(sent)!=207 or int((~is_hot).sum())!=1582)) or not set(sent)<=set(cold_ids):
        raise ValueError("unexpected calibration trace")
    remap = torch.full((512,),-1,dtype=torch.int32)
    remap[keep] = torch.arange(len(keep),dtype=torch.int32)
    remap[sent] = torch.arange(len(sent),dtype=torch.int32)
    ids = remap[sorted_ids.long()].contiguous()
    if not ((ids>=0)&(ids<torch.where(is_hot.gather(1,reorder),len(keep),len(sent)))).all():
        raise ValueError("invalid index")
    host_ids = ids.cpu()
    layer = gpu.load("cuda_momentpack")
    strides = [layer[k]//512 for k in ("raw_bytes","resident_bytes")]
    hot = torch.empty(len(keep),strides[0],dtype=torch.uint8)
    host = [torch.empty(len(sent),n,device="cpu",dtype=torch.uint8,pin_memory=True) for n in strides]
    stage = [torch.empty(10,n,dtype=torch.uint8) for n in strides]
    for buf,experts,mixed in ((hot,keep,False),(host[0],sent,False),(host[1],sent,True)):
        for j,e in enumerate(experts):
            if j%16==0:
                gpu.check()
            raw = ex.frame(store.mixed_prefix,e,mixed)
            buf[j].copy_(torch.frombuffer(bytearray(raw),dtype=torch.uint8))
    resident = [x.to("cuda") for x in host]
    for buf in [hot,*resident]:
        scales = buf[:,:gpu.codec.N//32]
        if ((scales==0)|(scales==255)).any():
            raise ValueError("fast path exponent")
    torch.manual_seed(127)
    if linked:
        inputs = [z[:,None,:].expand(-1,10,-1).contiguous(),weights.gather(1,reorder).contiguous()]
        outputs = [torch.empty(len(trace),10,4096),torch.empty(len(trace)*11,768)]
    else:
        inputs = [torch.randn(10,k) for k in (768,4096)]
        outputs = [torch.empty(len(trace),10,k) for k in (4096,768)]
    stream = torch.cuda.current_stream()
    copy = torch.cuda.Stream()
    name = "m5_stream_linked.dll" if linked else "m5_stream_overlap.dll"
    if lru:
        name = "m5_stream_lru.dll"
    dll = ctypes.CDLL(str((gpu.LAB/name).resolve()))
    fn = dll.project_linked if linked else dll.project_overlap
    drift = []
    ptr = ctypes.c_void_p
    fn.argtypes = [ptr]*2+[ctypes.c_int]*3+[ptr]*10
    fn.restype = ctypes.c_int
    policy = {}
    if lru:
        plan = dll.make_lru10
        plan.argtypes = [ptr,ctypes.c_int]+[ptr]*4
        plan.restype = ctypes.c_int
        sizes = counts.to("cuda")
        slots,cmd = torch.empty_like(ids),torch.empty_like(ids)
        if plan(stream.cuda_stream,len(ids),sizes.data_ptr(),ids.data_ptr(),slots.data_ptr(),cmd.data_ptr()):
            raise RuntimeError("CUDA LRU plan failed")
        cold = ~is_hot.gather(1,reorder)
        miss = cmd>=0
        if (not torch.equal(slots[~cold],ids[~cold]) or (slots[cold]<0).any() or (slots[cold]>=10).any()
                or (cmd[~cold]!=-1).any() or (cmd<-1).any() or not torch.equal(cmd[miss]%512,ids[miss])
                or not torch.equal(cmd[miss]//512,slots[miss])):
            raise ValueError("invalid LRU schedule")
        commands = cmd.cpu()
        policy = dict(slots=10,misses=int(miss.sum()),hits=int(cold.sum()-miss.sum()),
                      per_position_plan_timed=False)
    def launch(i,mode):
        src = resident[i] if mode==0 else host[i]
        args = [counts,commands if mode==3 else host_ids,slots if mode==3 else ids,
                hot,src,stage[i],*inputs,*outputs]
        rc = fn(stream.cuda_stream,copy.cuda_stream,3*i,mode,len(trace),*[a.data_ptr() for a in args])
        if rc:
            copy.synchronize()
            raise RuntimeError(f"CUDA overlap {rc}")
    for i in (0,1):
        gpu.check()
        launch(i,0)
        if linked:
            drift.append(reference(store,z,sorted_ids,inputs[1],bool(i),outputs))
        ref = [x.clone() for x in outputs]
        if not all(torch.isfinite(x).all() for x in ref):
            raise ValueError("nonfinite reference")
        for mode in ((2,3) if lru else (1,2)):
            stage[i].fill_(255)
            for x in outputs:
                x.fill_(torch.nan)
            launch(i,mode)
            if not all(torch.equal(x.view(torch.int32),y.view(torch.int32))
                       for x,y in zip(outputs,ref,strict=True)):
                raise ValueError(f"projection drift {i} {mode}")
    # Release the fully resident cold verification copy before timing.
    del resident,ref,buf,scales
    start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    modes = [(0,1),(1,1),(0,2),(1,2)]
    if lru:
        modes = [(0,2),(1,2),(0,3),(1,3)]
    samples = {k:[] for k in modes}
    for trial in range(12):
        gpu.check()
        for j in range(4):
            k = modes[(trial+j)%4]
            start.record(stream)
            launch(*k)
            end.record(stream)
            end.synchronize()
            samples[k].append(start.elapsed_time(end)*1000/len(trace))
    names = ("raw_serial","mixed_serial","raw_overlap","mixed_overlap")
    if lru:
        names = ("raw_overlap","mixed_overlap","raw_lru","mixed_lru")
    times = dict(zip(names,samples.values(),strict=True))
    medians = {k:statistics.median(v) for k,v in times.items()}
    return dict(device=torch.cuda.get_device_name(),records=digest(store.records),
                positions=len(trace),calls=trace.numel(),resident_experts=len(keep),
                cold_calls=int((~is_hot).sum()),hot_calls=int(is_hot.sum()),strides=strides,
                resident_weight_bytes=hot.numel(),staging_bytes=[x.numel() for x in stage],
                checked_output_values=4*sum(x.numel() for x in outputs),drift=drift,
                median_us=medians,samples_us=times,policy=policy)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    lru = sys.argv[2:]==["lru"]
    linked = lru or sys.argv[2:]==["linked"]
    torch.cuda.set_per_process_memory_fraction(.25 if linked else .15)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        result = run(linked,lru)
    tag = "lru" if lru else "linked" if linked else "overlap"
    print(result["median_us"],flush=True)
    with Path(f"bench/m5_stream_cuda_{tag}.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")

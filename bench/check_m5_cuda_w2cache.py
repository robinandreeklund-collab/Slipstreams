"""CUDA replay with per-layer LRU and valid-pair bitmaps. Calibration prompts only."""
import ctypes as ct
import sys
import json
from pathlib import Path
import torch
from check_m5_cuda_w2stage import gpu,extra


def schedule(ids,cap):
    tags = torch.full((cap,),-1,dtype=torch.int32)
    age = torch.full((cap,),-1,dtype=torch.int32)
    slots = torch.empty_like(ids)
    misses = torch.empty_like(ids)
    audit = torch.empty_like(ids)
    for t,row in enumerate(ids):
        same = row[:,None]==tags
        hit = same.any(1)
        order = torch.where(same.any(0),t,age).argsort(stable=True)
        dst = torch.where(hit,same.int().argmax(1),order[(~hit).cumsum(0)-1])
        slots[t] = dst
        misses[t] = ~hit
        tags[dst] = row
        age[dst] = t
        audit[t] = tags[dst]
    if not torch.equal(audit,ids) or not slots.sort(1).values.diff(dim=1).gt(0).all():
        raise ValueError("invalid LRU")
    return slots,misses


def test(layer,call,columns=2048):
    z,r,_ = extra(layer)
    ids = r.int().contiguous()
    assert ids.shape==(len(z),10) and 0<=ids.min() and ids.max()<512
    inputs = z.repeat_interleave(10,dim=0).contiguous()
    store = gpu.Store({"records":{}})
    step = 3342336
    dense = torch.empty((512,step),device="cpu",dtype=torch.uint8,pin_memory=True)
    split = torch.empty_like(dense,pin_memory=True)
    for i,e in enumerate(ids.unique().tolist()):
        if i%16==0:
            gpu.check()
        def raw(k):
            return gpu.upload(store.raw(f"layers.{layer-1}.experts.{e}."+k)[0]).view(torch.uint8).flatten()
        a,b,c,d = [raw(k) for k in ("w1.weight","w1.weight_scale","w2.weight","w2.weight_scale")]
        dense[e].copy_(torch.cat((a,b,c,d)))
        split[e].copy_(torch.cat((a,b,d,c.view(768,columns,-1).transpose(0,1).flatten())))
    stream = torch.cuda.current_stream().cuda_stream
    out = torch.empty_like(inputs)
    tmp = torch.empty((10,step),dtype=torch.uint8)
    h = torch.empty(10,4096)
    report = {}
    for cap in (10,84,206):
        gpu.check()
        cache = torch.empty((cap,step),dtype=torch.uint8)
        valid = torch.empty((cap,64),dtype=torch.int32)
        if cap==10:
            slots = torch.arange(10,dtype=torch.int32).repeat(len(z),1)
            miss = torch.ones_like(ids)
        else:
            slots,miss = schedule(ids,cap)
        counts = torch.zeros_like(ids)
        def run(mode,instrument=False):
            host = split if mode else dense
            rc = call(host.data_ptr(),cache.data_ptr(),h.data_ptr(),len(z),mode,stream,tmp.data_ptr(),
                      out.data_ptr(),inputs.data_ptr(),ids.data_ptr(),slots.data_ptr(),miss.data_ptr(),
                      valid.data_ptr(),counts.data_ptr() if instrument else None)
            if rc:
                raise RuntimeError(rc)
        if cap==10:
            run(0)
            ref = out.clone()
            if not torch.isfinite(ref).all():
                raise ValueError("nonfinite reference")
            continue
        cache.fill_(157)
        valid.fill_(-1)
        run(1,True)
        if not torch.equal(ref,out) or not (counts<=2048).all():
            raise ValueError("refill mismatch")
        times = [[],[]]
        for mode in (0,1,1,0)*2:
            gpu.check()
            cache.fill_(91+mode)
            valid.fill_(-1)
            out.fill_(float("nan"))
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            run(mode)
            end.record()
            end.synchronize()
            if not torch.equal(ref,out):
                raise ValueError("cache drift")
            times[mode].append(start.elapsed_time(end)*1000/len(z))
        m = int(miss.sum())
        report[cap] = dict(positions=len(z),misses=m,dense_bytes=m*step,
              partial_bytes=m*1769472+int(counts.sum())*768,
              refills_on_hits=int(counts[miss==0].sum()),us_per_position=times)
        print(layer,cap,report[cap],flush=True)
    return report


def main(name):
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    call = ct.CDLL(str((gpu.LAB/(name+".dll")).resolve())).replay
    call.argtypes = [ct.c_void_p]*3+[ct.c_int]*2+[ct.c_void_p]*9
    with torch.inference_mode(),torch.device("cuda"):
        rows = {layer:test(layer,call,{'w2scatter':512,'w2half':1024}.get(name,2048)) for layer in (65,67)}
    with Path(f"bench/m5_stream_cuda_{name}.json").open("x") as f:
        json.dump(rows,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main("w2cache")

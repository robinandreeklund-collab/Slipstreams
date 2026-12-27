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
        first = (row[:,None]==row).int().argmax(1)
        fresh = (~hit)&(first==torch.arange(len(row)))
        dst = torch.where(hit,same.int().argmax(1),order[fresh.cumsum(0)-1])[first]
        slots[t] = dst
        misses[t] = fresh
        # Each duplicate addresses its first occurrence. Avoid overlapping writes.
        touched = dst[:,None]==torch.arange(cap)
        update = touched.any(0)
        tags = torch.where(update,row[touched.int().argmax(0)],tags)
        age = torch.where(update,t,age)
        audit[t] = tags[dst]
    if not torch.equal(audit,ids) or not torch.equal(slots[:,:,None]==slots[:,None,:],ids[:,:,None]==ids[:,None,:]):
        raise ValueError("invalid LRU")
    return slots,misses


def test(layer,call,columns=2048,duo=False,wide=False,weighted=False,compare_pair=False,compare_variant=False):
    trace = "calplus"
    if wide:
        from check_m5_cuda_gain import wide_data
        trace = "cal65" if layer==65 else "calwide"
        z,r,w = wide_data(gpu.load("reserve_plan"),True,trace)
    else:
        z,r,w = extra(layer)
    width = 20 if duo else 10
    if duo:
        cases = gpu.load("cuda_"+trace)["cases"]
        sizes = [cases[k]["positions"] for k in gpu.load("calwide_ids" if wide else "calplus_ids")]
        z,r,w = [torch.cat([chunk[:len(chunk)//2*2] for chunk in x.split(sizes)]) for x in (z,r,w)]
    ids = r.int().contiguous()
    assert ids.shape==(len(z),10) and 0<=ids.min() and ids.max()<512
    ids = ids.view(-1,width)
    inputs = z.contiguous() if weighted else z.repeat_interleave(10,dim=0).contiguous()
    store = gpu.Store({"records":{}})
    step = 3342336
    dense = torch.empty((512,step),device="cpu",dtype=torch.uint8,pin_memory=True)
    split = torch.empty_like(dense,pin_memory=True)
    if compare_pair:
        if not (weighted and duo and columns==1024 and ids.is_cuda and z.is_cuda and w.is_cuda):
            raise ValueError("paired GPU layout required")
        pair = torch.empty_like(dense,pin_memory=True)
    for i,e in enumerate(ids.unique().tolist()):
        if i%16==0:
            gpu.check()
        def raw(k):
            return gpu.upload(store.raw(f"layers.{layer-1}.experts.{e}."+k)[0]).view(torch.uint8).flatten()
        a,b,c,d = [raw(k) for k in ("w1.weight","w1.weight_scale","w2.weight","w2.weight_scale")]
        dense[e].copy_(torch.cat((a,b,c,d)))
        split[e].copy_(torch.cat((a,b,d,c.view(768,columns,-1).transpose(0,1).flatten())))
        if compare_pair:
            pair[e].copy_(torch.cat((a,b,d,c.view(768,2048).T.contiguous().flatten())))
    stream = torch.cuda.current_stream().cuda_stream
    out = torch.empty_like(inputs)
    tmp = torch.empty((width,step),dtype=torch.uint8)
    h = torch.empty(width,4096)
    report = {}
    for cap in ((width,78,84,206) if compare_pair else (width,84,206)):
        gpu.check()
        cache = torch.empty((cap,step),dtype=torch.uint8)
        valid = torch.empty((cap,64),dtype=torch.int32)
        if cap==width:
            slots = torch.arange(width,dtype=torch.int32).repeat(len(ids),1)
            miss = torch.ones_like(ids)
        else:
            slots,miss = schedule(ids,cap)
        counts = torch.zeros_like(ids)
        def run(mode,instrument=False):
            host = pair if mode in (2,3) else split if mode else dense
            rc = call(host.data_ptr(),cache.data_ptr(),h.data_ptr(),len(ids),mode,stream,tmp.data_ptr(),
                      out.data_ptr(),inputs.data_ptr(),ids.data_ptr(),slots.data_ptr(),miss.data_ptr(),
                      valid.data_ptr(),counts.data_ptr() if instrument else None,*((w.data_ptr(),) if weighted else ()))
            if rc:
                raise RuntimeError(rc)
        if cap==width:
            run(0)
            ref = out.clone()
            if not torch.isfinite(ref).all():
                raise ValueError("nonfinite reference")
            continue
        cache.fill_(157)
        valid.fill_(-1)
        run(1,True)
        if not torch.equal(ref.view(torch.int32),out.view(torch.int32)) or not (counts<=2048).all():
            raise ValueError("refill mismatch")
        if compare_pair:
            four_counts=counts.clone()
            counts.zero_()
            cache.fill_(69)
            valid.fill_(-1)
            out.fill_(float("nan"))
            run(2,True)
            if (not torch.equal(ref.view(torch.int32),out.view(torch.int32))
                    or not (counts<=2048).all() or int(counts.sum())>int(four_counts.sum())):
                raise ValueError("two-channel refill mismatch")
        times = [[],[],[]] if compare_pair else [[],[]]
        order = (0,1,2,2,1,0,1,2,0,0,2,1) if compare_pair else (0,1,1,0)*2
        if compare_variant:
            baseline=counts.clone()
            counts.zero_()
            cache.fill_(73)
            valid.fill_(-1)
            out.fill_(float("nan"))
            run(3,True)
            if (not torch.equal(ref.view(torch.int32),out.view(torch.int32))
                    or not torch.equal(counts.sum(1),baseline.sum(1))):
                raise ValueError("two-channel variant mismatch")
            times.append([])
            order=(0,1,2,3,3,2,1,0,2,3,0,1,1,0,3,2)
        for mode in order:
            gpu.check()
            cache.fill_(91+mode)
            valid.fill_(-1)
            out.fill_(float("nan"))
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            run(mode)
            end.record()
            end.synchronize()
            if not torch.equal(ref.view(torch.int32),out.view(torch.int32)):
                raise ValueError("cache drift")
            times[mode].append(start.elapsed_time(end)*1000/len(z))
        m = int(miss.sum())
        report[cap] = dict(positions=len(z),misses=m,dense_bytes=m*step,
              partial_bytes=m*1769472+int(counts.sum())*768,
              refills_on_hits=int(counts[~((slots[:,:,None]==slots[:,None,:])&miss[:,None,:].bool()).any(2)].sum()),
              duplicates=int((ids.sort(1).values.diff(dim=1)==0).sum()),us_per_position=times)
        if compare_pair:
            report[cap]["four_bytes"]=m*1769472+int(four_counts.sum())*768
            report[cap]["order"]=order
        print(layer,cap,report[cap],flush=True)
    return report


def main(name):
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    binary = name.removesuffix("_wide")
    weighted = binary in ("w2sum","w2pair27","w2word27","w2vec27")
    duo = binary in ("w2duo","w2sum","w2pair27","w2word27","w2vec27")
    columns = 1024 if duo or binary=="w2half" else 512 if binary=="w2scatter" else 2048
    call = ct.CDLL(str((gpu.LAB/(binary+".dll")).resolve())).replay
    call.argtypes = [ct.c_void_p]*3+[ct.c_int]*2+[ct.c_void_p]*(10 if weighted else 9)
    with torch.inference_mode(),torch.device("cuda"):
        rows = {layer:test(layer,call,columns,duo,name.endswith("_wide"),weighted,binary in ("w2pair27","w2word27","w2vec27"),binary in ("w2word27","w2vec27"))
                for layer in (65,67)}
    with Path(f"bench/m5_stream_cuda_{name}.json").open("x") as f:
        json.dump(rows,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main("w2cache")

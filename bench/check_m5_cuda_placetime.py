"""CUDA graph timing for extracted place_core. No weight traffic or logits."""
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_answercache import read, tasks, traces, simulate, pack


def measure(fn,key,bonus,payload=None,timed_fetch=None,local=False,evaluation=False,widecap=0):
    cap = widecap or 4032
    if cap not in (2016,4032):
        raise ValueError("unapproved capacity")
    gpu.check()
    r = gpu.load(("cuda_evaltrace_" if evaluation else "cuda_answertrace_")+key)
    n = r["positions"]
    if evaluation:
        if (not local or not 1<=n<=r["limit"]==96 or (n<96 and not r["eos"])
                or r["device"]!=torch.cuda.get_device_name()
                or r["input_sha256"]!=gpu.load("cuda_panel_"+key)["input_sha256"]):
            raise ValueError("unmatched independent trace")
    elif not r["correct"] or not r["eos"] or not 1<=n<=512:
        raise ValueError("answer drift")
    prompt = read(r["prefill"],r["prompt_length"])
    decode = read(r["routes"],n)
    part = pack(torch.cat([prompt,decode]),n,128)
    if local:
        # Tie-break only with the calibration ranking, never answer frequency.
        prior = bonus
        bonus = torch.zeros((2,28*512),dtype=torch.int32)
        freq = torch.bincount(prompt.flatten().long(),minlength=28*512)
        order = prior[freq[prior].argsort(descending=True,stable=True)]
        bonus[1,order[:cap*5//6]] = 224
    expected = simulate([part],[(cap,0,bonus[0,:0])]*2,bonus,
                        activate=len(part[1])-28*n if local else 0).flatten(1)
    def ints(count):
        return torch.empty(count,dtype=torch.int32)
    place,owner,used,clock,stat = map(ints,[14336,cap,cap,1,4])
    ref = torch.empty(cap,dtype=torch.uint8)
    use = torch.empty(14336,dtype=torch.int64)
    stride = 16 if payload is None else 3342336
    storage = torch.empty(cap,stride,dtype=torch.uint8) if payload is None else payload[0]
    pool = torch.tensor([storage.data_ptr()])
    base = pool if payload is None else torch.tensor([payload[1].data_ptr()])
    host = base.expand(28).contiguous()
    w = torch.ones(1280)
    ep = torch.empty((128,15),dtype=torch.int64)
    src,dst = [torch.empty(512,dtype=torch.int64) for _ in range(2)]
    credits = bonus[1].byte()
    misses = ints(expected.shape[1])
    blocks = [x.transpose(0,1).remainder(512).contiguous() for x in prompt.split(128)]
    ids = decode.remainder(512).contiguous()
    stream = torch.cuda.current_stream()
    def launch(policy,count,x,out):
        args = (place,owner,used,clock,ref,pool,host,use,stat,credits,x,w,ep,src,dst,out)
        rc = fn(stream.cuda_stream,policy,count,*[v.data_ptr() for v in args],*([cap] if widecap else []))
        if rc:
            raise ValueError("launch failed "+str(rc))
    setup_us = []
    rank_events = [torch.cuda.Event(enable_timing=True) for _ in range(3)] if evaluation else []
    def reset(policy):
        place.fill_(-1)
        owner.fill_(-1)
        for t in (used,clock,ref,use,stat):
            t.zero_()
        misses.fill_(-1)
        for j,x in enumerate(blocks):
            launch(0 if local else policy,x.shape[1],x,misses[28*j:])
        if local and policy:
            if evaluation:
                # Read only actual prefill counters from place_core. These are
                # reset per case. Long-lived engines would need counter deltas.
                t0,t1,t2 = rank_events
                t0.record()
                idx = prior[use[prior].argsort(descending=True,stable=True)]
                credits.zero_()
                credits[idx[:cap*5//6]] = 224
                t1.record()
            ref.copy_(torch.where(owner>=0,credits[owner.long()],0))
            if evaluation:
                t2.record()
                t2.synchronize()
                if not torch.equal(use,freq) or not torch.equal(credits,bonus[1].byte()):
                    raise ValueError("prompt counters or credit assignment drift")
                setup_us.append([t0.elapsed_time(t1)*1000,t1.elapsed_time(t2)*1000])
    def verify(policy):
        if int(stat[0]) or not torch.equal(misses,expected[policy]) or int(stat[1])!=int(misses.sum()):
            raise ValueError("per-visit misses mismatch")
        keep = owner>=0
        if not torch.equal(place[owner[keep].long()].long(),torch.where(keep)[0]):
            raise ValueError("bad mapping")
        slots = place[decode[-1,-1].long()].long()
        if (slots<0).any() or not torch.equal(ep[0,:10],pool+slots*stride):
            raise ValueError("bad expert pointers")
    if payload is not None:
        case = timed_fetch(n,stream,ids,misses,expected,owner,reset,launch,verify,payload)
        if evaluation:
            case["rank_install_us"] = setup_us[2:]
            case["after16"] = expected[:,-28*n:][:,16*28:].sum(1).tolist()
            case["eos"] = r["eos"]
            case["prompt_length"] = len(prompt)
            if len(case["rank_install_us"])!=4:
                raise ValueError("unexpected setup sample count")
        return case
    graphs = []
    for policy in (0,1):
        reset(policy)
        launch(policy,-n,ids,misses[-28*n:])
        verify(policy)
        reset(policy)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):
            launch(policy,-n,ids,misses[-28*n:])
        g.replay()
        verify(policy)
        graphs.append(g)
    samples = [[],[]]
    start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i,policy in enumerate([0,1,1,0]*5):
        gpu.check()
        reset(policy)
        start.record()
        graphs[policy].replay()
        end.record()
        end.synchronize()
        if i>=4:
            samples[policy].append(start.elapsed_time(end)*1000/n)
        verify(policy)
    return dict(positions=n,misses=expected[:,-28*n:].sum(1).tolist(),us_per_token=samples)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    fast = len(sys.argv)>2 and sys.argv[2]=="fast"
    name = "m5_stream_fastplace.dll" if fast else "m5_stream_place.dll"
    dll = ctypes.CDLL(str((gpu.LAB/name).resolve()))
    fn = dll.launch_place
    fn.argtypes = [ctypes.c_void_p,ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*16
    fn.restype = ctypes.c_int
    source = Path("engine/m5.cu").read_text(encoding="utf-8")
    body = source[source.index("struct EP {"):source.index("__global__ void k_revisit(")]
    result = dict(device=torch.cuda.get_device_name(),core_sha256=hashlib.sha256(body.encode()).hexdigest(),
                  chunk=128,slots=4032,policies=["LRU","frequency_top3360_credit112"],cases={})
    with torch.inference_mode(),torch.device("cuda"),torch.cuda.stream(torch.cuda.Stream()):
        train = torch.cat(traces("calwide"))
        counts = torch.bincount(train.flatten().long(),minlength=28*512)
        rank = counts.argsort(descending=True,stable=True)
        bonus = torch.zeros((2,28*512),dtype=torch.int32)
        bonus[1,rank[:3360]] = 112
        for key in tasks():
            case = measure(fn,key,bonus)
            print(key,case["misses"],flush=True)
            result["cases"][key] = case
    tag = "fastplace" if fast else "placetime"
    with Path("bench/m5_stream_cuda_"+tag+".json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")

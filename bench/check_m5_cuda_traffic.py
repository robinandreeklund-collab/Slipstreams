"""Real mapped-host traffic per decode miss. One physical layer reused for all 28."""
import ctypes
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_placetime import measure, tasks, traces
from check_m5_cuda_expand import Expand


def timed_fetch(n,stream,ids,misses,expected,owner,reset,launch,verify,payload,visits=False):
    storage,host = payload
    units,step,rows = (len(ids),128,1) if visits else (n,16,28)
    samples = [[],[]]
    checked = []
    graphs = []
    for policy in (0,1):
        reset(policy)
        launch(policy,-1,ids[:1],misses[-rows*units:])
        stream.synchronize()
        arm = []
        for offset in range(0,units,step):
            gpu.check()
            group = ids[offset:offset+step]
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):
                launch(policy,-len(group),group,misses[-rows*(units-offset):])
            arm.append(g)
        graphs.append(arm)
    start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i,policy in enumerate([0,1]+[0,1,1,0]*2):
        gpu.check()
        reset(policy)
        if i<2:
            before = owner.clone()
        elapsed = 0.
        for g in graphs[policy]:
            gpu.check()
            start.record()
            g.replay()
            end.record()
            end.synchronize()
            elapsed += start.elapsed_time(end)
        verify(policy)
        if i<2:
            changed = torch.where(owner!=before)[0]
            if not len(changed) or (owner[changed]<0).any():
                raise ValueError("no loaded slots")
            # Verify all remaining slots with changed ownership against a CUDA copy.
            reference = host.to("cuda",non_blocking=True)
            for slots in changed.split(32):
                gpu.check()
                if not torch.equal(storage[slots],reference[owner[slots].long()%512]):
                    raise ValueError("fetch payload mismatch")
            del reference
            checked.append(len(changed))
        else:
            samples[policy].append(elapsed*1000/n)
    return dict(positions=n,misses=expected[:,-rows*units:].sum(1).tolist(),
                slots_checked=checked,us_per_token=samples)


def run(ab,local,evaluation=False,matched=False,widecap=0):
    cap = widecap or 4032
    prior = gpu.load("cuda_placetime")
    seeded = gpu.load("cuda_seedcache")["results"]["4032_empty"]["reset"]
    if (prior["device"]!=torch.cuda.get_device_name() or prior["slots"]!=4032
            or seeded["decode"][1]>=seeded["decode"][0]):
        raise ValueError("no transfer saving or unmatched device")
    gpu.check()
    if torch.cuda.mem_get_info()[0]<24*2**30:
        raise SystemExit(75)
    name = "m5_stream_abtraffic.dll" if ab else "m5_stream_traffic.dll"
    if matched:
        name = "m5_stream_fasttraffic.dll"
    if widecap:
        name = "m5_stream_widetraffic.dll"
    dll = ctypes.CDLL(str((gpu.LAB/name).resolve()))
    fn = dll.launch_traffic
    fn.argtypes = [ctypes.c_void_p,ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*16
    if widecap:
        fn.argtypes = fn.argtypes+[ctypes.c_int]
    fn.restype = ctypes.c_int
    train = torch.cat(traces("calwide"))
    rank = torch.bincount(train.flatten().long(),minlength=28*512).argsort(descending=True,stable=True)
    bonus = torch.zeros((2,28*512),dtype=torch.int32)
    bonus[1,rank[:3360]] = 112
    stride = 3342336
    store = gpu.Store({"records":{}})
    ex = Expand(store)
    host = torch.empty(512,stride,device="cpu",dtype=torch.uint8,pin_memory=True)
    for e in range(512):
        if e%16==0:
            gpu.check()
        raw = ex.frame(store.mixed_prefix,e,False)
        if len(raw)!=stride:
            raise ValueError("stride drift")
        host[e].copy_(torch.frombuffer(bytearray(raw),dtype=torch.uint8))
    if not host.is_pinned() or host.data_ptr()%16:
        raise ValueError("mapped host memory required")
    storage = torch.empty(cap,stride,dtype=torch.uint8)
    storage.zero_()
    torch.cuda.synchronize()
    gpu.check()
    cases = {}
    keys = tasks()
    if evaluation:
        from check_m5_cuda_evaltrace import tasks as eval_tasks
        excluded = set(gpu.load("calwide_ids").values()) | set(gpu.load("calplus_ids").values())
        excluded.update(gpu.load("cuda_answertrace_"+key)["input_sha256"] for key in keys)
        keys = eval_tasks()
        digests = {gpu.load("cuda_evaltrace_"+key)["input_sha256"] for key in keys}
        if len(digests)!=8 or excluded & digests:
            raise ValueError("overlapping inputs")
    for i,key in enumerate(keys):
        case = measure(fn,key,rank if local else bonus,(storage,host),timed_fetch,local,evaluation,widecap)
        if (matched or widecap==4032) and case["misses"]!=gpu.load("cuda_evaltraffic")["cases"][key]["misses"]:
            raise ValueError("unmatched fast LRU counts")
        if not evaluation and case["misses"][0]!=prior["cases"][key]["misses"][0]:
            raise ValueError("unmatched control")
        if not local and (case["misses"]!=prior["cases"][key]["misses"]
                or case["misses"]!=[arm[i] for arm in seeded["by_case"]]):
            raise ValueError("unmatched transfer trace")
        print(key,case["misses"],flush=True)
        cases[key] = case
    return dict(device=prior["device"],chunk=128,slots=cap,stride=stride,
                scope="placement + decode fetch only, layer 67 bytes repeated, prefill metadata only",
                policies=prior["policies"],peak_reserved=torch.cuda.max_memory_reserved(),cases=cases)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.55)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"),torch.cuda.stream(torch.cuda.Stream()):
        matched = len(sys.argv)>2 and sys.argv[2]=="matched"
        widecap = {"wide":4032,"small":2016}.get(sys.argv[2],0) if len(sys.argv)>2 else 0
        evaluation = bool(widecap) or matched or (len(sys.argv)>2 and sys.argv[2]=="eval")
        local = evaluation or (len(sys.argv)>2 and sys.argv[2]=="local")
        ab = local or (len(sys.argv)>2 and sys.argv[2]=="ab")
        result = run(ab,local,evaluation,matched,widecap)
        if local:
            result["policies"] = ["LRU","prompt_top3360_credit224_after_prefill"]
        result["placement"] = ["register_lru" if matched else "original","register_credit" if ab else "credit"]
        if widecap:
            result["placement"] = ["original","wide_credit"]
            result["policies"][1] = f"prompt_top{widecap*5//6}_credit224_after_prefill"
    tag = sys.argv[2]+"traffic" if widecap else "matchedtraffic" if matched else "evaltraffic" if evaluation else "localtraffic" if local else "abtraffic" if ab else "traffic"
    with Path("bench/m5_stream_cuda_"+tag+".json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")

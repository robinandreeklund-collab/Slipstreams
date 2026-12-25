"""Original 29-layer adaptive draft schedule. Placement+fetch only."""
import ctypes
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_expand import Expand
from check_m5_cuda_mtpcache import KEYS, parse, simulate, traces
from check_m5_cuda_traffic import timed_fetch


def measure(fn,key,prior,payload):
    row = gpu.load("cuda_mtptrace_"+key)
    part,freq,cut,layers,visits,ids = parse(row,True)
    storage,buf = payload
    cap,stride = storage.shape
    order = prior[freq[prior].argsort(descending=True,stable=True)]
    bonus = torch.zeros((2,29*512),dtype=torch.int32)
    bonus[1,order[:cap*5//6]]=224
    expected = simulate([part],[(cap,0,bonus[0,:0])]*2,bonus,activate=cut,mtp=True)
    if (cap==4031 and int(expected[0].sum())!=row["misses"]) or len(expected[0])!=len(visits):
        raise ValueError("unmatched CLI")
    def ints(n):
        return torch.empty(n,dtype=torch.int32)
    place,owner,used,clock,stat = map(ints,[29*512,cap,cap,1,4])
    ref = torch.empty(cap,dtype=torch.uint8)
    use = torch.empty(29*512,dtype=torch.int64)
    pool = torch.tensor([storage.data_ptr()])
    host = torch.full((29,),buf.data_ptr(),dtype=torch.int64)
    w = torch.ones(1280)
    ep = torch.empty((128,15),dtype=torch.int64)
    src,dst = [torch.empty(512,dtype=torch.int64) for _ in range(2)]
    credits = torch.zeros(29*512,dtype=torch.uint8)
    misses = ints(len(visits))
    stream = torch.cuda.current_stream()
    def launch(policy,count,x,out):
        args = (place,owner,used,clock,ref,pool,host,use,stat,credits,ids,w,ep,src,dst,out)
        rc = fn(stream.cuda_stream,policy,count,*[v.data_ptr() for v in args],cap,x.data_ptr())
        if rc:
            raise ValueError("launch failed "+str(rc))
    setup = []
    a,b,c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    def reset(policy):
        place.fill_(-1)
        owner.fill_(-1)
        for t in (used,clock,ref,use,stat):
            t.zero_()
        misses.fill_(-1)
        for j in range(0,cut,128):
            group = visits[j:min(j+128,cut)]
            launch(0,len(group),group,misses[j:])
        if policy:
            a.record()
            idx = prior[use[prior].argsort(descending=True,stable=True)]
            credits.zero_()
            credits[idx[:cap*5//6]]=224
            b.record()
            ref.copy_(torch.where(owner>=0,credits[owner.long()],0))
            c.record()
            c.synchronize()
            if not torch.equal(use,freq) or not torch.equal(credits,bonus[1].byte()):
                raise ValueError("credit drift")
            setup.append([a.elapsed_time(b)*1000,b.elapsed_time(c)*1000])
    def verify(policy):
        if int(stat[0]) or not torch.equal(misses,expected[policy]) or int(stat[3])!=row["choices"]:
            raise ValueError("placement parity")
        keep = owner>=0
        if not torch.equal(place[owner[keep].long()].long(),torch.where(keep)[0]):
            raise ValueError("bad mapping")
    case = timed_fetch(row["generated"],stream,visits[cut:],misses,expected,owner,
                       reset,launch,verify,payload,visits=True)
    case["rank_install_us"] = setup[2:]
    case["draft_misses"] = expected[:,cut:][:,layers==28].sum(1).tolist()
    if cap==4031:
        control = gpu.load("cuda_mtpcache")["cases"][key]["decode"][:2]
    else:
        sweep = gpu.load("cuda_mtpcredit")
        control = [sweep["cases"][key]["decode"][sweep["labels"].index(f"{cap}_{mode}_0")]
                   for mode in ("lru","id")]
    if case["misses"]!=control:
        raise ValueError("different trace")
    return case


def run(cap):
    gpu.check()
    if torch.cuda.mem_get_info()[0]<(28 if cap==5974 else 24)*2**30:
        raise SystemExit(75)
    dll = ctypes.CDLL(str((gpu.LAB/"m5_stream_mtptraffic.dll").resolve()))
    fn = dll.launch_traffic
    fn.argtypes = [ctypes.c_void_p,ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*16+[ctypes.c_int,ctypes.c_void_p]
    fn.restype = ctypes.c_int
    train = torch.cat(traces("calwide"))
    rank = torch.bincount(train.flatten().long(),minlength=29*512).argsort(descending=True,stable=True)
    if cap!=4031:
        rank = torch.arange(29*512)
    stride = 3342336
    store = gpu.Store({"records":{}})
    ex = Expand(store)
    host = torch.empty(512,stride,device="cpu",dtype=torch.uint8,pin_memory=True)
    for e in range(512):
        if e%16==0:
            gpu.check()
        host[e].copy_(torch.frombuffer(bytearray(ex.frame(store.mixed_prefix,e,False)),dtype=torch.uint8))
    storage = torch.zeros(cap,stride,dtype=torch.uint8)
    cases = {}
    for key in KEYS:
        gpu.check()
        cases[key] = measure(fn,key,rank,(storage,host))
        print(key,cases[key]["misses"],flush=True)
    return dict(device=torch.cuda.get_device_name(),slots=cap,stride=stride,ties="calwide" if cap==4031 else "id",
                scope="MTP adaptive CLI schedule, decode placement + fetch only, layer67 bytes reused",
                policies=["LRU",f"prompt_top{cap*5//6}_credit224_after_prefill"],placement=["original","wide_credit"],
                peak_reserved=torch.cuda.max_memory_reserved(),cases=cases)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    tag = sys.argv[2] if len(sys.argv)>2 else "mtp"
    cap = {"mtp":4031,"mtpbig":5974,"mtpsmall":2030}[tag]
    torch.cuda.set_per_process_memory_fraction(.72 if cap==5974 else .55)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"),torch.cuda.stream(torch.cuda.Stream()):
        result = run(cap)
    with Path("bench/m5_stream_cuda_"+tag+"traffic.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")

"""Layer-major batched prefill, token-major decode. CUDA trace replay, no engine claim."""
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_globalcache import traces, check, simulate as serial


def simulate(parts,policies,bonus,ordered=False,activate=0,mtp=False,reuse=None,horizons=None,paired=None,periods=None):
    experts = (29 if mtp else 28)*512
    if mtp and not activate:
        raise ValueError("MTP prefill boundary required")
    gpu.check()
    trace = torch.cat([x for x,_ in parts])
    sizes = torch.cat([y for _,y in parts])
    offsets = torch.nn.functional.pad(sizes.cumsum(0,dtype=torch.int32),(1,0))
    if (sizes.min()<1 or sizes.max()>512 or int(offsets[-1])!=len(trace)
            or trace.min()<0 or trace.max()>=experts or bonus.shape!=(len(policies),experts)
            or bonus.min()<0 or bonus.max()>200000):
        raise ValueError("invalid batch")
    distinct = trace.diff()>0
    distinct[offsets[1:-1].long()-1] = True
    if not distinct.all():
        raise ValueError("duplicates or unsorted")
    p = len(policies)
    tags = torch.full((p,8192),-1,dtype=torch.int32)
    index = torch.full((p,experts),-1,dtype=torch.int32)
    caps = torch.tensor([a for a,_,_ in policies],dtype=torch.int32)
    pins = torch.tensor([b for _,b,_ in policies],dtype=torch.int32)
    for i,(cap,pin,seed) in enumerate(policies):
        if not (0<=pin<=len(seed)<=cap<=8192 and cap-pin>=512 and len(seed.unique())==len(seed)):
            raise ValueError("placement shape")
        tags[i,:len(seed)] = seed
        index[i,seed.long()] = torch.arange(len(seed),dtype=torch.int32)
    stamps = torch.zeros_like(tags)
    misses = torch.full((p,len(sizes)),-1,dtype=torch.int32)
    status = torch.zeros(1,dtype=torch.int32)
    if ordered and any(len(seed)!=cap for cap,_,seed in policies):
        raise ValueError("ordered seed must fill all slots")
    name = "m5_stream_seed.dll" if ordered else "m5_stream_batch.dll"
    if activate:
        if ordered or not 0<activate<len(sizes):
            raise ValueError("activation boundary")
        name = "m5_stream_mtp.dll" if mtp else "m5_stream_delayed.dll"
    if reuse is not None:
        if (not mtp or reuse.shape!=(p,) or reuse.min()<0 or reuse.max()>255 or bonus.max()>255):
            raise ValueError("invalid reuse credit")
        name = "m5_stream_reuse.dll"
    if horizons is not None:
        if (reuse is not None or not mtp or horizons.shape!=(p,) or horizons.min()<0
                or horizons.max()>100000 or bonus.max()>255 or any(len(v) for _,_,v in policies)):
            raise ValueError("invalid future replay")
        # Stable by global expert ID, then take the following distinct visit.
        rows = torch.arange(len(sizes),dtype=torch.int32).repeat_interleave(sizes)
        order = trace.argsort(stable=True)
        a,b = order[:-1],order[1:]
        nxt = torch.full_like(trace,len(sizes))
        nxt[a] = torch.where(trace[a]==trace[b],rows[b],len(sizes))
        if (nxt<=rows).any():
            raise ValueError("future index")
        extra = torch.cat((horizons,nxt,torch.full((p*8192,),-1,dtype=torch.int32)))
        name = "m5_stream_future.dll"
    else:
        extra = reuse
    if paired is not None:
        if (reuse is None or horizons is not None or paired.shape!=trace.shape or
                paired.min()<0 or paired.max()>1 or not paired.is_cuda):
            raise ValueError("invalid paired credit")
        extra = torch.cat((reuse,paired))
        name = "m5_stream_pair.dll"
    if periods is not None:
        if (reuse is None or paired is not None or horizons is not None or periods.shape!=(p,)
                or not periods.is_cuda or periods.dtype!=torch.int32 or periods.min()<0):
            raise ValueError("invalid causal history")
        extra = torch.cat((reuse,periods,torch.zeros(p*experts,dtype=torch.int32,device="cuda")))
        name = "m5_stream_history.dll"
    dll = ctypes.CDLL(str((gpu.LAB/name).resolve()))
    fn = dll.simulate_batch
    fn.argtypes = [ctypes.c_void_p,ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*10
    fn.restype = ctypes.c_int
    if activate:
        fn.argtypes = fn.argtypes+[ctypes.c_int]
    if extra is not None:
        fn.argtypes = fn.argtypes+[ctypes.c_void_p]
    args = (trace,offsets,bonus,caps,pins,tags,index,stamps,misses,status)
    if any(v.dtype!=torch.int32 or not v.is_contiguous() or not v.is_cuda for v in (args if extra is None else (*args,extra))):
        raise ValueError("CUDA ABI")
    rc = fn(torch.cuda.current_stream().cuda_stream,p,len(sizes),*[v.data_ptr() for v in args],*([activate] if activate else []),
            *([extra.data_ptr()] if extra is not None else []))
    if rc or int(status) or misses.min()<0 or (misses>sizes).any():
        raise ValueError(f"CUDA cache replay {rc}, {int(status)}")
    for i,(cap,pin,seed) in enumerate(policies):
        used = tags[i]>=0
        if (not torch.equal(tags[i,:pin],seed[:pin]) or int(used.sum())>cap
                or not torch.equal(index[i,tags[i,used].long()].long(),torch.where(used)[0])):
            raise ValueError("placement invariants")
    return misses if mtp else misses.reshape(p,-1,28)


def pack(part,n,chunk):
    seq,sz = [],[]
    for block in part[:-n].split(chunk):
        x = block.transpose(0,1).reshape(28,-1).sort(1).values
        keep = torch.nn.functional.pad(x.diff(dim=1)!=0,(1,0),value=True)
        seq.append(x[keep])
        sz.append(keep.sum(1,dtype=torch.int32))
    seq.append(part[-n:].flatten())
    sz.append(torch.full((n*28,),10,dtype=torch.int32))
    return torch.cat(seq),torch.cat(sz)


def run():
    train = torch.cat(traces("calwide"))
    prompts = traces("calplus")
    original = gpu.load("cuda_allroutes")["cases"]
    keys = gpu.load("calplus_ids")
    test, lengths = [], []
    for key,prompt in zip(keys,prompts,strict=True):
        r = gpu.load("cuda_decoderoutes_"+key)
        if (r["input_sha256"]!=keys[key] or r["prefill"]!=original[key]["routes"]
                or r["device"]!=torch.cuda.get_device_name() or not 0<r["positions"]<=r["limit"]==48
                or (r["positions"]<48 and not r["eos"])):
            raise ValueError("unmatched trace")
        raw = (gpu.LAB/"allroutes"/(r["routes"]+".bin")).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=r["routes"]:
            raise ValueError("decode checksum")
        x = gpu.upload(np.frombuffer(raw,"<i2").reshape(r["positions"],28,10)).int().sort(2).values
        if x.min()<0 or x.max()>=512 or (x.diff(dim=2)<=0).any():
            raise ValueError("expert ID")
        decode = x+512*torch.arange(28,dtype=torch.int32)[None,:,None]
        test.append(torch.cat((prompt,decode)))
        lengths.append(len(decode))
    check(test[0][-lengths[0]:])
    counts = torch.bincount(train.flatten().long(),minlength=28*512)
    local = counts.reshape(28,512).argsort(dim=1,descending=True,stable=True)
    by_layer = (local+512*torch.arange(28)[:,None]).T.flatten().int()
    by_freq = counts.argsort(descending=True,stable=True).int()
    policies,labels,credits = [],[],[]
    for per in (72,144,216):
        cap = per*28
        policies.append((cap,0,by_freq[:0]))
        labels.append(f"{per}_empty")
        credits.append(torch.zeros_like(by_freq))
        for order,rank in (("freq",by_freq),("equal",by_layer)):
            for fraction in (2,4,5):
                fixed = cap*fraction//6
                for steps in (4,16,64,200000):
                    credit = torch.zeros_like(rank)
                    credit[rank[:fixed].long()] = steps*28 if steps<200000 else steps
                    credits.append(credit)
                    policies.append((cap,0,rank[:0]))
                    labels.append(f"{per}_{order}_{fraction}_{steps}")
    bonus = torch.stack(credits)

    base = policies[::25]
    zero = bonus[::25].contiguous()
    trial = simulate([pack(test[0],lengths[0],1)],base,zero)
    if not torch.equal(trial,serial(test[0],base)):
        raise ValueError("serial parity")
    # Independent GPU oracle for batched and credited placement across two prompts.
    cases = [pack(part,n,256) for part,n in zip(test,lengths)]
    rows = []
    for flat,sizes in cases[:2]:
        rows.extend(flat.split(sizes[:28].tolist()+[len(flat)-int(sizes[:28].sum())])[:-1])
    control = [(r,torch.tensor([len(r)],dtype=torch.int32)) for r in rows]
    result = simulate(control,policies[:3],bonus[:3]).flatten(1)
    for i in range(3):
        tags = torch.full((2016,),-1,dtype=torch.int32)
        stamp = torch.zeros_like(tags)
        expected = []
        for t,row in enumerate(rows,1):
            match = tags[:,None]==row
            hit = match.any(1)
            absent = row[~match.any(0)]
            score = stamp+torch.where(tags>=0,bonus[i,tags.long()],0)
            score[hit] = 1000000
            victim = score.argsort(stable=True)[:len(absent)]
            tags[victim] = absent
            stamp[hit] = t
            stamp[victim] = t
            expected.append(len(absent))
        if not torch.equal(result[i],torch.tensor(expected,dtype=torch.int32)):
            raise ValueError("batched oracle")

    results = {}
    for chunk in (32,256):
        parts = [pack(part,n,chunk) for part,n in zip(test,lengths)]
        stream = simulate(parts,policies,bonus)
        cold = torch.cat([simulate([part],policies,bonus) for part in parts],1)
        def breakdown(m):
            chunks = m.split([len(y)//28 for _,y in parts],dim=1)
            return torch.stack([c[:,-n:].sum((1,2)) for c,n in zip(chunks,lengths)],dim=1)
        a,b = breakdown(stream),breakdown(cold)
        results[chunk] = {label:dict(decode=int(a[i].sum()),decode_by_case=a[i].tolist(),
            reset_decode=int(b[i].sum()),reset_decode_by_case=b[i].tolist(),
            total=int(stream[i].sum()),reset_total=int(cold[i].sum()))
            for i,label in enumerate(labels)}
        print("chunk",chunk,"done",flush=True)
    return dict(device=torch.cuda.get_device_name(),positions=sum(lengths),
                decode_lengths=dict(zip(keys,lengths)),train="calwide",evaluate="calplus",
                policies_by_chunk=results)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_batchcache.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")

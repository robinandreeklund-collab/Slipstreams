"""CUDA upper bound for gathering only nonzero W2 inputs on a cold expert."""
import json
from pathlib import Path
import sys
import torch
import check_m5_cuda_panel as gpu
from check_m5_cuda_jointrank import extra
from check_m5_cuda_gain import wide_data


def screen(layer):
    store = gpu.Store({"records":{}})
    model = gpu.Model(store,json.loads((gpu.ROOT/"params.json").read_bytes()))
    model.check = gpu.check
    base = wide_data(gpu.load("reserve_plan"),True,"cal65" if layer==65 else "calwide")
    other = extra(layer)
    sizes = [len(base[0]),len(other[0])]
    z,r = [torch.cat((a,b)) for a,b in zip(base[:2],other[:2],strict=True)]
    active = torch.zeros(len(z),10,4096,dtype=torch.bool)
    checked = 0
    for e in range(512):
        if e%8==0:
            gpu.check()
        ix,slot = torch.where(r==e)
        if not len(ix):
            continue
        a,b = store.expert(f"layers.{layer-1}",e)
        h = gpu.ref.mxfp8_dynamic(model.relu2(z[ix]@a.T))
        active[ix,slot] = h!=0
        # Same shape and compute order. Compare a cold single visit per expert.
        x = h[:1].contiguous()
        ref = x@b.T
        sparse = x@torch.where(x!=0,b,0.).T
        if not torch.isfinite(h).all() or not torch.equal(ref,sparse):
            raise ValueError(f"W2 drift {layer} {e}")
        checked += 1
    out = dict(checked=checked)
    for label,m in zip(("wide","plus"),active.split(sizes),strict=True):
        visits = m.numel()//4096
        blocks = {}
        for width in (1,2,4,8,16,32):
            # Transposed payload, one 384-byte slab per channel. Always
            # fetch every W2 scale. Ignore synchronization and gather cost.
            count = int(m.reshape(visits,-1,width).any(-1).sum())
            saved = (4096*visits-count*width)*384
            blocks[width] = dict(groups=count,bytes_saved=saved,
                pct_of_mxfp4_pair=100*saved/(visits*2*768*128*17))
        out[label] = dict(visits=visits,blocks=blocks)
    return out


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        rows = {}
        for layer in (65,67):
            rows[layer] = screen(layer)
            print(layer,rows[layer],flush=True)
    with Path("bench/m5_stream_cuda_w2skip.json").open("x") as f:
        json.dump(rows,f,indent=2,allow_nan=False)
        f.write("\n")

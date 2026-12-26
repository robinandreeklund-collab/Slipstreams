"""Instrumented CUDA graphs only. Individual phases include timer launch overhead."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_sparsefit16 import PANEL,load

ATT_FIELDS="qkv kv_store index_logits mask list score_list soft_list mix_list score_dense soft_dense mix_dense out".split()
FIELDS="setup_routed setup_other attn_routed gdp_routed attn_other gdp_other mixer_write shared_dense join_wait routed_write dense_other".split()


def profile(item,i,owner,attention=False):
    index=attention=="index"
    gdp=attention=="gdp"
    series="gdptick" if gdp else "idxtick" if index else "attick" if attention else "maintick"
    exe=Path(f".stream-lab/m5_{series}.exe")
    n=item["length"]
    ref=load(f"sparsefetchfull_{n}")
    tag=f"{series}_{n}_{i}"
    path=Path(f"bench/m5_stream_cuda_{tag}.json")
    binary=hashlib.sha256(exe.read_bytes()).hexdigest()
    if path.exists() or not owner:
        row=load(tag)
    else:
        from check_m5_cuda_sparseprobe import capture,DIR
        row=capture(owner,item,4,False,exe=exe,overlap=True,cli=True,cap=256,blocks=64,
                    grouped=index or gdp,amix=4096 if index or gdp else None)
        row["binary"]=binary
    text=(Path(".stream-lab/mtptraces")/row["log"]).read_text(errors="replace")
    matches=re.findall(rf"m5: {series} (\d+) (\d+) (\d+) (\d+)",text)
    if row["binary"]!=binary or not 0<row["peak_mib"]<29000 or any(row[k]!=ref[k] for k in (
            "input_sha256","choices","misses","generated","output_sha256","rounds","eos",
            "verified_words","slots","split_sites","wide_forks","blocks","sparse_groups")):
        raise ValueError("unmatched control")
    fields=ATT_FIELDS if attention else FIELDS
    if gdp:
        fields=[f"{branch}_{stage}" for branch in ("routed","other")
                for stage in ("in","conv","pre","rec","gate","out")]
        if not row["grouped"] or row["amix"]!=4096:
            raise ValueError("GDP profile drift")
    elif index:
        fields=ATT_FIELDS[:8]+["index_key","index_query","index_weight_quant","out"]
        if not row["grouped"] or row["amix"]!=4096:
            raise ValueError("group profile drift")
    ticks={}
    for j,(key,(idx,count,ns,bad)) in enumerate(zip(fields,matches,strict=True)):
        if int(idx)!=j or int(bad) or int(count)%row["rounds"] or bool(int(ns))!=bool(int(count)):
            raise ValueError((key,matches))
        ticks[key]=[int(count)//row["rounds"],int(ns)]
    c=[v[0] for v in ticks.values()]
    if gdp:
        if c!=[20]*6+[12]*6:
            raise ValueError(c)
    elif index:
        if c!=[8]*12:
            raise ValueError(c)
    elif attention:
        if (c[:2]!=[8,8] or c[11]!=8 or c[2:5]!=[c[2]]*3 or not 0<c[2]<=c[5]
                or c[5:8]!=[c[5]]*3 or c[8:11]!=[8-c[5]]*3):
            raise ValueError(c)
    elif c[0]!=28 or c[2]+c[3]!=28 or c[4]+c[5]!=c[1] or c[6]!=sum(c[:2]) or c[7:10]!=[28]*3:
        raise ValueError(c)
    if ticks!=row.get("ticks",ticks):
        raise ValueError("log drift")
    row["ticks"]=ticks
    print(n,i,c,[round(v[1]/row["rounds"]/1e6,3) for v in ticks.values()],flush=True)
    if not path.exists():
        with path.open("x") as f:
            json.dump(row,f,indent=2,allow_nan=False)
            f.write("\n")
        time.sleep(6)


def main(attention=False):
    for i in range(2):
        for item in PANEL[::1-2*i]:
            profile(item,i,sys.argv[1] if len(sys.argv)>1 else None,attention)


if __name__=="__main__":
    main()

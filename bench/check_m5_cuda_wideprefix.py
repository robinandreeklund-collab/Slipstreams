"""Check 2x1024 prefix vs 4x512 with grouped sparse continuation."""
import hashlib
import json
from pathlib import Path
import re
import sys
import subprocess
import time
from check_m5_cuda_groupcli import PANEL,EDGE,controls,load
from check_m5_cuda_sparseprobe import capture,DIR,LAB

def run(owner,series="wideprefix"):
    prefix=2048 if series=='singleprefix' else 1024
    exe=LAB/f"m5_{series}.exe"
    binary=hashlib.sha256(exe.read_bytes()).hexdigest()
    pairs=[]
    for item in PANEL+EDGE:
        n=item["length"]
        ref=controls(item,"full")[1]
        stock=load(f"groupbytesfull_{n}")
        path=Path(f"bench/m5_stream_cuda_{series}_{n}.json")
        if path.exists():
            row=json.loads(path.read_bytes())
        else:
            row=capture(owner,item,4,True,exe=exe,overlap=True,cli=True,cap=256,blocks=64,amix=4096,grouped=True)
            row["binary"]=binary
        phases=re.findall(r"m5: payload (\w+) (\d+) (\d+) (\d+) (\d+)",(DIR/row["log"]).read_text(errors="replace"))
        if ([a[0] for a in phases]!=["warm","prompt","first","end"]
                or any(int(a[4])!=3342336 for a in phases)):
            raise ValueError((n,phases))
        warm,prompt,first,end=[sum(map(int,a[1:4])) for a in phases]
        base=stock["cumulative_bytes_whole_w1_w2"]
        if (row["binary"]!=binary or not 0<row["peak_mib"]<29000 or row["wide_forks"]!=28*(2048//prefix)
                or warm!=sum(base["warm"]) or end-warm!=3342336*row["misses"]
                or not warm<prompt==first<end or any(row[k]!=ref[k] for k in (
                "slots","choices","generated","input_sha256","output_sha256","rounds","verified_words",
                "eos","sparse_groups","grouped","amix","blocks"))):
            raise ValueError((n,row["log"],phases,{k:(ref[k],row[k]) for k in ref if k in row and ref[k]!=row[k]}))
        row.update(prompt_bytes=prompt-warm,decode_bytes=end-first)
        if series in ("widescratch","singleprefix"):
            wide=load(f"wideprefix_{n}")
            marker=re.findall(rf"m5: scratch pilot {prefix} (\d+) 128",(DIR/row["log"]).read_text(errors="replace"))
            if (len(marker)!=1 or int(marker[0])!=prefix*4*(2*16896+3*1536+24+72+24*516)
                    or (prefix==1024 and any(row[k]!=wide[k] for k in ("digest","misses","prompt_bytes","decode_bytes","split_sites")))):
                raise ValueError((n,marker,row["log"]))
            print(n,"observed peak difference MiB",row["peak_mib"]-wide["peak_mib"],flush=True)
        print(n,"GB",round((sum(base["prompt"])-warm)/1e9,3),round((prompt-warm)/1e9,3),
              "decode MiB/token",round((end-first)/255/2**20,2),row["peak_mib"],row["prefill_s"],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)
        pairs.append([f"bench/m5_stream_cuda_groupclifull_{n}_1.json",path])
    for pair in pairs:
        rc=subprocess.run([sys.executable,"-B","bench/check_m5_cuda_sparseprobe.py",owner,"compare",*pair]).returncode
        if rc:
            raise SystemExit(rc)
        time.sleep(5)

if __name__=="__main__":
    run(sys.argv[1])

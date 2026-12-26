"""Grouped 512 default vs opt-in 2048 prefix, identical executable and cache."""
import sys
from check_m5_cuda_prefixcli import PANEL,EDGE,load,EXE,audit
from check_m5_cuda_groupcli import report

def trials():
    for item in PANEL+EDGE:
        n=item["length"]
        for k,w in enumerate((512,2048,2048,512,2048,512,512,2048)):
            ref=load(f"prefixcli_{n}_{w}")
            yield f"prefixe2e_{n}_{k}",item,k,4,dict(ref,overlap=True)

if __name__=="__main__":
    audit()
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        run(sys.argv[1],exe=EXE,schedule=trials)
    report(trials,"wide_forks",(112,28))

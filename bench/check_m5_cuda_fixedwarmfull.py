"""Exercise --fixed-warmup only for the guarded sparse CLI path."""
import subprocess
import sys
from check_m5_cuda_splitgridfull import main


def reject(exe=".stream-lab/m5_fixedwarm.exe",strict=False):
    flags=["--fixed-warmup","--sparse-prefill","--spec","--spec-fixed","1","--copy-min","0"]
    cases=[("--sparse-prefill",[]),("--spec",[]),(None,["--spec-fixed","3"]),
                       (None,["--copy-min","2"]),(None,["--no-screen"])]
    if strict:
        cases.append((None,["--no-graphs"]))
    for drop,extra in cases:
        args=[exe,".stream-lab/absent-model","--ids","1"]
        r=subprocess.run(args+[a for a in flags if a!=drop]+extra,capture_output=True,timeout=10)
        if not r.returncode or b"--fixed-warmup requires" not in r.stderr:
            raise ValueError((drop,extra,r.stderr[-250:]))
    print("verified",len(cases),"fixed warmup rejection paths",flush=True)


if __name__=="__main__":
    if len(sys.argv)>1:
        reject()
    if sys.argv[1:]!=["reject"]:
        main("fixedwarm","skip_cal",(0,1))

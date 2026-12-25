"""ABBA comparison of verifier-stage durations at fixed cache capacity."""
import sys
from report_m5_cuda_sparsect import load


def report():
    for n in (2499,2560):
        rows=[load(f"verifiergrid_{n}_{idx}") for idx in range(4)]
        if [r["blocks"] for r in rows]!=[64,128,128,64] or len({r["log"] for r in rows})!=4:
            raise ValueError("grid order drift")
        for blocks in (128,64):
            arm=[r for r in rows if r["blocks"]==blocks]
            print(n,blocks,"mean ms/round",{k:round(sum(r["ticks"][k]/r["rounds"] for r in arm)/2e6,3)
                  for k in ("w1_fetch","w2_ready","exp1","wait_w2","exp2","main","tail")})


if __name__=="__main__":
    if len(sys.argv)>1:
        from check_m5_cuda_verifierticks import run
        run(sys.argv[1],balanced=True,grid=True)
    report()

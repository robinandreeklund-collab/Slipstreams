"""Compare verifier timings at 78 and 65 places under the same memory ceiling."""
import sys
from report_m5_cuda_sparsect import load


def report():
    for n in (2499,2560):
        for series in ("verifierticks","verifierfit"):
            rows=[load(f"{series}_{n}_{idx}") for idx in range(2)]
            if rows[0]["ticks"]["misses"]!=rows[1]["ticks"]["misses"]:
                raise ValueError("non-repeatable miss count")
            print(n,series,"misses",rows[0]["ticks"]["misses"],"peak",max(r["peak_mib"] for r in rows),
                  "mean ms/round",{k:round(sum(r["ticks"][k]/r["rounds"] for r in rows)/2e6,3)
                  for k in ("w1_fetch","wait_w2","main","tail")})


if __name__=="__main__":
    if len(sys.argv)>1:
        from check_m5_cuda_verifierticks import run
        run(sys.argv[1],balanced=True)
    report()

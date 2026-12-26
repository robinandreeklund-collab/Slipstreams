"""Longer paired MTP decode with stop-end and identical token histories."""
from check_m5_cuda_sparseclitime16 import trials
from report_m5_cuda_sparsect import report,load


def main(full=False):
    def schedule():
        yield from trials("sparsedecode",full=full)
    import sys
    if len(sys.argv)>1:
        from check_m5_cuda_sparsecli16 import EXE,audit
        from check_m5_cuda_sparsect import run
        audit(sys.argv[1],extended=True,full=full)
        run(sys.argv[1],exe=EXE,schedule=schedule,compact=not full)
    report(schedule)
    arms={}
    for tag,item,k,w,ref in schedule():
        arms.setdefault((item["length"],w),[]).append(load(tag))
    for key,rows in arms.items():
        print(key,"generated",rows[0]["generated"],"EOS",rows[0]["eos"],
              "decode tok/s",round(sum(r["generated"]-1 for r in rows)/sum(r["decode_s"] for r in rows),2),
              "window %",round(100*sum(r["window_ms"] for r in rows)/sum(r["round_ms"] for r in rows),2),
              "mean start to last s",round(sum(r["cold_s"]+r["decode_s"] for r in rows)/len(rows),4))


if __name__=="__main__":
    main()

"""Replay observed verifier miss counts with real pinned layer-66 expert halves."""
import statistics
import torch
from check_m5_cuda_rowfetch import main
from check_m5_cuda_sparsecache import gpu,parse,simulate,load


def replay(launch,stream,out,raw,k,product=None,first=None):
    result={}
    for n in (2499,2560):
        gpu.check()
        row=load(f"sparsefetch16_{n}")
        size=(gpu.LAB/"mtptraces"/row["record"]).stat().st_size//4
        part,_,cut,layers=parse(dict(row,routes=row["digest"],entries=size,prompt=n),record=row["record"])
        bonus=torch.zeros((1,29*512),dtype=torch.int32)
        m=simulate([part],[(2262,0,bonus[0,:0])],bonus,activate=cut,mtp=True)
        counts=m[0,cut:][layers!=28]
        if (row["slots"]!=2262 or int(m.sum())!=row["misses"] or len(counts)!=28*row["rounds"]
                or int(counts.sum())!=load(f"verifierfit_{n}_0")["ticks"]["misses"]
                or counts.min()<0 or counts.max()>20):
            raise ValueError("unmatched verifier schedule")
        visits=counts.tolist()
        # Launch order and counts are real. Source expert IDs rotate through
        # one layer, so this is not a measurement of production overlap.
        def capture(arm,chunk,offset):
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                for i,count in enumerate(chunk,offset):
                    start=(i*157)%(513-max(1,count))
                    if first is not None:
                        first(arm,start,count,64)
                    if product is None:
                        launch(arm,start,count,64)
                    else:
                        product.side.wait_stream(stream)
                        launch(arm,start,count,64,product.side)
                        product.launch(i,stream)
                        stream.wait_stream(product.side)
            return graph
        graphs=[[],[]]
        for offset in range(0,len(visits),256):
            gpu.check()
            for arm in (0,1):
                graphs[arm].append(capture(arm,visits[offset:offset+256],offset))
        samples=[[],[]]
        a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        order=(0,1,1,0,1,0,0,1)
        for i,arm in enumerate((0,1)+order):
            if n==2560:
                arm=1-arm
            elapsed=0.
            for graph in graphs[arm]:
                gpu.check()
                a.record()
                graph.replay()
                b.record()
                b.synchronize()
                elapsed+=a.elapsed_time(b)
            if product is not None and i<2:
                product.check()
            if i<2 and not torch.equal(out,raw):
                raise ValueError("native output drift")
            if i>=2:
                samples[arm].append(elapsed/row["rounds"])
        result[str(n)]=dict(digest=row["digest"],rounds=row["rounds"],misses=sum(visits),
                            visits=len(visits),ms_per_round=samples)
        print(k,n,sum(visits),[round(statistics.median(x),4) for x in samples],flush=True)
        del graphs
    return result


if __name__=="__main__":
    main("rowearly",replay=replay)

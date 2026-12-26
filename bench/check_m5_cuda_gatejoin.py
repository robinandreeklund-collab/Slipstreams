"""Native transport stress test. Same two-row W1 compute even for narrow visits.
No MTP, routing, placement or scheduling cost. Not an engine timing.
"""
import statistics
import torch
from check_m5_cuda_gatepayload import schedules,gpu
from check_m5_cuda_rowjoined import main


def replay(launch,stream,out,raw,k,product,first):
    result={}
    for n in (2499,2560):
        data=schedules(n)
        runs=[data["draftlog"]["trunk"][2],data["gate50"]["trunk"][3]]
        graphs=[[],[]]
        for arm,counts in enumerate(runs):
            if counts.min()<0 or counts.max()>20 or len(counts)%28:
                raise ValueError("invalid transfer sizes")
            visits=counts.tolist()
            for offset in range(0,len(visits),256):
                gpu.check()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    for i,count in enumerate(visits[offset:offset+256],offset):
                        start=(i*157)%(513-max(1,count))
                        first(0,start,count,64)
                        product.side.wait_stream(stream)
                        launch(0,start,count,64,product.side)
                        product.launch(i,stream)
                        stream.wait_stream(product.side)
                graphs[arm].append(graph)
        samples=[[],[]]
        a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for i,arm in enumerate((0,1,0,1,1,0,1,0,0,1)):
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
            if i<2:
                product.check()
                if not torch.equal(out,raw):
                    raise ValueError("W2 drift")
            else:
                samples[arm].append(elapsed)
        result[str(n)]=dict(slots=2262,arms=["stock","gatehit"],total_ms=samples,
                            rounds=[len(x)//28 for x in runs],misses=[int(x.sum()) for x in runs])
        print(n,[round(statistics.median(x),2) for x in samples],flush=True)
        del graphs,graph
    return result


if __name__=="__main__":
    main("gatejoin",replay)

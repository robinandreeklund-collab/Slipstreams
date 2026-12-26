"""Count expert payload at CUDA fetch sites. No PCIe wire-byte claim."""
from pathlib import Path
import sys
fixed=sys.argv[1:]==["--fixed"]
if fixed:
    from m5_stream_fixedcal import src
elif __name__!='__main__':
    from m5_stream_grouped_source import grouped_source
    src=grouped_source()
else:
    src=Path("engine/m5.cu").read_text(encoding="utf-8")
def inject(anchor,text):
    global src
    assert src.count(anchor)==1,anchor
    src=src.replace(anchor,anchor+"\n"+text)
inject("__device__ int g_fetch_skip = 0;",r'''
__device__ unsigned long long fetch_bytes[3];
static void print_payload(const char *phase) {
    unsigned long long b[3];
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpyFromSymbol(b,fetch_bytes,sizeof(b)));
    fprintf(stderr,"m5: payload %s %llu %llu %llu %zu\n",phase,b[0],b[1],b[2],eBYTES);
}''')
inject("    const int n = g_fetch_skip ? 0 : *count;",
       "    if (!first && n>0) atomicAdd(fetch_bytes+(second?2:1), 16ULL*(stop-start)*n);")
anchor=next(line for line in src.splitlines() if "const int n = g_fetch_skip ? 0 : *fn;" in line)
inject(anchor,"    if (!first && n>0) atomicAdd(fetch_bytes, (unsigned long long)eBYTES*n);")
inject(next(line for line in src.splitlines() if "if (warm) e.warm_graphs(" in line),'    print_payload("warm");')
inject("        e.spec_write(prompt, pick, pickc, [&](int t) -> bool {",'            if (out.empty()) print_payload("first");')
inject('    if (spec && greedy > 0) {','        print_payload("prompt");')
anchor=next(line for line in src.splitlines() if 'if (e.card_on) fprintf(stderr, "m5: experts, by the card:' in line)
inject(anchor,'    print_payload("end");')
if __name__=="__main__":
    names={(): "payload", ("--fixed",): "calbytes", ("--grouped",): "groupbytes", ("--stack",): "stackbytes"}
    name=names[tuple(sys.argv[1:])]
    Path(f".stream-lab/m5_{name}.cu").write_text(src,encoding="utf-8")

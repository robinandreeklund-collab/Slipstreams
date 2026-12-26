"""Fourfold regularization on the frozen calwide W2 pilot."""
from check_m5_cuda_layergain import gpu,torch,sys,run,Path,json

if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode(),torch.device("cuda"):
        result=run(regularization=1.0)
    old=gpu.load("cuda_layergain")
    if any(result[k]!=old[k] for k in ("calibration_sha256","manifest_sha256","bytes","order","device")):
        raise ValueError("unmatched pilot")
    for key,row in result["errors"].items():
        if abs(row["mixed"]-old["errors"][key]["mixed"])>1e-6*row["mixed"]:
            raise ValueError("baseline drift")
    result["regularization"]=1.0
    print(result["errors"],result["passed"],flush=True)
    with Path("bench/m5_stream_cuda_gainridge.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")

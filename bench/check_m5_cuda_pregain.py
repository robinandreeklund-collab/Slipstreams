"""Calibration-only W1 gains before tanh and squared ReLU, with held-out routed checks."""
from check_m5_cuda_layergain import gpu,torch,sys,run,Path,json


def solve_pre(model,z,mixed,original,regularization):
    v=z@mixed.T
    c=model.clamp
    t=torch.tanh(v/c).relu()
    # Local derivative of relu(c*tanh(v*scale/c))**2 at scale=1.
    slope=2*c*t*(1-t.square())*v
    target=model.relu2(z@original.T).float()
    current=model.relu2(v).float()
    diag=slope.square().sum(0)
    rhs=(slope*(target-current)).sum(0)
    gain=rhs/(diag+regularization*diag.mean()).clamp_min(1e-20)
    if not gain.is_cuda or gain.shape!=(4096,) or not torch.isfinite(gain).all():
        raise ValueError("invalid W1 gains")
    q=(gain*1024).round().clamp(-127,127).to(torch.int8)
    # Check actual rounded activations before the shared dynamic FP8 scale.
    alt=model.relu2(v*(1+q.float()/1024)).float()
    return torch.where((alt-target).square().sum(0)<(current-target).square().sum(0),q,0)


def main(series,solver):
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode(),torch.device("cuda"):
        result=run(regularization=1.,pre_solver=solver)
    old=gpu.load("cuda_layergain")
    if any(result[k]!=old[k] for k in ("calibration_sha256","manifest_sha256","bytes","order","device")):
        raise ValueError("unmatched pilot")
    for key,row in result["errors"].items():
        if abs(row["mixed"]-old["errors"][key]["mixed"])>1e-6*row["mixed"]:
            raise ValueError("baseline drift")
    result.update(regularization=1.,plane="w1")
    print(result["errors"],result["passed"],flush=True)
    with Path(f"bench/m5_stream_cuda_{series}.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main("pregain",solve_pre)

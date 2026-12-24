"""Replay the last routed layer and all downstream blocks on frozen M5 inputs.
This is a CPU reference test, independent of the production server.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import m5_ref as ref
import m5_stream_pilot as codec

PRE = "layers.66"
FORMATS = ("original", "lossless", "3.75", "3.35", "adaptive", "adaptive-all")


def read(path, tag):
    return torch.from_numpy(np.load(path / (tag + ".npy"), allow_pickle=False))


def prepare(model, directory, tokens, prompt_only=False):
    steps = [directory] if prompt_only else [directory, *sorted(directory.glob("gen[0-9][0-9][0-9]"))]
    if not torch.equal(read(directory, "emb"), model.s.f32("tok_embeddings.weight", rows=tokens)):
        raise ValueError(f"{directory.name} prompt identity mismatch")
    data = []
    for path in steps:
        x = model.read_norm(read(path, "sub65_moe_streams"),
                            PRE+".shortcut_moe_reader.read_logit", PRE+".shortcut_moe_pre_norm.weight")
        logits = x @ model.vec(PRE+".gate.weight").T
        ids = torch.argsort(logits.sigmoid() + model.vec(PRE+".router_biases"),
                            descending=True, stable=True)[:, :10]
        if not torch.equal(ids, read(path, "sub67_moe_topk_ids")):
            raise ValueError("routing mismatch")
        z = ref.mxfp8_dynamic(model.lin(x, PRE+".routed_expert_down_proj"))
        data.append((path, ids, z, read(path, "sub67_moe_topk_weights")))
    return data


def repair_mode(manifest):
    if "mixed" in manifest.get("payload",{}):
        if set(manifest["payload"])!={"mixed"} or manifest.get("improved_both") is not True:
            raise ValueError("mixed calibration not approved")
        return "mixed"
    if "sweep" in manifest.get("payload",{}):
        return "sweep"
    if "moments" in manifest.get("payload",{}):
        return "moments"
    return "propagated" if "propagated" in manifest.get("payload",{}) else "restore-weighted"


def candidates(model, expert, calibration, records, protection, repair=None):
    store = model.s
    original = store.expert(PRE, expert)
    yield "original", original
    importance = gain = None
    if calibration is not None:
        # Project every calibration input through this expert, including those
        # not routed to it. This supplies a common prior for sparse experts.
        pre = calibration @ original[0].T
        hidden = ref.mxfp8_dynamic(model.relu2(pre))
        if repair is not None and str(expert) in repair["records"] and repair_mode(repair) == "propagated":
            gain = codec.output_gain(pre,original[1],model.clamp)
        importance = [x.square().mean(0).numpy() for x in (calibration, hidden)]
    prefix = f"{PRE}.experts.{expert}."
    def parts(suffix):
        return [store.raw(prefix+f"w{i}.weight"+suffix)[0] for i in (1, 2)]
    packed = np.concatenate([r.reshape(-1, 16) for r in parts("")])
    scales = np.concatenate([r.ravel() for r in parts("_scale")])
    restore = repair is not None and str(expert) in repair["records"]
    if restore and repair_mode(repair)=="mixed":
        from m5_stream_records import read as read_record
        row = repair["records"][str(expert)]["mixed"]
        yield "mixed",codec.decode(read_record(row),67,expert)
        restore = False
    if restore and repair_mode(repair) in ("moments","sweep"):
        from m5_stream_moments import encode
        mode = repair_mode(repair)
        blob,changed = encode(packed,scales,expert,calibration,hidden,sweep=mode=="sweep")
        expected = repair["records"][str(expert)][mode]
        if (len(blob)!=expected["bytes"] or changed!=expected["changed"]
                or hashlib.sha256(blob).hexdigest()!=expected["sha256"]):
            raise ValueError("moment payload drift")
        yield mode,codec.decode(blob,67,expert)
        restore = False
    for name, blob in codec.encode(packed, scales, 67, expert, importance, repair=restore,gain=gain):
        if restore and name == repair_mode(repair):
            expected = repair["records"][str(expert)][name]
            if len(blob) != expected["bytes"] or hashlib.sha256(blob).hexdigest() != expected["sha256"]:
                raise ValueError("restored payload mismatch")
            yield name, codec.decode(blob, 67, expert)
        if name in ("adaptive", "activation") and calibration is not None:
            records.setdefault(expert, {})[name] = dict(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
        if protection is not None and name == "adaptive-all":
            expected = protection["records"][str(expert)]
            if len(blob) != expected["bytes"] or hashlib.sha256(blob).hexdigest() != expected["sha256"]:
                raise ValueError("frozen protection payload mismatch")
        if name in FORMATS or name == "activation":
            yield name, codec.decode(blob, 67, expert)


def aggregate(model, data, selected, calibration, records, formats, protection, repair=None):
    # Compute each expert once per original forward call, preserving the
    # original matmul shapes, FP32 accumulation order and per-step activations.
    sums = {name: [torch.zeros_like(s[2]) for s in data] for name in formats}
    visits = {}
    for i, (_, ids, z, w) in enumerate(data):
        for e in ids.unique().tolist():
            rows, rank = torch.where(ids == e)
            visits.setdefault(e, []).append((i, rows, z[rows], w[rows, rank, None]))
    for e in sorted(visits):
        if e in selected:
            variants = candidates(model, e, calibration, records, protection, repair)
        else:
            variants = [("shared", model.s.expert(PRE, e))]
        for name, weights in variants:
            destinations = list(formats) if name == "shared" else [name]
            if protection is not None and name != "shared":
                if name not in formats:
                    continue
                if repair is not None and name == "original" and str(e) not in repair["records"]:
                    destinations.append(repair_mode(repair))
                for policy, cfg in protection["policies"].items():
                    source = "original" if e in cfg["keep"] else "adaptive-all"
                    if source == name:
                        destinations.append(policy)
            for i, rows, x, w in visits[e]:
                v = codec.forward(model, x, weights) * w
                for dest in destinations:
                    sums[dest][i][rows] += v
    return sums


def suffix(model, data, sums, archived=False):
    state = [{}, {}]
    seq = []
    b = model.blocks[-3]
    assert b["f"] == 67
    for (path, _, _, _), r in zip(data, sums, strict=True):
        if not path.name.startswith("gen"):
            state = [{}, {}]
        if archived:
            streams = read(path, "sub67_moe_streams")
        else:
            norm = model.rms_norm(model.R(r), model.vec(PRE+".routed_expert_norm.weight"), model.eps)
            routed = model.lin(norm, PRE+".routed_expert_up_proj")
            conn = model.name(b, "ffn_connection.reader.read_logit")[:-len(".reader.read_logit")]
            streams = model.write(read(path, "sub66_gdp_streams"), routed + read(path, "sub67_moe_shared"), conn)

        h = dense_tail(model, streams, state)
        seq.append(h)
    return torch.cat(seq)


def dense_tail(model, streams, state):
    for blk, st in zip(model.blocks[-2:], state, strict=True):
        m = blk["m"]
        att = f"layers.{m}.attention_connection"
        x = model.read_norm(streams, att+".reader.read_logit", f"layers.{m}.attention_norm.weight")
        streams = model.write(streams, model.gdp(blk, st, x), att)
        conn = model.name(blk, "ffn_connection.reader.read_logit")[:-len(".reader.read_logit")]
        y = model.read_norm(streams, conn+".reader.read_logit", model.name(blk, "ffn_norm")+".weight")
        streams = model.write(streams, model.dense_ffn(blk, y), conn)
    return model.read_norm(streams, "wide_residual_readout.read_logit", "norm.weight")


def head(model, all_states):
    w, _ = model.s.raw("output.weight")
    logits = torch.empty((len(all_states), len(w)))
    for i in range(0, len(w), 8192):
        chunk = torch.from_numpy(ref.bf16_bits_to_f32(w[i:i+8192]))
        logits[:, i:i+len(chunk)] = all_states @ chunk.T
    return logits


def metrics(a, b, targets, mask):
    ix = torch.where(mask)[0]
    p, q = (torch.log_softmax(x[ix].double(), dim=1) for x in (a, b))
    kl = (p.exp()*(p-q)).sum(1)
    result = dict(n=len(ix), kl=float(kl.mean()), max_kl=float(kl.max()),
                  changes=int((p.argmax(1) != q.argmax(1)).sum()))
    if targets is not None:
        idx = targets[ix, None]
        result.update(nll_a=float(-p.gather(1,idx).mean()), nll_b=float(-q.gather(1,idx).mean()))
    return result


def label_groups(sequences):
    """Count repeated (prefix, target) pairs, excluding any generated tail."""
    from collections import Counter
    labels = [tuple(seq[:end]) for seq in sequences for end in range(2, len(seq)+1)]
    counts = Counter(labels)
    return torch.tensor([counts[k] for k in labels], dtype=torch.float64)


def label_diagnostics(a, b, targets, subsets, sequences):
    valid = targets >= 0
    pos = torch.where(valid)[0]
    count = label_groups(sequences)
    if len(pos) != len(count) or not len(pos):
        raise ValueError("invalid label coverage")
    prompt = torch.tensor(subsets)[valid]
    def nll(logits):
        parts = []
        for ix in pos.split(32):
            logp = torch.log_softmax(logits[ix].double(), dim=1)
            parts.append(-logp.gather(1, targets[ix, None]).flatten())
        return torch.cat(parts)
    delta = nll(b)-nll(a)
    def summary(weights):
        mass = weights.double().sum()
        change = (delta*weights).sum()/mass
        return dict(n=round(float(mass)), delta_nll=float(change), ppl_pct=float(change.expm1()*100))
    groups = {"all": count>0, "repeated": count>1, "unique": count==1, "deduplicated": 1/count}
    groups.update({f"prompt_{int(k)}":prompt==k for k in prompt.unique()})
    # Explicit low-effort settings and instruction delimiters of the frozen fixtures.
    prefix = [1,36,3745,69242,1322,7435,1719,1449,1557,1418,2358,23665,37,3]
    body = []
    for seq in sequences:
        wrapped = list(seq[:len(prefix)]) == prefix and seq[-1] == 4
        body.extend([not wrapped or len(prefix) <= t < len(seq)-1 for t in range(1,len(seq))])
    groups["body"] = torch.tensor(body)
    groups["wrapper"] = ~groups["body"]
    return {k:summary(v) for k,v in groups.items() if v.any()}


def route_diagnostics(a, b, targets, touched):
    """Split prompt loss by exposure at the predictor, not the label."""
    pos = torch.where(targets >= 0)[0]
    def loss(x):
        return torch.cat([torch.nn.functional.cross_entropy(
            x[ix].double(), targets[ix], reduction="none") for ix in pos.split(16)])
    delta = loss(b)-loss(a)
    if not torch.isfinite(delta).all():
        raise ValueError("nonfinite token loss")
    direct = touched[pos]
    def summary(v):
        return dict(n=v.numel(), net=float(v.sum()), absolute=float(v.abs().sum()),
                    positive=float(v.clamp_min(0).sum()))
    peak = int(delta.argmax())
    return dict(exposed=summary(delta[direct]), unexposed=summary(delta[~direct]),
                peak_position=int(pos[peak]), peak_delta=float(delta[peak]),
                peak_exposed=bool(direct[peak]))


def run(base, prompts, n, dump=None, calibration_dir=None, protection=None, diagnostics=False, prompt_only=False, repair=None):
    if repair is not None and (protection is None or calibration_dir is None):
        raise ValueError("restoration requires calibration and protection")
    if prompt_only and dump is None:
        raise ValueError("prompt-only requires a single dump")
    torch.set_num_threads(2)
    root = base/"mistral5-ref-out"
    release = base/"mistral5-nano-release"
    control_ids = np.load(root/"meng/sub67_moe_topk_ids.npy")
    selected = np.argsort(-np.bincount(control_ids.ravel(), minlength=512), kind="stable")[:n]
    model = ref.Model(ref.Store(release), json.loads((release/"params.json").read_bytes()), keep_weights=True)
    lines = (base/"mistral5-nano-packed/fixed-prompts.txt").read_text().splitlines()
    data, prompt_targets, subsets, eval_tokens = [], [], [], []
    if dump is not None:
        prompts = [0]
    for i in prompts:
        folder = dump if dump is not None else root/f"f{i}"
        text = (folder/"ids.txt").read_text() if dump is not None else lines[i-1]
        tokens = np.array(list(map(int, text.split(","))), np.int64)
        eval_tokens.append(tokens)
        steps = prepare(model, folder, tokens, prompt_only)
        data.extend(steps)
        prompt_targets.extend([*tokens[1:], *([-1]*len(steps))])
        subsets.extend([i]*(len(tokens)+len(steps)-1))
    ids = torch.cat([s[1] for s in data])
    hits = np.isin(ids.numpy(),selected)
    targets = torch.tensor(prompt_targets)
    print("prepared", len(ids), "positions", int(hits.sum()), "hits", flush=True)
    formats = FORMATS
    calibration, records = None, {}
    if calibration_dir is not None:
        if dump is not None and dump.resolve() == calibration_dir.resolve():
            raise ValueError("calibration and evaluation overlap")
        cal_tokens = np.array(list(map(int, (calibration_dir/"ids.txt").read_text().split(","))), np.int64)
        if any(np.array_equal(cal_tokens, seq) for seq in eval_tokens):
            raise ValueError("duplicate calibration text")
        cal_step, = prepare(model, calibration_dir, cal_tokens)
        calibration = cal_step[2]
        formats = FORMATS + ("activation",)
    if protection is not None:
        if (calibration is not None and repair is None) or protection["selected"] != selected.tolist():
            raise ValueError("incompatible selection")
        if set(protection["policies"]) != {"frequency", "sensitivity"}:
            raise ValueError("unexpected policy")
        excluded = {protection["calibration_ids_sha256"], *protection.get("additional_calibration_sha256", [])}
        for seq in eval_tokens:
            if hashlib.sha256(seq.astype("<i8").tobytes()).hexdigest() in excluded:
                raise ValueError("calibration sequence used for evaluation")
        for cfg in protection["policies"].values():
            if len(set(cfg["keep"])) != 8 or not set(cfg["keep"]).issubset(selected):
                raise ValueError("invalid protection set")
        formats = ("original", "lossless", "adaptive-all", "frequency", "sensitivity")
    if repair is not None:
        if hashlib.sha256(cal_tokens.astype("<i8").tobytes()).hexdigest() != protection["calibration_ids_sha256"]:
            raise ValueError("wrong restoration calibration")
        if repair_mode(repair)=="mixed":
            from m5_stream_mixed_gate import audit
            sweep = json.loads(Path("bench/m5_stream_sweep_calibration.json").read_bytes())
            if not audit(repair,sweep,protection)["passed"]:
                raise ValueError("mixed calibration failed")
        keep = protection["policies"]["sensitivity"]["keep"]
        expected = set(map(str,set(selected)-set(keep)))
        if set(repair["records"]) != expected:
            raise ValueError("wrong restoration expert set")
        size = len(keep)*codec.ROW2 + sum(r[repair_mode(repair)]["bytes"] for r in repair["records"].values())
        if size != repair["payload"][repair_mode(repair)] or size > .85*n*codec.ROW2:
            raise ValueError("wrong restoration budget")
        formats += (repair_mode(repair),)
    sums = aggregate(model, data, set(selected), calibration, records, formats, protection, repair)
    states = []
    for name in formats:
        states.append(suffix(model, data, sums[name]))
        print("replayed", name, flush=True)
    if not torch.equal(states[0], states[1]):
        raise ValueError("lossless control changed hidden states")
    archived = suffix(model, data, sums["original"], archived=True)
    reference = torch.cat([read(path, "final_normed") for path, *_ in data])
    a, *others, replay, recorded = head(model, torch.cat([*states, archived, reference])).chunk(len(states)+2)
    if not torch.equal(a, others[0]):
        raise ValueError("lossless control changed logits")
    offset, drift = 0, 0.
    for path, step_ids, _, _ in data:
        offset += len(step_ids)
        saved = read(path,"logits")[-1]
        drift = max(drift,float((recorded[offset-1]-saved).abs().max()))
        if not torch.allclose(recorded[offset-1], saved, rtol=0, atol=1e-3):
            raise ValueError(f"head control mismatch {path}, max {drift}")
    counts = dict(positions=len(ids), hits=int(hits.sum()), active_experts=int(len(np.unique(ids.numpy()[hits]))),
                  max_logit_drift=drift, selected=selected.tolist())
    masks = {"all": torch.ones(len(ids), dtype=torch.bool), "hit": torch.from_numpy(hits.any(1)),
             "prompt_next": targets >= 0, "generation": targets < 0}
    if protection is not None:
        counts["plan_sha256"] = hashlib.sha256(json.dumps(protection,sort_keys=True).encode()).hexdigest()
        for policy, cfg in protection["policies"].items():
            changed = hits & ~np.isin(ids.numpy(), cfg["keep"])
            counts[policy+"_compressed_calls"] = int(changed.sum())
            masks[policy+"_touch"] = torch.from_numpy(changed.any(1))
    if dump is None:
        masks.update({f"f{i}": torch.tensor(subsets)==i for i in prompts})
    else:
        counts["fixture"] = dump.name
        if prompt_only:
            counts["input_sha256"] = hashlib.sha256(tokens.astype("<i8").tobytes()).hexdigest()
        if not torch.equal(archived, reference):
            raise ValueError("fresh reference tail did not replay exactly")
        if not torch.equal(archived, states[0]):
            raise ValueError("fresh reference expert aggregation mismatch")
    counts.update(reconstructed_vs_archived_moe=metrics(a,replay,None,masks["all"]),
                  current_tail_vs_archived=metrics(replay,recorded,None,masks["all"]))
    print("control", counts,flush=True)
    results = {}
    for name, b in zip(formats[1:], others, strict=True):
        results[name] = {k:metrics(a,b,targets if k=="prompt_next" else None,mask)
                         for k,mask in masks.items() if mask.any()}
        print(name,results[name]["all"], flush=True)
    if calibration is not None and repair is None:
        if not records or any(r["adaptive"]["bytes"] != r["activation"]["bytes"] for r in records.values()):
            raise ValueError("unequal record sizes")
        counts["calibration_ids_sha256"] = hashlib.sha256(cal_tokens.astype("<i8").tobytes()).hexdigest()
        counts["records"] = records
    report = dict(control=counts, results=results)
    if repair is not None:
        report["restoration"] = dict(payload_bytes=size, calibration_sha256=protection["calibration_ids_sha256"],
            manifest_sha256=hashlib.sha256(json.dumps(repair,sort_keys=True).encode()).hexdigest())
    if dump is not None and len(data) > 1:
        steps = len(data)-1
        gen = [step[0] for step in data[1:]]
        if gen != [dump/f"gen{i:03d}" for i in range(steps)] or any(len(s[1]) != 1 for s in data[1:]):
            raise ValueError("noncontiguous generation trace")
        predictions = {name: logits[-steps-1:-1].argmax(1).tolist()
                       for name, logits in zip(formats, [a,*others], strict=True)}
        for path, token in zip(gen, predictions["original"], strict=True):
            if not torch.equal(read(path,"emb"), model.s.f32("tok_embeddings.weight",rows=np.array([token]))):
                raise ValueError("greedy token replay drift")
        report["forced_top1"] = predictions
        counts["input_sha256"] = hashlib.sha256(tokens.astype("<i8").tobytes()).hexdigest()
    if diagnostics:
        report["labels"] = {name:label_diagnostics(a, b, targets, subsets, eval_tokens)
                            for name,b in zip(formats[1:], others, strict=True)}
    if diagnostics and prompt_only and protection is not None:
        report["locality"] = {name: route_diagnostics(a,b,targets,masks[name+"_touch"])
                              for name,b in zip(formats[1:],others,strict=True)
                              if name in protection["policies"]}
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=Path.home()/".cache/inferensmotor")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prompt-only", action="store_true")
    ap.add_argument("--diagnostics", action="store_true")
    ap.add_argument("--calibration", type=Path)
    ap.add_argument("--protection", type=Path)
    ap.add_argument("--repair", type=Path)
    ap.add_argument("--dump", type=Path, help="Fresh single-sequence reference directory with ids.txt")
    ap.add_argument("--prompts", type=int, nargs="+", choices=range(1,5), default=[1,2,3,4])
    ap.add_argument("--experts", type=int, choices=range(1,513), default=32, metavar="N")
    args = ap.parse_args()
    with torch.inference_mode():
        report = run(args.base, args.prompts, args.experts, args.dump, args.calibration,
                     json.loads(args.protection.read_bytes()) if args.protection else None, args.diagnostics, args.prompt_only,
                     json.loads(args.repair.read_bytes()) if args.repair else None)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

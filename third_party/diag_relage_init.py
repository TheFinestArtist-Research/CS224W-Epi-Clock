"""Diagnose the P4 (RelAge-GNN LSO) fold 0 real stall: does the model's output depend on its input?

Usage (from Agent/):
    P4DIAG_LAST=<stalled run>/ours_last.pth P4DIAG_SEEDS=20 python -I third_party/diag_relage_init.py --lso-fold 0 --arm real \
        --max-epochs 1 --max-steps 300 --max-eval 150 --run-dir <scratch dir>

Wraps the runner's ``train`` hook. On its first call (epoch 1, before any step) it:
  1. prints the initial parameter sum and sha256 and the torch CPU / CUDA RNG hashes;
  2. runs the model in eval mode (no dropout) on the first K inner-train graphs, in order,
     and records the prediction per sample, the conv outputs, the gate weights and the
     merge layer's pre-ReLU output per node (the MLP input is ReLU of it);
  3. records the node inputs of those graphs (spread across samples and nodes, per feature);
  4. if P4DIAG_LAST names a checkpoint, loads it (the stalled run's ours_last.pth, epoch 9) and
     repeats step 2;
  5. if P4DIAG_SEEDS = n > 0, builds the model again with torch seeds 0 .. n-1 and repeats step 2
     on the first 16 graphs (how much the output varies at initialization, other weights);
  6. prints one JSON line (P4DIAG) and exits without training.
Only inner-train rows are used (no validation or test rows). Diagnostic only; not a result.
The 2026-10-16 output is results/third_party/relage_lso/diag_f0_real_init.json (two calls:
one with P4DIAG_LAST and P4DIAG_SEEDS=20, one for the node inputs).
"""
import hashlib
import time
import json
import os
import sys

import numpy as np

AGENT = os.getcwd()
sys.path[:0] = [os.path.join(AGENT, "third_party"), os.path.join(AGENT, "src")]
import run_relage  # noqa: E402

K = int(os.environ.get("P4DIAG_K", "48"))
LAST = os.environ.get("P4DIAG_LAST")

orig_install = run_relage.RelAgeHooks.install


def probe(model, dataset, device, torch):
    """Eval-mode forward on dataset[:K]; statistics of the internal activations."""
    acts = {}

    def keep(name):
        def hook(_m, _inp, out):
            acts[name] = out.detach().float().cpu()
        return hook
    hs = [getattr(model, n).register_forward_hook(keep(n)) for n in ("conv1", "conv2", "conv3", "merge_layer", "gate")]
    preds, ages = [], []
    merge_pos, merge_max, merge_mean, mlp_in = [], [], [], []
    conv_pos = {n: [] for n in ("conv1", "conv2", "conv3")}
    conv_sd_nodes = {n: [] for n in ("conv1", "conv2", "conv3")}
    alpha = []
    model.eval()
    with torch.no_grad():
        for data in dataset[:K]:
            data = data.to(device)
            out = model(data.x, data.edge_index1, data.edge_attr1, data.edge_index2, data.edge_attr2,
                        data.edge_index3, data.edge_attr3, data.batch)
            preds.append(float(out.flatten()[0]))
            ages.append(float(data.y.flatten()[0]))
            m = acts["merge_layer"].flatten()
            merge_pos.append(float((m > 0).float().mean()))
            merge_max.append(float(m.max()))
            merge_mean.append(float(m.mean()))
            mlp_in.append(torch.relu(m).numpy())
            for n in conv_pos:
                c = torch.relu(acts[n])
                conv_pos[n].append(float((c > 0).float().mean()))
                conv_sd_nodes[n].append(float(c.std(dim=0).mean()))
            alpha.append(torch.softmax(acts["gate"], dim=1).mean(dim=0).numpy())
            if len(preds) % 8 == 0:
                print(f"P4DIAG progress {len(preds)}/{K} {time.strftime('%X')}", file=sys.__stderr__, flush=True)
    for h in hs:
        h.remove()
    preds, ages = np.array(preds), np.array(ages)
    mlp_in = np.stack(mlp_in)                       # K x n_nodes
    return {
        "k": len(preds),
        "pred_mean": float(preds.mean()), "pred_sd": float(preds.std()),
        "pred_min": float(preds.min()), "pred_max": float(preds.max()),
        "age_sd": float(ages.std()),
        "corr_pred_age": float(np.corrcoef(preds, ages)[0, 1]) if preds.std() > 0 else None,
        "merge_preact_share_pos_mean": float(np.mean(merge_pos)),
        "merge_preact_share_pos_max": float(np.max(merge_pos)),
        "merge_preact_max": float(np.max(merge_max)),
        "merge_preact_mean": float(np.mean(merge_mean)),
        "mlp_input_nonzero_nodes_per_sample": float((mlp_in > 0).sum(axis=1).mean()),
        "mlp_input_sd_across_samples_mean_over_nodes": float(mlp_in.std(axis=0).mean()),
        "conv_share_pos": {n: float(np.mean(v)) for n, v in conv_pos.items()},
        "conv_sd_across_nodes": {n: float(np.mean(v)) for n, v in conv_sd_nodes.items()},
        "gate_alpha_mean": [float(a) for a in np.mean(alpha, axis=0)],
    }


def install(self):
    orig_install(self)
    ns = self.ns
    inner = ns["train"]

    def train(train_loader, model, optimizer, criterion, epoch):
        import torch
        params = [p.detach().double().cpu() for p in model.parameters()]
        h = hashlib.sha256()
        for p in params:
            h.update(p.float().numpy().tobytes())
        res = {"init": {
            "n_params": int(sum(p.numel() for p in params)),
            "param_sum": float(sum(p.sum() for p in params)),
            "param_sha256": h.hexdigest()[:16],
            "cpu_rng": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()[:16],
            "cuda_rng": hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()[:16]
            if torch.cuda.is_available() else None,
            "merge_layer_weight_sum": float(model.merge_layer.weight.detach().sum()),
            "merge_layer_bias": float(model.merge_layer.bias.detach().item()),
        }}
        device = ns["device"]
        xs = torch.stack([d.x.float().cpu() for d in train_loader.dataset[:K]])   # K x nodes x features
        res["x"] = {"shape": list(xs.shape),
                    "sd_across_samples_mean_over_nodes": [float(v) for v in xs.std(dim=0).mean(dim=0)],
                    "mean_abs": [float(v) for v in xs.abs().mean(dim=(0, 1))],
                    "max_abs": [float(v) for v in xs.abs().amax(dim=(0, 1))],
                    "sd_across_nodes": [float(v) for v in xs[0].std(dim=0)],
                    "age_first5": [float(d.y.flatten()[0]) for d in train_loader.dataset[:5]],
                    "x0_first5_nodes_samples01": xs[:2, :5, 0].tolist()}
        print("P4DIAG x " + json.dumps(res["x"]), file=sys.__stderr__, flush=True)
        res["init"]["probe"] = probe(model, train_loader.dataset, device, torch)
        if LAST:
            st = torch.load(LAST, map_location=device, weights_only=True)
            model.load_state_dict(st["model"])
            res["last"] = {"path": LAST, "epoch": int(st["epoch"]),
                           "merge_layer_weight_sum": float(model.merge_layer.weight.detach().sum()),
                           "merge_layer_bias": float(model.merge_layer.bias.detach().item()),
                           "probe": probe(model, train_loader.dataset, device, torch)}
        n_seeds = int(os.environ.get("P4DIAG_SEEDS", "0"))
        if n_seeds:
            degs = ns["load_degree_info_torch"].__self__.degree_vectors
            sweep = []
            for sd in range(n_seeds):
                torch.manual_seed(sd)
                m = ns["MultiGraphNet"](*degs).to(device)
                pr = probe(m, train_loader.dataset[:16], device, torch)
                sweep.append({"seed": sd, "pred_sd": pr["pred_sd"], "merge_preact_share_pos_mean": pr["merge_preact_share_pos_mean"],
                              "mlp_input_nonzero_nodes_per_sample": pr["mlp_input_nonzero_nodes_per_sample"]})
                print(f"P4DIAG seed {sd}: {sweep[-1]}", file=sys.__stderr__, flush=True)
                del m
            res["seed_sweep"] = sweep
        print("P4DIAG " + json.dumps(res), flush=True)
        sys.stdout.flush()
        os._exit(0)
        return inner(train_loader, model, optimizer, criterion, epoch)

    ns["train"] = train


run_relage.RelAgeHooks.install = install
sys.argv = ["third_party/run_relage.py"] + sys.argv[1:]
run_relage.main()

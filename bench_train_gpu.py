#!/usr/bin/env python3
"""GPU training strong-scaling benchmark for the INCITE scaling figure.

Runs the *real* production model (the v8 eSEN backbone + direct property
heads) and the *real* DDP training step on a fixed dataset, swept over

    world_size = 1, 2, 4, 8, 16  GPUs (NVIDIA A100, Perlmutter).

This is the self-contained (portable) edition: the model code lives in the
bundled ``src/`` and the corpus is the bundled ``dataset/P_S_Cl_bench`` (10
representative molecules replicated to a fixed size by make_mini_dataset.py).
It measures the *parallel-scaling shape*; absolute throughput is
machine-dependent and not expected to match the original Perlmutter run.

Strong scaling: the dataset is a fixed size D.  The data loader splits it
across ranks (D/W molecules per rank) and every rank runs the same fixed
number of mini-batches per epoch -- so the *total* work per epoch is fixed
at D molecule-gradients and the per-epoch wall-clock should fall ~1/W as
GPUs are added.  Gradient all-reduce happens inside DDP's backward(), so
the measured time includes real inter-GPU communication.

Launched once per world_size by submit_train_gpu.sh via torchrun (which sets
RANK / WORLD_SIZE / LOCAL_RANK).  Rank 0 appends one row to
results/gpu_train_scaling.csv:

    world_size, per_epoch_sec, total_molecules, throughput_mol_per_s

Warm-up epochs (CUDA init, autotune, caching allocator) are discarded; the
timed region is barrier-synchronized and reports the slowest rank.
"""
import csv
import os
import sys
import time

import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE  # self-contained: model code and dataset are bundled here
sys.path.insert(0, os.path.join(ROOT, "src"))

# e3nn constants.pt needs slice allowlisted under torch 2.6
torch.serialization.add_safe_globals([slice])

from data import dataloader          # noqa: E402
from model.xyz2graph import sampler  # noqa: E402
from train import trainer           # noqa: E402
from util_basis import read_basis    # noqa: E402

from bench_load_params import load_params as _load_params  # noqa: E402


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "config_bench.ini")
    n_warmup = int(os.environ.get("BENCH_WARMUP", "3"))
    n_timed = int(os.environ.get("BENCH_EPOCHS", "8"))

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    params = _load_params(config_path)
    params["world_size"] = world_size

    # Backend: nccl (RCCL on ROCm) for real GPU gradient all-reduce; override
    # with BENCH_BACKEND=gloo for a CPU-side all-reduce. Set the CUDA device
    # BEFORE init_process_group so the nccl/RCCL communicator binds correctly.
    backend = os.environ.get(
        "BENCH_BACKEND", "nccl" if torch.cuda.is_available() else "gloo")
    if world_size > 1:
        device = local_rank % max(1, torch.cuda.device_count())
        if torch.cuda.is_available():
            torch.cuda.set_device(device)
        dist.init_process_group(backend)
        rank = dist.get_rank()
    else:
        device = 0
        if torch.cuda.is_available():
            torch.cuda.set_device(device)

    OPS = params["OPS"]
    scaling = params["scaling"]
    element_list = params["element_list"]
    N_batches = params["N_batches"]
    backbone_type = params.get("backbone_type", "esen")
    backbone_config = params.get("backbone_config", None)
    delta_learning = params.get("delta_learning", True)
    delta_baseline = str(params.get("delta_baseline", "bp86")).strip()
    alpha_head = str(params.get("alpha_head", "sum")).strip().lower()
    egap_pooling = str(params.get("egap_pooling", "mean")).strip().lower()

    if rank == 0:
        print(f"[bench] world_size={world_size}  N_batches={N_batches}  "
              f"warmup={n_warmup} timed={n_timed}", flush=True)
        print(f"[bench] backbone={backbone_type} alpha_head={alpha_head}", flush=True)

    # ── data ────────────────────────────────────────────────────────────────
    read_basis(path=os.path.join(ROOT, "src", "util_basis"), savefile=True)
    loader = dataloader(device=device, element_list=element_list,
                        path=os.path.join(ROOT, "dataset"),
                        starting_basis="def2-SVP")
    data, labels, _obs, _chg, _ = loader.load_data(
        params["datagroup"], rank, world_size,
        delta_learning=delta_learning, delta_baseline=delta_baseline, load_obs=False)
    train_sampler = sampler(data, labels, device)
    n_local = len(train_sampler)
    print(f"[rank {rank}] device={device}  local molecules={n_local}", flush=True)

    # ── model ────────────────────────────────────────────────────────────────
    tr = trainer(device, nodeRDM_flag=False)
    if world_size > 1:
        tr.build_ddp_model(scaling=scaling, element_list=element_list,
                           backbone_type=backbone_type, backbone_config=backbone_config,
                           alpha_head=alpha_head)
    else:
        tr.build_model(scaling=scaling, element_list=element_list,
                       backbone_type=backbone_type, backbone_config=backbone_config,
                       alpha_head=alpha_head)
    tr.configure_egap_pooling(egap_pooling)
    tr.build_optimizer(lr=params["lr_init"])

    os.environ.setdefault("OUTPUT_DIR", os.path.join(HERE, "_train_scratch"))
    os.makedirs(os.environ["OUTPUT_DIR"] + "/loss", exist_ok=True)
    os.environ.setdefault("EPOCH", "0")

    def _epoch():
        tr.run_model(train_sampler, steps=1, N_batches=N_batches,
                     op_names=OPS, do_backward=True, time_stat=False)

    # ── warm-up (discarded) ──────────────────────────────────────────────────
    for e in range(n_warmup):
        _epoch()
        if rank == 0:
            print(f"[bench] warmup epoch {e+1}/{n_warmup} done", flush=True)

    # ── timed region (barrier-synchronized, slowest rank wins) ───────────────
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
    if world_size > 1:
        dist.barrier()
    t0 = time.time()
    for e in range(n_timed):
        _epoch()
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
    if world_size > 1:
        dist.barrier()
    elapsed = time.time() - t0

    # slowest rank = effective wall clock; total molecules = sum over ranks.
    # Reduce on the GPU device when the backend is nccl/RCCL (which has no CPU
    # backend); gloo can reduce CPU tensors directly.
    if world_size > 1:
        red_dev = (f"cuda:{device}" if (backend == "nccl" and torch.cuda.is_available())
                   else "cpu")
        el = torch.tensor([elapsed], dtype=torch.float64, device=red_dev)
        dist.all_reduce(el, op=dist.ReduceOp.MAX)
        elapsed = float(el.item())
        nt = torch.tensor([float(n_local)], dtype=torch.float64, device=red_dev)
        dist.all_reduce(nt, op=dist.ReduceOp.SUM)
        total_mol = float(nt.item())
    else:
        total_mol = float(n_local)

    per_epoch = elapsed / n_timed
    throughput = total_mol / per_epoch

    if rank == 0:
        out = os.path.join(HERE, "results", "gpu_train_scaling.csv")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        new = not os.path.isfile(out)
        with open(out, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["world_size", "per_epoch_sec", "total_molecules",
                            "throughput_mol_per_s"])
            w.writerow([world_size, f"{per_epoch:.4f}", int(total_mol),
                        f"{throughput:.2f}"])
        print(f"[bench] world_size={world_size}  per_epoch={per_epoch:.3f}s  "
              f"total_mol={int(total_mol)}  throughput={throughput:.1f} mol/s",
              flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Expand the 10-molecule seed into a fixed-size benchmark corpus.

The strong-scaling benchmark needs a corpus large enough to split across up
to 16 ranks, but the *identity* of the molecules is irrelevant to a timing
measurement -- only their count and per-molecule cost matter.  So we ship
just 10 real molecules (``dataset_seed/``) and replicate them round-robin to
``dataset/P_S_Cl_bench/`` here.  The recipient therefore only ever receives
10 real data points, while still getting a representative ~2000-molecule
strong-scaling workload.

    python make_mini_dataset.py [--n 1920] [--out dataset/P_S_Cl_bench]

Writes basic/<id>_<formula>.json, obs/<id>.json, obs_bp86/<id>.json for
ids 1..N.  Re-running is idempotent (the target group is rebuilt).
"""
import argparse
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1920,
                    help="number of molecules in the benchmark corpus (default 1920)")
    ap.add_argument("--seed-dir", default=os.path.join(HERE, "dataset_seed"))
    ap.add_argument("--out", default=os.path.join(HERE, "dataset", "P_S_Cl_bench"))
    args = ap.parse_args()

    basic_dir = os.path.join(args.seed_dir, "basic")
    seeds = []
    for f in sorted(os.listdir(basic_dir)):
        if not f.endswith(".json"):
            continue
        mid, formula = f.split("_", 1)          # "222", "C1H4Si1.json"
        formula = formula[:-5]                   # strip ".json"
        seeds.append((mid, formula))
    if not seeds:
        raise SystemExit(f"no seed molecules found in {basic_dir}")

    # The loader splits the corpus across W ranks and packs each rank into
    # N_batches mini-batches.  If n/W is not a multiple of N_batches the last
    # batch can come out empty and training errors with "vstack expects a
    # non-empty TensorList".  For the default sweep (world_size up to 16,
    # N_batches=10) a corpus size that is a multiple of 16*10 = 160 is always
    # safe; warn otherwise.
    SAFE = 160
    if args.n % SAFE != 0:
        rounded = max(SAFE, (args.n // SAFE) * SAFE)
        print(f"[mini] WARNING: --n={args.n} is not a multiple of {SAFE}; the "
              f"default world_size=1..16 / N_batches=10 sweep may hit empty "
              f"batches. Consider --n {rounded}.")
    print(f"[mini] {len(seeds)} seed molecules -> {args.n}-molecule corpus")

    # fresh output dirs
    for sub in ("basic", "obs", "obs_bp86"):
        d = os.path.join(args.out, sub)
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)
    # drop any stale preprocessing caches from a previous size
    for sub in ("tmp", "tmp_baseline_bp86"):
        d = os.path.join(args.out, sub)
        if os.path.isdir(d):
            shutil.rmtree(d)

    for i in range(1, args.n + 1):
        src_id, formula = seeds[(i - 1) % len(seeds)]
        shutil.copy2(os.path.join(args.seed_dir, "basic", f"{src_id}_{formula}.json"),
                     os.path.join(args.out, "basic", f"{i}_{formula}.json"))
        shutil.copy2(os.path.join(args.seed_dir, "obs", f"{src_id}.json"),
                     os.path.join(args.out, "obs", f"{i}.json"))
        shutil.copy2(os.path.join(args.seed_dir, "obs_bp86", f"{src_id}.json"),
                     os.path.join(args.out, "obs_bp86", f"{i}.json"))

    print(f"[mini] wrote {args.n} molecules to {args.out}")


if __name__ == "__main__":
    main()

"""Pool of usable labelled clients, and random chunks drawn from it with resampling.

    python -m dr.pool --labels-file /path/labels.xlsx --outputs-dir $STUDY/outputs \
        --data-dir $STUDY/chunks [--n-chunks 100 --chunk-size 20 --seed 42]

1. Pool: clients with a valid class AND a successful ICF profile from EVERY listed model
   (default: every model in config/models.yaml), read from <outputs-dir>/<model>/icf/icf.jsonl.
2. Chunks: each chunk is --chunk-size distinct clients drawn uniformly at random from the pool,
   independently of the other chunks (a client can appear in many chunks, never twice in one).
   The class mix of a chunk is whatever the draw gives.

Writes <data-dir>/pool.csv (client_id, class, confidence, times_drawn), <data-dir>/chunks.xlsx
and chunks_meta.json (chunk IDs R001, R002, ...), and <outputs-dir>/excluded_clients.csv for the
listed models (empty: every pooled client has every profile), which the rating and allocation
steps require.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from patient_assignment.cohort import normalize_id
from patient_assignment.inputs import read_table

from .common import Workspace, classes_config, file_sha256, models_config, now, write_json_atomic
from .labels import DEFAULT_ID_COLUMN, as_class, blank, find_column, icf_status


def draw_chunks(pool, n_chunks, chunk_size, seed):
    """[[client_id, ...], ...]: each chunk a uniform sample without replacement from ``pool``."""
    if chunk_size > len(pool):
        raise ValueError(f"--chunk-size {chunk_size} exceeds the pool ({len(pool)} clients)")
    rng = random.Random(seed)
    ordered = sorted(pool)
    return [rng.sample(ordered, chunk_size) for _ in range(n_chunks)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--labels-file", type=Path, required=True)
    p.add_argument("--sheet", default=None)
    p.add_argument("--id-column", default=DEFAULT_ID_COLUMN)
    p.add_argument("--class-column", default=None)
    p.add_argument("--confidence-column", default=None)
    p.add_argument("--outputs-dir", type=Path, required=True,
                   help="Study outputs: holds <model>/icf/icf.jsonl; excluded_clients.csv is written here")
    p.add_argument("--data-dir", type=Path, required=True,
                   help="New folder for pool.csv, chunks.xlsx and chunks_meta.json")
    p.add_argument("--models", nargs="+", default=list(models_config()["models"]))
    p.add_argument("--n-chunks", type=int, default=100)
    p.add_argument("--chunk-size", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prefix", default="R", help="Chunk ID prefix (R -> R001, R002, ...)")
    p.add_argument("--force", action="store_true", help="Overwrite an existing chunks.xlsx")
    p.add_argument("--min-icf-share", type=float, default=0.0,
                   help="Stop (exit 1) if any model has a successful ICF for fewer than this share "
                        "of the labelled clients, e.g. 0.9 (guards against an unfinished ICF run)")
    args = p.parse_args(argv)
    ws = Workspace(args.data_dir, args.outputs_dir)
    if ws.chunks_file.exists() and not args.force:
        p.error(f"{ws.chunks_file} exists; pass --force to overwrite (results keyed to the old "
                "chunks would no longer match)")

    frame = read_table(args.labels_file, args.sheet)
    id_col = find_column(frame, args.id_column, r"client.*id", "id")
    class_col = find_column(frame, args.class_column, r"class", "class")
    conf_col = find_column(frame, args.confidence_column, r"confiden", "confidence")
    frame = frame[~frame[id_col].map(blank)].copy()
    frame["client_id"] = frame[id_col].map(normalize_id)
    frame = frame.drop_duplicates("client_id", keep="first")
    frame["class"] = frame[class_col].map(lambda v: None if blank(v) else as_class(v))
    frame["confidence"] = frame[conf_col].map(lambda v: "" if blank(v) else str(v).strip())
    labelled = frame[frame["class"].isin(set(classes_config()["ids"]))].copy()
    ids = list(labelled["client_id"])
    ok = pd.Series(True, index=labelled.index)
    per_model = {}
    for model in args.models:
        status = icf_status(ws, model, ids)
        if status is None:
            p.error(f"No ICF file for {model} at {ws.icf(model)}")
        good = labelled["client_id"].map(status).eq("ok")
        per_model[model] = int(good.sum())
        ok &= good
    pool = labelled[ok]
    print(f"Clients in file: {len(frame)}; valid class: {len(labelled)}")
    for model, n in per_model.items():
        print(f"  ICF ok {model:<20} {n}")
    print(f"Pool (ICF ok for all {len(args.models)} models): {len(pool)}")
    short = {m: n for m, n in per_model.items() if n < args.min_icf_share * len(labelled)}
    if short:
        print(f"error: ICF below {args.min_icf_share:.0%} of {len(labelled)} labelled clients for "
              f"{short}; finish the ICF run first (nothing written)", file=sys.stderr)
        return 1
    if pool.empty:
        p.error("the pool is empty; check --outputs-dir and that the client IDs match")

    chunks = draw_chunks(list(pool["client_id"]), args.n_chunks, args.chunk_size, args.seed)
    width = max(3, len(str(args.n_chunks)))
    names = [f"{args.prefix}{j:0{width}d}" for j in range(1, args.n_chunks + 1)]
    rows = [{"chunk_id": name, "position": i, "client_id": c}
            for name, members in zip(names, chunks) for i, c in enumerate(members, start=1)]
    ws.data.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_excel(ws.chunks_file, index=False)

    drawn = Counter(c for members in chunks for c in members)
    pool_out = pool[["client_id", "class", "confidence"]].copy()
    pool_out["class"] = pool_out["class"].astype(int)
    pool_out["times_drawn"] = pool_out["client_id"].map(drawn).fillna(0).astype(int)
    pool_out.sort_values("client_id").to_csv(ws.data / "pool.csv", index=False)

    class_of = dict(zip(pool_out["client_id"], pool_out["class"]))
    per_chunk = pd.DataFrame([Counter(class_of[c] for c in m) for m in chunks]).fillna(0).astype(int)
    per_chunk = per_chunk.reindex(columns=sorted(set(class_of.values())), fill_value=0)
    pool_share = pool_out["class"].value_counts(normalize=True).sort_index() * 100
    print("\nClass mix: pool % vs. chunks (mean, min, max clients of each class per chunk)")
    print(pd.DataFrame({"pool n": pool_out["class"].value_counts().sort_index(),
                        "pool %": pool_share.round(1),
                        "chunk mean": per_chunk.mean().round(2),
                        "chunk min": per_chunk.min(), "chunk max": per_chunk.max()}).to_string())
    times = pool_out["times_drawn"]
    print(f"\nTimes a pooled client is drawn: mean {times.mean():.1f}, min {times.min()}, "
          f"max {times.max()}; never drawn: {int((times == 0).sum())}")
    print("Confidence in the pool: " + ", ".join(
        f"{k or 'missing'} {v}" for k, v in pool_out["confidence"].value_counts().items()))

    write_json_atomic(ws.chunks_meta, {
        "created_at": now(),
        "kind": "labelled_random_with_replacement",
        "labels_file": str(args.labels_file.resolve()),
        "labels_sha256": file_sha256(args.labels_file),
        "id_column": id_col,
        "class_column": class_col,
        "confidence_column": conf_col,
        "outputs_dir": str(args.outputs_dir.resolve()),
        "models": args.models,
        "n_pool": len(pool_out),
        "pool_class_counts": {str(k): int(v) for k, v in pool_out["class"].value_counts().sort_index().items()},
        "n_chunks": args.n_chunks,
        "chunk_size": args.chunk_size,
        "seed": args.seed,
        "rng": "Python random.Random(seed); pool IDs sorted; one rng.sample per chunk",
        "chunks": dict(zip(names, chunks)),
    })

    from .exclusions import build

    rows_excluded, total = build(ws, args.models)
    print(f"\nWrote {ws.data / 'pool.csv'}, {ws.chunks_file}, {ws.chunks_meta}")
    print(f"Exclusions for {len(args.models)} models: {len(rows_excluded)} of {total} chunk slots "
          f"-> {ws.excluded}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

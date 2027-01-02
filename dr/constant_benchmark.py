"""Equal-complexity benchmark: the OR decision when every client gets the same class.

    python -m dr.constant_benchmark --models qwen35-4b --class 3 --workers 16 \
        --benchmark-file chunks/pool.csv --data-dir chunks --outputs-dir outputs

Every chunk x load profile is solved exactly like a label pool (same model, seeds, tolerance and
time limit), with the rating replaced by one constant class, and its solutions are evaluated
against the clinician labels exactly like the LLM pools. No LLM is involved, so the result is the
same for every model; --models only names the one whose cohorts (chunks after exclusions) are read.

Output: outputs/constant_benchmark/class<k>.jsonl, one record per chunk x load profile. Finished
scenarios are skipped when the command is run again; failed ones are tried again.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

from .candidates import pool
from .common import (
    PROFILE_IDS,
    JsonlStore,
    Workspace,
    add_gurobi_argument,
    add_workspace_argument,
    apply_gurobi_license,
    classes_config,
    now,
    sha256_text,
    stable_json,
    study_config,
)
from .context import cohorts
from .evaluate import benchmark_classes
from .or_bridge import (
    Solver,
    evaluate_against,
    feasible_capacity,
    instance,
    label_weights,
    load_profiles,
    selection_seeds,
)

ALGORITHM = "dr-constant-benchmark-v1"


def store_path(ws, class_id):
    return ws.outputs / "constant_benchmark" / f"class{class_id}.jsonl"


def solve(task):
    """One scenario in a worker process; returns the record to store."""
    header = {k: task[k] for k in ("key", "chunk_id", "profile", "class", "identity")}
    clients, clinicians = task["clients"], task["clinicians"]
    try:
        if not feasible_capacity(clients, clinicians):
            raise ValueError("infeasible capacity")
        with Solver() as solver:
            inst = instance(task["chunk_id"], clients, task["profile"], clinicians)
            weights = label_weights(task["labels"])
            optimum, reference = solver.benchmark(inst, weights, task["benchmark_seed"])
            found = pool(solver, None, None, "label", task["profile"], clinicians,
                         task["chunk_id"], {c: {"value": task["class"]} for c in clients},
                         task["seeds"])
            rows = [evaluate_against(inst, weights, optimum,
                                     found["candidates"][s["candidate_index"]]["assignment"], reference)
                    for s in found["solutions"]]
    except (ValueError, RuntimeError) as exc:
        return {**header, "parse_ok": False, "error": str(exc), "created_at": now()}
    return {**header, "parse_ok": True, "n_distinct": found["n_distinct"],
            "proxy_regret": statistics.fmean(r["proxy_regret"] for r in rows),
            "exact_assignment_pct": statistics.fmean(r["exact_assignment_pct"] for r in rows),
            "regret_by_seed": [r["proxy_regret"] for r in rows], "created_at": now()}


def run(ws, model, class_id, classes_for, workers=1, chunk_ids=None):
    store = JsonlStore(store_path(ws, class_id))
    profiles, seeds = load_profiles(), selection_seeds()
    benchmark_seed = int(study_config()["evaluation"]["benchmark_seed"])
    with Solver() as solver:
        settings = {"algorithm": ALGORITHM, "seeds": seeds, "benchmark_seed": benchmark_seed,
                    "solver": solver.parameters(), "classes_sha256": classes_config()["sha256"]}
    tasks, reused = [], 0
    for chunk_id, cohort in cohorts(ws, model, chunk_ids).items():
        clients = [c for c, _ in cohort]
        for profile in PROFILE_IDS:
            labels = classes_for(profile)
            missing = [c for c in clients if c not in labels]
            if missing:
                raise ValueError(f"chunk {chunk_id}: {len(missing)} clients have no clinician class")
            task = {"key": f"{chunk_id}|{profile}", "chunk_id": str(chunk_id), "profile": profile,
                    "class": class_id, "clients": clients, "clinicians": profiles[profile],
                    "labels": {c: labels[c] for c in clients}, "seeds": seeds,
                    "benchmark_seed": benchmark_seed}
            task["identity"] = sha256_text(stable_json({**settings, **task}))
            old = store.get(task["key"])
            if old and old.get("parse_ok") and old.get("identity") == task["identity"]:
                reused += 1
            else:
                tasks.append(task)
    print(f"class {class_id}: {len(tasks)} scenarios to solve, {reused} already done", flush=True)
    failed = finished = 0

    def keep(record):
        nonlocal failed, finished
        store.append([record])
        finished += 1
        failed += not record["parse_ok"]
        if finished % 25 == 0 or finished == len(tasks):
            print(f"  {finished}/{len(tasks)} ({failed} failed)", flush=True)

    if workers <= 1:
        for task in tasks:
            keep(solve(task))
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as executor:
            for future in as_completed([executor.submit(solve, t) for t in tasks]):
                keep(future.result())
    return {"solved": finished - failed, "reused": reused, "failed": failed}


def main(argv=None):
    ids = classes_config()["ids"]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--models", nargs="+", required=True, help="the first one's cohorts are used")
    p.add_argument("--class", dest="class_id", type=int, choices=ids, default=ids[len(ids) // 2],
                   help="class given to every client (default: the middle class)")
    p.add_argument("--workers", type=int, default=1, help="scenarios solved at the same time")
    p.add_argument("--benchmark-file", required=True, help="clinician classes, e.g. chunks/pool.csv")
    p.add_argument("--benchmark-sheet", default=None)
    p.add_argument("--benchmark-id-column", default="client_id")
    p.add_argument("--benchmark-class-column", default="class")
    p.add_argument("--chunk-ids", nargs="+", default=None)
    add_workspace_argument(p)
    add_gurobi_argument(p)
    args = p.parse_args(argv)
    apply_gurobi_license(args)
    ws = Workspace.from_args(args)
    counts = run(ws, args.models[0], args.class_id, benchmark_classes(args, ws), args.workers,
                 args.chunk_ids)
    print(f"wrote {store_path(ws, args.class_id)} {counts}")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())

"""Progress of the study: ICF and every operating point (pi, lambda), per model.

    python -m dr.progress --data-dir $STUDY/chunks --outputs-dir $STUDY/outputs \
        [--icf-data-dir $STUDY/icf_data] [--ops 4:label 5:allocation] [--models ...]

One row per operating point, one column per model: the share of records done (successful
records only); "-" means nothing written yet. Rating at pi5 and pi6 counts every clinician
state; allocation counts one call per chunk and state. --detail lists exact counts and the
number of infeasible allocations.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import PROFILE_IDS, Workspace, models_config

LAMBDAS = {"label": 1, "distribution": 2, "score": 3, "allocation": 4}
OPERATING_POINTS = [(r, o) for r in range(1, 7) for o in ("label", "distribution", "score")] + [
    (5, "allocation"), (6, "allocation")]


def parse_op(text):
    rung, _, output = text.partition(":")
    if output.isdigit():
        output = {v: k for k, v in LAMBDAS.items()}.get(int(output), output)
    op = (int(rung), output)
    if op not in OPERATING_POINTS:
        raise argparse.ArgumentTypeError(f"{text!r}: expected <pi>:<lambda>, e.g. 4:label or 5:4")
    return op


def ok_keys(path):
    """Keys whose LAST record succeeded (the store's rule), and how many are infeasible."""
    if not path.is_file():
        return None, 0
    last = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            last[r["key"]] = (bool(r.get("parse_ok")), r.get("feasible") is False)
    keys = {k for k, (ok, _) in last.items() if ok}
    return keys, sum(1 for ok, bad in last.values() if ok and bad)


SHORT = {"qwen35-0.8b": "Q0.8", "qwen35-2b": "Q2", "qwen35-4b": "Q4", "qwen35-27b": "Q27",
         "medgemma-4b": "MG4", "medgemma-1.5-4b": "MG1.5", "medgemma-27b": "MG27",
         "gemma3-4b": "G3-4", "llama31-8b": "L8", "mistral-small-24b": "MS24"}


def counts(ws, model, rung, output, chunks):
    """(done, expected, infeasible), or None when nothing is written yet."""
    slots = {f"{c}|{p}" for c, members in chunks.items() for p in members}
    profiles = PROFILE_IDS if rung >= 5 else (None,)
    done = expected = infeasible = 0
    seen = False
    for profile in profiles:
        if output == "allocation":
            path, want = ws.allocation(model, rung, profile), set(chunks)
        else:
            path, want = ws.rating(model, rung, output, profile), slots
        keys, bad = ok_keys(path)
        expected += len(want)
        if keys is not None:
            seen = True
            done += len(keys & want)
            infeasible += bad
    return (done, expected, infeasible) if seen else None


def percent(c):
    if c is None:
        return "-"
    done, expected, _ = c
    return "done" if done == expected else f"{100 * done / expected:.0f}%"


def main(argv=None):
    from .context import read_chunks

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True, help="Chunk folder (from dr.pool)")
    p.add_argument("--outputs-dir", type=Path, required=True)
    p.add_argument("--icf-data-dir", type=Path, default=None, help="Also show ICF progress")
    p.add_argument("--models", nargs="+", default=list(models_config()["models"]))
    p.add_argument("--ops", nargs="+", type=parse_op, default=None,
                   help="Operating points as pi:lambda (lambda by name or 1-4); default all")
    p.add_argument("--detail", action="store_true", help="Also list exact counts")
    args = p.parse_args(argv)
    width = max(len(m) for m in args.models) + 2
    if args.icf_data_dir:
        ws_icf = Workspace(args.icf_data_dir, args.outputs_dir)
        clients = {c for members in read_chunks(ws_icf).values() for c in members}
        print("ICF (ok / clients)")
        for model in args.models:
            keys, _ = ok_keys(ws_icf.icf(model))
            print(f"  {model:<{width}}" + ("-" if keys is None else f"{len(keys & clients)}/{len(clients)}"))
        print()
    ws = Workspace(args.data_dir, args.outputs_dir)
    if not ws.chunks_file.is_file():
        print(f"{ws.chunks_file} not found yet (run python -m dr.pool after the ICF step)")
        return 0
    chunks = read_chunks(ws)
    ops = args.ops or OPERATING_POINTS
    table = {(m, op): counts(ws, m, *op, chunks) for m in args.models for op in ops}
    short = [SHORT.get(m, m) for m in args.models]
    col = max(6, *(len(x) for x in short)) + 1
    print(f"{len(chunks)} chunks, {sum(map(len, chunks.values()))} chunk slots; "
          "cells = share of records done (\"-\" = not started)")
    print(f"{'pi  lambda':<20}" + "".join(f"{x:>{col}}" for x in short))
    for r, o in ops:
        print(f"{f'pi{r}  l{LAMBDAS[o]} {o}':<20}"
              + "".join(f"{percent(table[(m, (r, o))]):>{col}}" for m in args.models))
    if args.detail:
        print("\nmodel, pi, lambda: done / expected [infeasible allocations]")
        for (m, (r, o)), c in table.items():
            if c is not None:
                print(f"  {m:<{width}} pi{r} l{LAMBDAS[o]}: {c[0]}/{c[1]}"
                      + (f"  [{c[2]} infeasible]" if o == "allocation" else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

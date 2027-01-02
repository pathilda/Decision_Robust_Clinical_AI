"""Clinician-labelled study deck (reveal.js + Plotly, one self-contained HTML file).

Two steps, so that only aggregates leave the cluster:

1. ``collect`` (on the cluster, repository root): reads the clinician labels, the labelled
   chunks, the rating / candidate outputs and dr.evaluate's tables, and writes a small JSON
   of aggregates only (counts, sums, means, CIs; no client IDs, no text from notes).

       python build_labelled_deck.py collect \
           --labels-file /home/pathilda/Anonymization/Labeled_Sample.xlsx \
           --data-dir /home/pathilda/Anonymization/Labeled_chunks \
           --outputs-dir /scratch/pathilda/dr_outputs_labeled_od \
           --models qwen35-4b qwen35-27b medgemma-4b llama31-8b --chunk-ids L1 L2 L3 L4 L5 --exclude-or distribution:balanced \
           --out /scratch/pathilda/dr_outputs_labeled_od/deck/deck_data.json

2. ``render`` (anywhere; standard library only): puts the JSON into the deck template.

       python build_labelled_deck.py render --data deck_data.json --out slides.html            [--exclude-outputs score] [--inline-libs]

   The page loads reveal.js (cdnjs) and Plotly (jsdelivr) from CDNs. ``--inline-libs`` downloads them once and
   embeds them, so the file also works offline (about 5 MB).

Run ``python -m dr.evaluate ... --benchmark-name clinician`` first; ``collect`` reads
outputs/evaluation/clinician/{or_rows,allocation_rows}.csv.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "presentations" / "labelled_study" / "template.html"
PLACEHOLDER = "/*__DECK_DATA__*/null"
LIBS = {
    "https://cdnjs.cloudflare.com/ajax/libs/reveal.js/5.1.0/reset.min.css": "style",
    "https://cdnjs.cloudflare.com/ajax/libs/reveal.js/5.1.0/reveal.min.css": "style",
    "https://cdnjs.cloudflare.com/ajax/libs/reveal.js/5.1.0/reveal.min.js": "script",
    "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js": "script",
}
MODEL_NAMES = {
    "medgemma-4b": ("MedGemma 4B", "MG-4B"),
    "medgemma-27b": ("MedGemma 27B", "MG-27B"),
    "qwen35-4b": ("Qwen3.5 4B", "Q-4B"),
    "qwen35-27b": ("Qwen3.5 27B", "Q-27B"),
    "llama31-8b": ("Llama 3.1 8B", "L-8B"),
    "mistral-small-24b": ("Mistral Small 24B", "MS-24B"),
    "qwen35-0.8b": ("Qwen3.5 0.8B", "Q-0.8B"),
    "qwen35-2b": ("Qwen3.5 2B", "Q-2B"),
    "gemma3-4b": ("Gemma 3 4B", "G3-4B"),
    "medgemma-1.5-4b": ("MedGemma 1.5 4B", "MG1.5-4B"),
}
# Cluster bootstrap over chunks (the template's browser code uses the same generator, so that
# intervals recomputed there are drawn from the same resampled chunks).
BOOT_DRAWS, BOOT_SEED = 2000, 20260101


def mulberry32(seed):
    """Small seeded generator of uniforms in [0, 1); identical to the one in template.html."""
    state = seed & 0xFFFFFFFF
    mask = 0xFFFFFFFF
    while True:
        state = (state + 0x6D2B79F5) & mask
        t = ((state ^ (state >> 15)) * (state | 1)) & mask
        t = ((t + (((t ^ (t >> 7)) * (t | 61)) & mask)) & mask) ^ t
        yield ((t ^ (t >> 14)) & mask) / 4294967296


class Bootstrap:
    """95% percentile intervals; the same resampled chunks are used for every cell and metric."""

    def __init__(self, chunk_ids, draws=BOOT_DRAWS, seed=BOOT_SEED):
        import numpy as np

        self.np, self.index = np, {c: i for i, c in enumerate(chunk_ids)}
        uniform, k = mulberry32(seed), len(chunk_ids)
        self.weights = np.zeros((draws, k))
        for b in range(draws):
            for _ in range(k):
                self.weights[b, int(next(uniform) * k)] += 1

    def interval(self, values):
        values = values[self.np.isfinite(values)]
        return [float(v) for v in self.np.percentile(values, [2.5, 97.5])] if len(values) else None

    def mean(self, rows):
        """rows: (chunk_id, value) per successful scenario; total / number in each draw."""
        np = self.np
        sums = np.zeros((len(self.index), 2))
        for chunk, value in rows:
            sums[self.index[chunk]] += (value, 1)
        total = self.weights @ sums
        with np.errstate(all="ignore"):
            return self.interval(np.where(total[:, 1] > 0, total[:, 0] / total[:, 1], np.nan))

    def agreement(self, parts, n_classes):
        """parts: (chunk_id, sums, table) per stored group; sums and tables are added per draw."""
        np = self.np
        sums = np.zeros((len(self.index), 6))
        tables = np.zeros((len(self.index), n_classes ** 2))
        for chunk, six, table in parts:
            sums[self.index[chunk]] += six
            for cell, count in table.items():
                tables[self.index[chunk], cell] += count
        return {"icc_ci": self.interval(icc_from_sums(np, self.weights @ sums)),
                "qwk_ci": self.interval(qwk_from_tables(np, self.weights @ tables, n_classes)),
                "icc": finite(icc_from_sums(np, sums.sum(axis=0, keepdims=True))[0])}


def finite(value):
    return float(value) if math.isfinite(value) else None


def icc_from_sums(np, s):
    """Consistency ICC(3,1) = 2 cov(x, y) / (var x + var y) from n, Sx, Sy, Sxx, Syy, Sxy."""
    n, x, y, xx, yy, xy = s.T
    spread = (n * xx - x * x) + (n * yy - y * y)
    with np.errstate(all="ignore"):
        return np.where(spread > 1e-9 * np.maximum(n * n, 1), 2 * (n * xy - x * y) / spread, np.nan)


def qwk_from_tables(np, t, k):
    t = t.reshape(-1, k, k)
    i, j = np.indices((k, k))
    penalty, n = (i - j) ** 2, t.sum(axis=(1, 2))
    expected = np.einsum("bi,bj,ij->b", t.sum(axis=2), t.sum(axis=1), penalty)
    with np.errstate(all="ignore"):
        return np.where(expected > 0, 1 - n * (t * penalty).sum(axis=(1, 2)) / expected, np.nan)


def confidence_name(value):
    import re

    text = re.sub(r"\s*confidence\s*", " ", str(value), flags=re.IGNORECASE).strip()
    return text.title() if text else "Missing"


# ----------------------------------------------------------------------------- collect
def collect(args):
    sys.path.insert(0, str(ROOT))
    import pandas as pd

    from dr.common import (
        ALLOCATION_RUNGS,
        CONFIG_DIR,
        PROFILE_IDS,
        RATING_OUTPUTS,
        RUNGS,
        JsonlStore,
        Workspace,
        classes_config,
        models_config,
        read_yaml,
        study_config,
    )
    from dr.labels import as_class, blank, find_column
    from dr.or_bridge import argmax_class
    from patient_assignment.cohort import normalize_id
    from patient_assignment.inputs import read_table
    from patient_assignment.proxy_inputs import agreement

    ws = Workspace(args.data_dir, args.outputs_dir)
    classes = classes_config()
    ids, scores = classes["ids"], classes["scores"]
    rungs = [r for r in RUNGS if r in (args.rungs or RUNGS)]
    allocation_rungs = [r for r in ALLOCATION_RUNGS if r in rungs]

    # ---- labels
    frame = read_table(args.labels_file, args.sheet)
    id_col = find_column(frame, args.id_column, r"client.*id", "id")
    class_col = find_column(frame, args.class_column, r"class", "class")
    conf_col = find_column(frame, args.confidence_column, r"confiden", "confidence")
    n_rows = len(frame)
    frame = frame[~frame[id_col].map(blank)].copy()
    frame["client_id"] = frame[id_col].map(normalize_id)
    frame = frame.drop_duplicates("client_id", keep="first")
    frame["class"] = frame[class_col].map(lambda v: None if blank(v) else as_class(v))
    frame["confidence"] = frame[conf_col].map(lambda v: "Missing" if blank(v) else confidence_name(v))
    label_of = {c: int(k) for c, k in zip(frame["client_id"], frame["class"]) if k in ids}
    conf_of = dict(zip(frame["client_id"], frame["confidence"]))
    rank = {"Very Low": 0, "Low": 1, "Mid": 2, "Medium": 2, "Moderate": 2, "High": 3,
            "Very High": 4, "Missing": 9}
    conf_order = sorted(frame["confidence"].unique(), key=lambda c: (rank.get(c, 5), c))

    chunks = pd.read_excel(ws.chunks_file, dtype=object)
    chunks["client_id"] = chunks["client_id"].map(normalize_id)
    chunks["chunk_id"] = chunks["chunk_id"].map(normalize_id)
    if args.chunk_ids:
        wanted = [normalize_id(c) for c in args.chunk_ids]
        unknown = sorted(set(wanted) - set(chunks["chunk_id"]))
        if unknown:
            raise SystemExit(f"--chunk-ids not in {ws.chunks_file}: {unknown}")
        chunks = chunks[chunks["chunk_id"].isin(wanted)]
    chunk_set = set(chunks["chunk_id"])
    used_ids = set(chunks["client_id"])

    def stats(part):
        cls = part["class"].map(lambda k: str(int(k)) if k in ids else "missing")
        return {
            "n": len(part),
            "class": {str(k): int((cls == str(k)).sum()) for k in ids},
            "class_missing": int((cls == "missing").sum()),
            "confidence": {c: int((part["confidence"] == c).sum()) for c in conf_order},
            "cross": {str(k): {c: int(((cls == str(k)) & (part["confidence"] == c)).sum())
                               for c in conf_order} for k in ids},
        }

    meta = json.loads(ws.chunks_meta.read_text(encoding="utf-8")) if ws.chunks_meta.is_file() else {}
    chunk_ids = list(dict.fromkeys(chunks["chunk_id"]))
    labels = {
        "n_rows": n_rows,
        "n_icf_all": meta.get("n_eligible", len(used_ids)),
        "conf_order": conf_order,
        "all": stats(frame),
        "used": stats(frame[frame["client_id"].isin(used_ids)]),
        "chunks": {
            cid: {str(k): int((part["client_id"].map(label_of) == k).sum()) for k in ids}
            for cid, part in chunks.groupby("chunk_id", sort=False)
        },
        "chunk_size": int(chunks.groupby("chunk_id").size().max()),
        "usage": {str(t): n for t, n in sorted(Counter(Counter(chunks["client_id"]).values()).items())},
    }

    # ---- evaluation tables
    eval_dir = ws.outputs / "evaluation" / args.benchmark_name
    def table(name):
        path = eval_dir / name
        return pd.read_csv(path) if path.is_file() and path.stat().st_size > 1 else pd.DataFrame()

    orr, alloc = table("or_rows.csv"), table("allocation_rows.csv")
    excluded = []  # (output, profile) pairs left out of the OR results (--exclude-or)
    for item in args.exclude_or:
        output, _, profile = item.partition(":")
        if output not in RATING_OUTPUTS or profile not in PROFILE_IDS:
            raise SystemExit(f"--exclude-or {item!r}: expected OUTPUT:PROFILE, e.g. distribution:balanced")
        excluded.append((output, profile))
    if not orr.empty:
        orr = orr[orr["chunk_id"].map(normalize_id).isin(chunk_set)]
        for output, profile in excluded:
            orr = orr[~((orr.output == output) & (orr.profile == profile))]
    if not alloc.empty:
        alloc = alloc[alloc["chunk_id"].map(normalize_id).isin(chunk_set)]
    if orr.empty:
        print(f"warning: no or_rows.csv in {eval_dir}; run dr.evaluate first", file=sys.stderr)
    n_expected = len(chunk_ids) * len(PROFILE_IDS)

    def kept_profiles(output):
        return [p for p in PROFILE_IDS if (output, p) not in excluded]

    def predicted(record, output):
        if output == "label":
            return int(record["value"])
        if output == "distribution":
            return argmax_class(record["probabilities"])
        value = float(record["value"])
        return min(ids, key=lambda k: (abs(scores[k] - value), k))

    def llm_score(record, output):
        """The LLM's rating on the class score scale, used by the ICC (never rounded to a class)."""
        if output == "label":
            return float(scores[int(record["value"])])
        if output == "distribution":
            p = {k: float(record["probabilities"][str(k)]) for k in ids}
            return sum(p[k] * scores[k] for k in ids) / sum(p.values())
        return float(record["value"])

    boot = Bootstrap(chunk_ids)

    def unit_means(part):
        if part.empty:
            return part
        return part.groupby(["chunk_id", "profile"], as_index=False)[
            [c for c in ("proxy_regret", "exact_assignment_pct", "n_distinct") if c in part]].mean()

    def or_stats(units):
        """Mean and 95% bootstrap interval over the successful (chunk, profile) scenarios."""
        out = {"n_units": len(units)}
        if units.empty:
            return out
        unit_chunks = [normalize_id(c) for c in units["chunk_id"]]
        for name, column in (("regret", "proxy_regret"), ("assign", "exact_assignment_pct")):
            out[f"{name}_mean"] = float(units[column].mean())
            out[f"{name}_ci"] = boot.mean(zip(unit_chunks, units[column]))
        if "n_distinct" in units:
            out["distinct_mean"] = float(units["n_distinct"].mean())
        return out

    def accuracy(pairs):
        if not pairs:
            return {"n_pairs": 0}
        acc, qwk, _ = agreement([a for a, _ in pairs], [b for _, b in pairs], ids)
        return {"n_pairs": len(pairs), "exact_pct": float(acc),
                "qwk": None if qwk is None or math.isnan(float(qwk)) else float(qwk),
                "mae": statistics.fmean(abs(a - b) for a, b in pairs)}

    def by_conf(items, groups):
        """Accuracy within each clinician-confidence level; items are (pair, confidence)."""
        return {c: {**accuracy([p for p, cc in items if cc == c]),
                    **agreement_stats({g: v for g, v in groups.items() if g[2] == c})}
                for c in conf_order}

    def agreement_stats(groups):
        """ICC and the intervals of ICC and QWK from the stored sums and confusion tables."""
        if not groups:
            return {}
        return boot.agreement([(chunk, six, table) for (chunk, _, _), (six, table) in groups.items()],
                              len(ids))

    def compact(groups):
        """[chunk, profile (-1: none), confidence, n, Sx, Sy, Sxx, Syy, Sxy, [table cell, count, ...]]
        with indices instead of names; x = clinician, y = LLM; table cell = 5 * LLM + clinician."""
        return [[boot.index[chunk], -1 if profile is None else PROFILE_IDS.index(profile),
                 conf_order.index(conf), int(six[0]), *(round(v, 6) for v in six[1:]),
                 [v for item in sorted(table.items()) for v in item]]
                for (chunk, profile, conf), (six, table) in groups.items()]

    def unit_rows(units, chunk_pairs=None, rung=None):
        """One row per (chunk, profile) instance: the values the box plots are drawn from."""
        rows = {}
        for r in units.itertuples(index=False):
            row = rows.setdefault((str(r.chunk_id), r.profile), {})
            row.update(regret=float(r.proxy_regret), assign=float(r.exact_assignment_pct))
            if hasattr(r, "n_distinct"):
                row["distinct"] = float(r.n_distinct)
        for chunk in chunk_ids if chunk_pairs is not None else []:
            for profile in PROFILE_IDS:
                found = chunk_pairs.get((None if rung <= 4 else profile, chunk))
                if found:
                    acc = accuracy(found)
                    rows.setdefault((chunk, profile), {}).update(
                        {k: acc.get(k) for k in ("exact_pct", "qwk", "mae")})
        return [{"chunk": c, "profile": pr, **v} for (c, pr), v in sorted(rows.items())]

    def profile_part(units, profile):
        return units[units.profile == profile] if not units.empty else units

    def alloc_stats(rows):
        parsed = rows[rows.parse_ok == True]
        feasible = parsed[parsed.feasible == True]
        return {"n_alloc": len(rows), "n_parsed": len(parsed), "n_feasible": len(feasible),
                **or_stats(feasible)}

    def constant_benchmark(class_id):
        """Every client rated with one class (dr.constant_benchmark), in the shape of a rating cell."""
        path = ws.outputs / "constant_benchmark" / f"class{class_id}.jsonl"
        rows = [{"chunk_id": normalize_id(r["chunk_id"]), **{k: r[k] for k in
                 ("profile", "proxy_regret", "exact_assignment_pct", "n_distinct")}}
                for r in JsonlStore(path).ok().values()]
        rows = [r for r in rows if r["chunk_id"] in chunk_set]
        if not rows:
            print(f"warning: no {path}; the deck has no equal-complexity benchmark "
                  "(run python -m dr.constant_benchmark)", file=sys.stderr)
            return None
        if len(rows) < n_expected:
            print(f"warning: equal-complexity benchmark has {len(rows)} of {n_expected} scenarios",
                  file=sys.stderr)
        units, groups, score = pd.DataFrame(rows), {}, float(scores[class_id])
        members = list(zip(chunks["chunk_id"], chunks["client_id"]))
        for chunk, client in members:
            if client not in label_of:
                continue
            six, counts = groups.setdefault((chunk, None, conf_of.get(client, "Missing")),
                                            ([0.0] * 6, Counter()))
            x = float(scores[label_of[client]])
            for i, v in enumerate((1, x, score, x * x, score * score, x * score)):
                six[i] += v
            counts[ids.index(class_id) * len(ids) + ids.index(label_of[client])] += 1
        # A constant rating carries no information about the clients: QWK and ICC are exactly 0.
        none = {"qwk": 0.0, "icc": 0.0, "qwk_ci": None, "icc_ci": None}
        items = [((class_id, label_of[c]), conf_of.get(c, "Missing")) for _, c in members if c in label_of]
        agree = {**accuracy([p for p, _ in items]), **none, "by_conf": {
            level: {**accuracy([p for p, c in items if c == level]), **none} for level in conf_order}}
        return {"model": "constant", "rung": 0, "output": "constant", "class": class_id, "score": score,
                **or_stats(units), **agree, "n_expected": n_expected, "units": unit_rows(units),
                "agg": compact(groups),
                "by_profile": {p: {**or_stats(profile_part(units, p)), **agree,
                                   "n_expected": len(chunk_ids)} for p in PROFILE_IDS}}

    benchmark_output = "score" if args.score_as_uniform_benchmark else None
    benchmark_values = Counter()
    cells = []
    for model in args.models:
        if model in args.placeholder_models:
            continue  # shown as "results pending" in the deck
        for rung in rungs:
            for output in RATING_OUTPUTS:
                pairs, chunk_pairs, conf_pairs, failed, total = {}, {}, {}, 0, 0
                groups = {}  # (chunk, profile, confidence) -> ([n, Sx, Sy, Sxx, Syy, Sxy], table)
                for profile in [None] if rung <= 4 else kept_profiles(output):
                    path = ws.rating(model, rung, output, profile)
                    if not path.is_file():
                        continue
                    for record in JsonlStore(path).records.values():
                        chunk = normalize_id(record.get("chunk_id", str(record["key"]).split("|")[0]))
                        if chunk not in chunk_set:
                            continue  # outside --chunk-ids
                        total += 1
                        if not record.get("parse_ok"):
                            failed += 1
                            continue
                        if output == benchmark_output:
                            benchmark_values[round(float(record["value"]), 4)] += 1
                        if record.get("client_id") in label_of:
                            pair = (predicted(record, output), label_of[record["client_id"]])
                            pairs.setdefault(profile, []).append(pair)
                            conf_pairs.setdefault(profile, []).append(
                                (pair, conf_of.get(record["client_id"], "Missing")))
                            chunk_pairs.setdefault((profile, chunk), []).append(pair)
                            x, y = float(scores[pair[1]]), llm_score(record, output)
                            six, counts = groups.setdefault(
                                (chunk, profile, conf_of.get(record["client_id"], "Missing")),
                                ([0.0] * 6, Counter()))
                            for i, v in enumerate((1, x, y, x * x, y * y, x * y)):
                                six[i] += v
                            counts[ids.index(pair[0]) * len(ids) + ids.index(pair[1])] += 1
                all_pairs = [x for v in pairs.values() for x in v]
                part = orr[(orr.model == model) & (orr.rung == rung) & (orr.output == output)] \
                    if not orr.empty else orr
                units = unit_means(part)
                cell = {"model": model, "rung": rung, "output": output,
                        "n_ratings": total, "n_failed": failed,
                        **accuracy(all_pairs), **agreement_stats(groups), **or_stats(units),
                        "agg": compact(groups),
                        "n_expected": len(chunk_ids) * len(kept_profiles(output)),
                        "units": unit_rows(units, chunk_pairs, rung),
                        "by_conf": by_conf([x for v in conf_pairs.values() for x in v], groups)}

                def profile_agreement(p):
                    part = {g: v for g, v in groups.items() if g[1] == p}
                    return {**accuracy(pairs.get(p, [])), **agreement_stats(part),
                            "by_conf": by_conf(conf_pairs.get(p, []), part)}

                # Levels 1-4: the ratings do not depend on the initial caseload.
                shared = profile_agreement(None) if rung <= 4 else None
                cell["by_profile"] = {
                    p: {**or_stats(profile_part(units, p)),
                        **(shared or profile_agreement(p)),
                        "n_expected": len(chunk_ids)}
                    for p in kept_profiles(output)}
                statuses = Counter()
                for chunk_id in chunk_ids:
                    for profile in kept_profiles(output):
                        path = ws.candidates(model, rung, output, profile, chunk_id)
                        statuses[json.loads(path.read_text(encoding="utf-8"))["status"]
                                 if path.is_file() else "missing"] += 1
                cell["statuses"] = dict(statuses)
                cells.append(cell)
        for rung in allocation_rungs:
            part = alloc[(alloc.model == model) & (alloc.rung == rung)] if not alloc.empty else alloc
            cell = {"model": model, "rung": rung, "output": "allocation", "n_expected": n_expected,
                    "n_alloc": len(part)}
            if not part.empty:
                cell.update(alloc_stats(part))
                feasible = part[(part.parse_ok == True) & (part.feasible == True)]
                cell["units"] = unit_rows(feasible)
                cell["by_profile"] = {p: {**alloc_stats(part[part.profile == p]),
                                          "n_expected": len(chunk_ids)} for p in PROFILE_IDS}
            cells.append(cell)

    failures = collect_failures(ws, args, chunk_set, chunk_ids, normalize_id, JsonlStore,
                                rungs, RATING_OUTPUTS, PROFILE_IDS, allocation_rungs)

    uniform = None
    if benchmark_output:
        part = orr[orr.output == benchmark_output] if not orr.empty else orr
        cells = [c for c in cells if c["output"] != benchmark_output]
        if part.empty:
            print("warning: no score OR rows; no uniform benchmark", file=sys.stderr)
        else:
            per = part.groupby(["model", "rung", "chunk_id", "profile"])["proxy_regret"].mean()
            spread = float(per.groupby(["chunk_id", "profile"]).agg(lambda v: v.max() - v.min()).max())
            units = unit_means(part)
            uniform = {**or_stats(units), "max_spread": spread, "units": unit_rows(units),
                       "rating_values": {str(k): n for k, n in benchmark_values.items()},
                       "by_profile": {p: or_stats(profile_part(units, p)) for p in PROFILE_IDS}}
            if len(benchmark_values) != 1 or spread > 1e-6:
                print(f"warning: score ratings are not all equal ({dict(benchmark_values.most_common(5))}; regret "
                      f"spread {spread:.3g}); the 'equal-complexity benchmark' is not valid",
                      file=sys.stderr)

    elif args.constant_class is not None:
        uniform = constant_benchmark(args.constant_class)

    optimum = {}
    if not orr.empty:
        bench = orr.drop_duplicates(["chunk_id", "profile"])
        optimum = {p: float(g["benchmark_optimum"].mean()) for p, g in bench.groupby("profile")}

    profiles_raw = read_yaml(CONFIG_DIR / study_config()["load_profiles"])["profiles"]
    opt = study_config()["optimization"]
    data = {
        "synthetic": False,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "benchmark": args.benchmark_name,
        "rungs": rungs,
        "bootstrap": {"draws": BOOT_DRAWS, "seed": BOOT_SEED, "chunks": chunk_ids},
        "sampling": meta.get("kind"),
        "models": [{"key": m, "name": MODEL_NAMES.get(m, (m, m))[0],
                    "short": MODEL_NAMES.get(m, (m, m))[1],
                    "hf_id": models_config()["models"][m]["hf_id"],
                    "placeholder": m in args.placeholder_models} for m in args.models],
        "pending_models": [MODEL_NAMES.get(m, (m, m))[0] for m in args.pending_models],
        "classes": [{"id": k, "score": scores[k], "definition": " ".join(classes["definitions"][k]),
                     "plan": classes["therapy_plans"][k]} for k in ids],
        "profiles": {p: profiles_raw[p]["clinicians"] for p in PROFILE_IDS},
        "optimization": {"n_seeds": opt["n_seeds"], "scenario_count": opt["scenario_count"],
                         "time_limit": opt["time_limit"],
                         "tolerance": opt["optimality_tolerance"]},
        "labels": labels,
        "benchmark_optimum": optimum,
        "uniform_benchmark": uniform,
        "excluded_or": [{"output": o, "profile": p} for o, p in excluded],
        "cells": cells,
        "failures": failures,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {args.out} ({len(cells)} cells, labels n={labels['all']['n']}, "
          f"used n={labels['used']['n']})")
    return 0


def reason_text(text, limit=90):
    """Error text as an aggregate category: numbers (counts, IDs, values) become '#'."""
    return re.sub(r"\d+(?:\.\d+)?", "#", " ".join(str(text).split()))[:limit] or "unknown"


def rating_reason(record):
    if record.get("skipped_reason"):
        return record["skipped_reason"].replace("_", " ")
    errors = record.get("errors") or []
    last = str(errors[-1]) if errors else ""
    if last.startswith("truncated"):
        return "truncated at token limit"
    if last.startswith("invalid JSON"):
        return "invalid JSON"
    return "failed schema check" if last else "unknown"


def collect_failures(ws, args, chunk_set, chunk_ids, normalize_id, JsonlStore,
                     rungs, outputs, profiles, allocation_rungs):
    """Per model: OR pool statuses, failed LLM ratings and LLM allocations, with reasons.

    Covers every rung x output x load profile in the selected chunks, including the pairs
    left out of the results with --exclude-or. Only counts and reason categories are kept.
    """
    result = {}
    for model in args.models:
        if model in args.placeholder_models:
            continue
        pools = {o: Counter() for o in outputs}
        solve_errors, blocked = Counter(), 0
        ratings = {o: {"n": 0, "failed": 0, "reasons": Counter()} for o in outputs}
        for rung in rungs:
            for output in outputs:
                for profile in profiles:
                    for chunk_id in chunk_ids:
                        path = ws.candidates(model, rung, output, profile, chunk_id)
                        if not path.is_file():
                            pools[output]["missing"] += 1
                            continue
                        pool = json.loads(path.read_text(encoding="utf-8"))
                        pools[output][pool.get("status", "unknown")] += 1
                        if pool.get("status") == "solve_failed":
                            solve_errors[reason_text(pool.get("error", ""))] += 1
                        elif pool.get("status") == "incomplete_ratings":
                            blocked += len(pool.get("problems", []))
                for profile in [None] if rung <= 4 else profiles:
                    path = ws.rating(model, rung, output, profile)
                    if not path.is_file():
                        continue
                    for record in JsonlStore(path).records.values():
                        chunk = normalize_id(record.get("chunk_id", str(record["key"]).split("|")[0]))
                        if chunk not in chunk_set:
                            continue
                        ratings[output]["n"] += 1
                        if not record.get("parse_ok"):
                            ratings[output]["failed"] += 1
                            ratings[output]["reasons"][rating_reason(record)] += 1
        alloc = {"n": 0, "expected": len(chunk_ids) * len(profiles) * len(allocation_rungs),
                 "reasons": Counter()}
        for rung in allocation_rungs:
            for profile in profiles:
                path = ws.allocation(model, rung, profile)
                store = JsonlStore(path) if path.is_file() else None
                for chunk_id in chunk_ids:
                    record = store.get(str(chunk_id)) if store else None
                    if record is None:
                        alloc["reasons"]["missing"] += 1
                        continue
                    alloc["n"] += 1
                    if not record.get("parse_ok"):
                        alloc["reasons"]["no valid output: " + rating_reason(record)] += 1
                    elif not record.get("feasible"):
                        kinds = sorted({str(v).split(":")[0].replace("_", " ")
                                        for v in record.get("violations", [])}) or ["infeasible"]
                        alloc["reasons"]["infeasible: " + ", ".join(kinds)] += 1
        result[model] = {
            "or": {o: dict(c) for o, c in pools.items()},
            "or_expected": len(rungs) * len(profiles) * len(chunk_ids),
            "solve_errors": dict(solve_errors.most_common(6)),
            "failed_ratings_in_blocked_pools": blocked,
            "ratings": {o: {**v, "reasons": dict(v["reasons"])} for o, v in ratings.items()},
            "alloc": {**alloc, "reasons": dict(alloc["reasons"])},
        }
    return result


# ----------------------------------------------------------------------------- render
def render(args):
    data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    if args.exclude_outputs:
        data["excluded_outputs"] = sorted(set(args.exclude_outputs))
        data["cells"] = [c for c in data["cells"] if c["output"] not in data["excluded_outputs"]]
    page = TEMPLATE.read_text(encoding="utf-8")
    if PLACEHOLDER not in page:
        raise SystemExit(f"{TEMPLATE} has no {PLACEHOLDER} placeholder")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = page.replace("/*__TIKZ_JS__*/", TEMPLATE.with_name("tikz.js").read_text(encoding="utf-8"))
    page = page.replace(PLACEHOLDER, payload)
    if args.inline_libs:
        for url, kind in LIBS.items():
            with urllib.request.urlopen(url, timeout=60) as response:
                body = response.read().decode("utf-8")
            if kind == "style":
                tag = f'<link rel="stylesheet" href="{url}">'
                page = page.replace(tag, f"<style>{body}</style>")
            else:
                tag = f'<script src="{url}"></script>'
                page = page.replace(tag, "<script>" + body.replace("</script", "<\\/script") + "</script>")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out}" + (" (synthetic preview data)" if data.get("synthetic") else ""))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect", help="aggregate results into deck_data.json (cluster)")
    c.add_argument("--labels-file", type=Path, required=True)
    c.add_argument("--sheet", default=None)
    c.add_argument("--id-column", default="Client AlayaCare Client ID")
    c.add_argument("--class-column", default=None)
    c.add_argument("--confidence-column", default=None)
    c.add_argument("--data-dir", type=Path, required=True, help="labelled chunks data dir")
    c.add_argument("--outputs-dir", type=Path, required=True)
    c.add_argument("--benchmark-name", default="clinician")
    c.add_argument("--models", nargs="+", required=True)
    c.add_argument("--placeholder-models", nargs="*", default=[],
                   help="models listed in --models whose results are not ready: shown as pending")
    c.add_argument("--pending-models", nargs="*", default=["medgemma-27b"],
                   help="models not in the deck yet (named in caveats and next steps)")
    c.add_argument("--score-as-uniform-benchmark", action="store_true",
                   help="score ratings are all identical (xgrammar range bug): drop the score "
                        "output and use its OR results as the equal-complexity benchmark")
    c.add_argument("--constant-class", type=int, default=3,
                   help="class of the equal-complexity benchmark (default 3, the middle class); "
                        "needs python -m dr.constant_benchmark --class K")
    c.add_argument("--chunk-ids", nargs="+", default=None,
                   help="use only these chunks (e.g. L1 L2 L3 L4 L5)")
    c.add_argument("--rungs", type=int, nargs="+", choices=range(1, 7), default=None,
                   help="information levels to include, e.g. 1 2 3 4 5 (default: all six)")
    c.add_argument("--exclude-or", nargs="*", default=[], metavar="OUTPUT:PROFILE",
                   help="leave these rating output x load profile results out, e.g. distribution:balanced")
    c.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("render", help="build the HTML deck from deck_data.json")
    r.add_argument("--data", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--exclude-outputs", nargs="*", default=[], choices=["label", "distribution", "score"],
                   help="leave these rating outputs out of every slide (e.g. score)")
    r.add_argument("--inline-libs", action="store_true", help="embed reveal.js and Plotly")
    args = p.parse_args(argv)
    return collect(args) if args.command == "collect" else render(args)


if __name__ == "__main__":
    sys.exit(main())

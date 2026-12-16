"""Prompt ablation at the patient level: label output (lambda_1), information levels pi_3 and pi_4.

Four clinician-labelled clients (one per class 1-4, highest clinician confidence available) are rated by each
model under five versions of the system prompt; every one of the 2^4 = 16 assignments of the four
clients to two clinicians is then evaluated under the clinicians' classes and under each version's
classes, for two initial states (unbalanced, highly unbalanced). No capacity limit applies.

    # 1. choose the clients (CPU; reads the labels and the ICF stores)
    python -m dr.ablation select --labels-file ~/valid_clients.xlsx --outputs-dir OUT \
        --models qwen35-4b qwen35-27b --out-dir ABL
    # 2. ratings (GPU; one process per model so the GPU is freed in between)
    python -m dr.ablation run --model qwen35-4b --models-dir MODELS --outputs-dir OUT --out-dir ABL
    # 3. decisions + deck (CPU, standard library only)
    python -m dr.ablation report --out-dir ABL

OUT is the main study's outputs directory (only its ICF profiles are read); everything written goes
to ABL. Ratings are resumable: a rerun skips the ones already parsed with the same prompt.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import sys
from pathlib import Path

from .common import REPO, JsonlStore, Workspace, classes_config, models_config

VERSIONS = [
    ("V0", "Current prompt", "Nothing removed."),
    ("V1", "No reasoning", "The answer is the class only: no reasoning and no fit_issue "
                           "(answer format, its instructions and the enforced JSON schema)."),
    ("V2", "No ICF reading guide", 'Removed: "You will receive ICF profiles of children. ..." '
                                   "(how to read statuses, severity and other professionals)."),
    ("V3", "No class-application rules", 'Removed: "HOW TO APPLY THE CLASSES" '
                                         "(counting areas of need, evidence rules, closest class)."),
    ("V4", "No role", 'Removed: "You are an experienced pediatric speech-language pathologist ..."'),
]
RUNGS = (3, 4)
STATES = ("unbalanced", "highly_unbalanced")
CLINICIANS = ("A", "C")  # the two ends of each load profile
DEFAULT_MODELS = ("qwen35-4b", "qwen35-27b")

ROLE_START = "You are an experienced pediatric speech-language pathologist"
GUIDE_START = "You will receive ICF profiles of children."
HOWTO_START = "HOW TO APPLY THE CLASSES"
ANSWER_START = "YOUR ANSWER"
FIT_BULLET = ('- If the child does not fit any class exactly, choose the closest class and name the '
              'criterion that does not fit in "fit_issue". Otherwise set "fit_issue" to null.')
FIT_BULLET_V1 = "- If the child does not fit any class exactly, choose the closest class."
ANSWER_V1 = ("YOUR ANSWER\nAssess only the target client named at the end of the message. "
             'Return one JSON object:\n{"class": <1, 2, 3, 4 or 5>}')


# ----------------------------------------------------------------------------- prompts
def _cut(text, start, end):
    """Remove the paragraph(s) from ``start`` up to (not including) ``end``; both must occur once."""
    i, j = text.find(start), text.find(end)
    if i < 0 or text.count(start) != 1 or j <= i or text.count(end) != 1:
        raise ValueError(f"prompt section {start[:30]!r} not found exactly once before {end[:30]!r}")
    return text[:i] + text[j:]


def version_system(system, version):
    """The rating system prompt (label output) with one part removed."""
    if not system.startswith(ROLE_START):
        raise ValueError("unexpected system prompt: it does not start with the role sentence")
    if version == "V0":
        return system
    if version == "V1":
        if system.count(FIT_BULLET) != 1:
            raise ValueError("fit_issue bullet not found exactly once")
        head = system[: system.index(ANSWER_START)]
        return head.replace(FIT_BULLET, FIT_BULLET_V1) + ANSWER_V1
    if version == "V2":
        return _cut(system, GUIDE_START, "COMPLEXITY CLASSES")
    if version == "V3":
        return _cut(system, HOWTO_START, ANSWER_START)
    if version == "V4":
        return _cut(system, ROLE_START, GUIDE_START)
    raise ValueError(f"unknown version {version!r}")


def version_schema(version):
    from .schemas import load

    if version != "V1":
        return load("label")
    return {"type": "object", "properties": {"class": {"type": "integer", "enum": list(classes_config()["ids"])}},
            "required": ["class"], "additionalProperties": False}


def version_messages(version, rung, target, cohort):
    from .prompts import rating_messages

    msgs = rating_messages(rung, "label", target, cohort)
    return [{"role": "system", "content": version_system(msgs[0]["content"], version)}, msgs[1]]


# ----------------------------------------------------------------------------- select
def _confidence(value):
    text = re.sub(r"\s*confidence\s*", " ", str(value), flags=re.IGNORECASE).strip()
    return text.title() if text else "Missing"


def select(args):
    import pandas as pd

    from patient_assignment.cohort import normalize_id

    from .context import icf_profiles
    from .labels import as_class, blank, find_column
    from .or_bridge import load_profiles

    ws = Workspace(None, args.outputs_dir)
    frame = pd.read_excel(args.labels_file, dtype=object)
    id_col = find_column(frame, args.id_column, r"client.*id", "id")
    class_col = find_column(frame, args.class_column, r"class", "class")
    conf_col = find_column(frame, args.confidence_column, r"confiden", "confidence")
    with_icf = None
    for model in args.models:
        ok = set(icf_profiles(ws, model))
        with_icf = ok if with_icf is None else with_icf & ok
    prefer = [c.title() for c in args.confidence]  # preference order, e.g. High then Mid then Low
    pools = {(k, c): set() for k in (1, 2, 3, 4) for c in prefer}
    for row in frame.to_dict("records"):
        if blank(row[id_col]) or blank(row[class_col]):
            continue
        cid, k, conf = normalize_id(row[id_col]), as_class(row[class_col]), _confidence(row[conf_col])
        if (k, conf) in pools and cid in with_icf:
            pools[(k, conf)].add(cid)
    for k in (1, 2, 3, 4):
        print(f"class {k} candidates: " + ", ".join(f"{c} {len(pools[(k, c)])}" for c in prefer))
    rng = random.Random(args.seed)
    clients = []
    for k in (1, 2, 3, 4):
        conf = next((c for c in prefer if pools[(k, c)]), None)
        if conf is None:
            raise SystemExit(f"no class-{k} client with confidence in {prefer} and an ICF profile from {args.models}")
        pool = sorted(pools[(k, conf)])
        clients.append({"client_id": rng.choice(pool), "class": k, "confidence": conf, "pool_size": len(pool)})
    rng.shuffle(clients)  # cohort order must not reveal the classes
    for i, c in enumerate(clients, start=1):
        c["alias"] = f"Patient {i}"
    profiles = load_profiles()
    states = {s: [{"id": c["id"], "initial_count": int(c["initial_count"]),
                   "initial_complexity": float(c["initial_complexity"])}
                  for c in profiles[s] if c["id"] in CLINICIANS] for s in STATES}
    for item in args.state or []:  # NAME=cA,cC overrides or adds a state
        name, _, values = item.partition("=")
        loads = [float(x) for x in values.split(",")]
        if not name or len(loads) != len(CLINICIANS):
            raise SystemExit(f"--state {item!r}: expected NAME=<c_A>,<c_C>, e.g. unbalanced=12,16")
        count = states[STATES[0]][0]["initial_count"]
        states[name] = [{"id": j, "initial_count": count, "initial_complexity": c} for j, c in zip(CLINICIANS, loads)]
    if args.only_states:
        states = {k: v for k, v in states.items() if k in args.only_states}
    cfg = classes_config()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = {"seed": args.seed, "confidence": prefer, "models": list(args.models),
            "rungs": list(RUNGS), "versions": [{"id": v, "name": n, "change": c} for v, n, c in VERSIONS],
            "clients": clients, "states": states,
            "scores": {str(k): float(cfg["scores"][k]) for k in cfg["ids"]}}
    (out / "spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    for c in clients:
        print(f"{c['alias']}: class {c['class']}, {c['confidence']} ({c['pool_size']} candidates) -> {c['client_id']}")
    for s, cl in states.items():
        print(s, [(c["id"], c["initial_complexity"]) for c in cl])
    print(f"wrote {out / 'spec.json'}")
    return 0


# ----------------------------------------------------------------------------- run
def _parser(schema):
    from .engine import ParseError
    from .schemas import validate

    def parse(obj):
        errors = validate(obj, schema)
        if errors:
            raise ParseError("; ".join(errors[:20]))
        return obj, [], {"value": int(obj["class"])}

    return parse


def build_requests(model, spec, cohort):
    from .engine import Request

    max_tokens = int(models_config()["max_new_tokens"]["rating"])
    requests = []
    for v, _, _ in VERSIONS:
        schema = version_schema(v)
        for rung in RUNGS:
            for cid, _ in cohort:
                requests.append(Request(
                    key=f"{v}|pi{rung}|{cid}", messages=version_messages(v, rung, cid, cohort), schema=schema,
                    max_tokens=max_tokens, parse=_parser(schema),
                    meta={"model": model, "step": "ablation", "version": v, "rung": rung, "client_id": cid}))
    return requests


def run(args):
    from .common import model_entry, model_revision
    from .context import icf_profiles
    from .engine import FakeEngine, make_engine, run_requests
    from .icf_profile import render_icf

    out = Path(args.out_dir)
    spec = json.loads((out / "spec.json").read_text(encoding="utf-8"))
    profiles = icf_profiles(Workspace(None, args.outputs_dir), args.model)
    missing = [c["client_id"] for c in spec["clients"] if c["client_id"] not in profiles]
    if missing:
        raise SystemExit(f"{args.model}: no ICF profile for {missing}")
    cohort = [(c["client_id"], render_icf(c["client_id"], *profiles[c["client_id"]])) for c in spec["clients"]]
    requests = build_requests(args.model, spec, cohort)
    prompt_dir = out / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    for v, _, _ in VERSIONS:  # the system prompt of each version, for the record
        system = next(r.messages[0]["content"] for r in requests if r.meta["version"] == v)
        (prompt_dir / f"{v}_system.txt").write_text(system + "\n", encoding="utf-8")
    if args.dry_run:
        engine, revision = FakeEngine(lambda msgs, schema, *_: json.dumps(
            {"class": 1 + len(msgs[1]["content"]) % 4} if "reasoning" not in schema["properties"] else
            {"reasoning": "dry run", "fit_issue": None, "class": 1 + len(msgs[0]["content"]) % 4})), "dry-run"
    else:
        entry = model_entry(args.model, args.models_dir)
        revision = model_revision(entry)
        engine = make_engine(entry, revision)
        (out / args.model).mkdir(parents=True, exist_ok=True)
        (out / args.model / "engine_info.json").write_text(json.dumps(engine.info(), indent=2, default=str), encoding="utf-8")
    store = JsonlStore(out / args.model / "results.jsonl")
    summary = run_requests(engine, requests, store, revision, batch_size=args.batch_size)
    # Own line (vLLM's progress bar leaves the cursor mid-line), so the log shows it.
    print("\n" + json.dumps({"step": "ablation", "model": args.model, **summary}), flush=True)
    if hasattr(engine, "close"):
        engine.close()
    return 0 if summary["failed"] == 0 else 1


# ----------------------------------------------------------------------------- report
def decisions(spec, classes_by_client):
    """For each initial state: every assignment's workload range F under these classes."""
    scores = {int(k): v for k, v in spec["scores"].items()}
    ids = [c["client_id"] for c in spec["clients"]]
    result = {}
    for state, clinicians in spec["states"].items():
        rows = []
        for combo in itertools.product([c["id"] for c in clinicians], repeat=len(ids)):
            load = {c["id"]: c["initial_complexity"] for c in clinicians}
            for cid, j in zip(ids, combo):
                load[j] += scores[classes_by_client[cid]]
            rows.append({"assignment": list(combo), "load": load, "F": max(load.values()) - min(load.values())})
        result[state] = rows
    return result


def report(args):
    out = Path(args.out_dir)
    spec = json.loads((out / "spec.json").read_text(encoding="utf-8"))
    ref = {c["client_id"]: c["class"] for c in spec["clients"]}
    ref_dec = decisions(spec, ref)
    eps = 1e-9
    label_sets, problems = [], []
    for model in spec["models"]:
        path = out / model / "results.jsonl"
        store = JsonlStore(path) if path.is_file() else None
        for v in spec["versions"]:
            for rung in spec["rungs"]:
                entry = {"model": model, "version": v["id"], "rung": rung, "pred": {}, "reasoning": {}, "fit_issue": {}}
                for c in spec["clients"]:
                    rec = store.get(f"{v['id']}|pi{rung}|{c['client_id']}") if store else None
                    if rec and rec.get("parse_ok"):
                        entry["pred"][c["client_id"]] = int(rec["value"])
                        entry["reasoning"][c["client_id"]] = rec["parsed"].get("reasoning")
                        entry["fit_issue"][c["client_id"]] = rec["parsed"].get("fit_issue")
                    else:
                        problems.append(f"{model} {v['id']} pi{rung} {c['alias']}: "
                                        + ("; ".join(rec.get("errors") or []) if rec else "not run"))
                entry["abs_error"] = (sum(abs(entry["pred"][c] - ref[c]) for c in ref)
                                      if len(entry["pred"]) == len(ref) else None)
                if entry["abs_error"] is not None:
                    entry["decisions"] = {}
                    pred_dec = decisions(spec, entry["pred"])
                    for state in spec["states"]:
                        f_ref = [r["F"] for r in ref_dec[state]]
                        f_star = min(f_ref)
                        f_pred = [r["F"] for r in pred_dec[state]]
                        best = min(f_pred)
                        chosen = [i for i, f in enumerate(f_pred) if f <= best + eps]
                        regrets = [f_ref[i] - f_star for i in chosen]
                        entry["decisions"][state] = {
                            "chosen": chosen, "F_pred": f_pred,
                            "regret_mean": sum(regrets) / len(regrets), "regret_min": min(regrets),
                            "regret_max": max(regrets),
                            "hits_reference_optimum": any(f_ref[i] <= f_star + eps for i in chosen)}
                label_sets.append(entry)
    data = {"spec": spec, "reference": {s: {"F": [r["F"] for r in rows], "assignments": [r["assignment"] for r in rows],
                                            "loads": [r["load"] for r in rows]}
                                        for s, rows in ref_dec.items()},
            "label_sets": label_sets, "problems": problems,
            "prompts": {v["id"]: (out / "prompts" / f"{v['id']}_system.txt").read_text(encoding="utf-8")
                        for v in spec["versions"] if (out / "prompts" / f"{v['id']}_system.txt").is_file()}}
    (out / "report.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    lines = ["model,version,rung,abs_error," + ",".join(f"{c['alias']} (class {c['class']})" for c in spec["clients"])
             + "," + ",".join(f"regret_{s}" for s in spec["states"])]
    for e in label_sets:
        lines.append(",".join([e["model"], e["version"], f"pi{e['rung']}", str(e["abs_error"])]
                              + [str(e["pred"].get(c["client_id"], "")) for c in spec["clients"]]
                              + [f"{e['decisions'][s]['regret_mean']:.3f}" if e.get("decisions") else "" for s in spec["states"]]))
    (out / "summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    template = (REPO / "presentations" / "ablation" / "template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    deck = Path(args.deck) if args.deck else out / "ablation_deck.html"
    deck.write_text(template.replace("/*__ABL_DATA__*/null", payload), encoding="utf-8")
    print(f"wrote {out / 'report.json'}, {out / 'summary.csv'} and {deck}")
    for p in problems:
        print("missing:", p, file=sys.stderr)
    return 0


# ----------------------------------------------------------------------------- cli
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select", help="choose the four clients and write spec.json")
    s.add_argument("--labels-file", required=True)
    s.add_argument("--id-column", default="Client AlayaCare Client ID")
    s.add_argument("--class-column", default="Class")
    s.add_argument("--confidence-column", default="Confidence")
    s.add_argument("--confidence", nargs="+", default=["High", "Mid", "Low"],
                   help="preference order; each class takes the first level that has a client")
    s.add_argument("--outputs-dir", required=True, help="main study outputs (ICF profiles)")
    s.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--state", action="append", metavar="NAME=cA,cC",
                   help="set a clinician state, e.g. highly_unbalanced=10,18 (repeatable)")
    s.add_argument("--only-states", nargs="+", default=None, help="keep only these states")
    s.add_argument("--out-dir", required=True)
    r = sub.add_parser("run", help="rate the four clients under every prompt version (GPU)")
    r.add_argument("--model", required=True)
    r.add_argument("--models-dir")
    r.add_argument("--outputs-dir", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--batch-size", type=int, default=64)
    r.add_argument("--dry-run", action="store_true", help="fake engine, for testing the plumbing")
    d = sub.add_parser("report", help="decisions under every class set, CSV and HTML deck")
    d.add_argument("--out-dir", required=True)
    d.add_argument("--deck", default=None)
    args = p.parse_args(argv)
    if args.command == "run" and not args.dry_run and not args.models_dir:
        p.error("run needs --models-dir (or --dry-run)")
    return {"select": select, "run": run, "report": report}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())

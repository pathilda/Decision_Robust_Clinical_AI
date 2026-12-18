"""Identical-prompt sharing, the resampled pool chunks (dr.pool) and dr.progress."""

import json

import pandas as pd
import pytest

from dr import icf, progress, rate
from dr.common import JsonlStore, Workspace
from dr.context import read_chunks
from dr.engine import FakeEngine, Request, run_requests
from dr.pool import draw_chunks
from dr.pool import main as pool_main
from dr.tests.test_pipeline import GOOD, responder
from dr.tests.test_pipeline import workspace  # noqa: F401  (fixture)


def _request(key, text):
    return Request(key=key, messages=[{"role": "system", "content": "s"},
                                      {"role": "user", "content": text}],
                   schema={}, max_tokens=100, parse=lambda o: (o, [], {"value": o["class"]}),
                   meta={"model": "m", "step": "rating", "chunk_id": key[0], "client_id": key[-1]})


def test_identical_prompts_generated_once_and_copied(tmp_path):
    store = JsonlStore(tmp_path / "r.jsonl")
    engine = FakeEngine(lambda *a: GOOD)
    reqs = [_request("A|x", "same"), _request("B|x", "same"), _request("A|y", "other")]
    summary = run_requests(engine, reqs, store, "rev", share_identical=True)
    assert sum(len(c) for c in engine.calls) == 2
    assert summary["ok"] == 3 and summary["shared"] == 1
    copy = store.get("B|x")
    assert copy["parse_ok"] and copy["shared_from"] == "A|x" and copy["chunk_id"] == "B"
    # Resume: a new chunk with an already answered prompt is copied without generating.
    engine2 = FakeEngine(lambda *a: GOOD)
    summary = run_requests(engine2, [*reqs, _request("C|x", "same")], JsonlStore(store.path), "rev",
                           share_identical=True)
    assert not engine2.calls and summary["reused"] == 3 and summary["shared"] == 1
    assert JsonlStore(store.path).get("C|x")["shared_from"] == "A|x"


def test_draw_chunks_resamples_without_repeats_inside_a_chunk():
    chunks = draw_chunks([f"c{i}" for i in range(30)], 50, 20, seed=1)
    assert len(chunks) == 50 and all(len(set(c)) == 20 for c in chunks)
    assert len({c for chunk in chunks for c in chunk}) == 30  # clients recur across chunks
    assert chunks == draw_chunks([f"c{i}" for i in reversed(range(30))], 50, 20, seed=1)
    with pytest.raises(ValueError):
        draw_chunks(["a", "b"], 1, 3, seed=1)


def test_pool_chunks_rating_and_progress(workspace, tmp_path, capsys):  # noqa: F811
    engine = FakeEngine(responder)
    ids = [f"{i:04d}" for i in range(30)]
    icf.run(workspace, "qwen35-4b", engine, "rev")
    icf.run(workspace, "qwen35-27b", engine, "rev", client_filter=ids[1:])  # 0000 has no profile
    labels = tmp_path / "labels.xlsx"
    pd.DataFrame({"Client AlayaCare Client ID": ids,
                  "Class": [1 + i % 5 if i != 29 else None for i in range(30)],  # 0029 unlabelled
                  "Confidence": ["High", "Mid", "Low"] * 10}).to_excel(labels, index=False)
    chunk_dir = tmp_path / "chunks"
    assert pool_main(["--labels-file", str(labels), "--outputs-dir", str(workspace.outputs),
                      "--data-dir", str(chunk_dir), "--models", "qwen35-4b", "qwen35-27b",
                      "--n-chunks", "12", "--chunk-size", "5", "--seed", "3"]) == 0
    pool = pd.read_csv(chunk_dir / "pool.csv", dtype={"client_id": str})
    assert len(pool) == 28 and not {"0000", "0029"} & set(pool["client_id"])
    ws = Workspace(chunk_dir, workspace.outputs)
    chunks = read_chunks(ws)
    assert list(chunks) == [f"R{j:03d}" for j in range(1, 13)]
    assert all(len(set(m)) == 5 for m in chunks.values())
    assert pool["times_drawn"].sum() == 60
    assert pd.read_csv(ws.excluded).empty
    meta = json.loads(ws.chunks_meta.read_text())
    assert meta["n_pool"] == 28 and meta["kind"] == "labelled_random_with_replacement"
    with pytest.raises(SystemExit):  # never overwrite chunks silently
        pool_main(["--labels-file", str(labels), "--outputs-dir", str(workspace.outputs),
                   "--data-dir", str(chunk_dir), "--models", "qwen35-4b"])

    unique = len({c for m in chunks.values() for c in m})
    before = sum(len(c) for c in engine.calls)
    rate.run(ws, "qwen35-4b", engine, "rev", [1], ["label"], [])
    assert sum(len(c) for c in engine.calls) - before == unique  # once per client at pi1
    assert len(JsonlStore(ws.rating("qwen35-4b", 1, "label")).ok()) == 60
    before = sum(len(c) for c in engine.calls)
    rate.run(ws, "qwen35-4b", engine, "rev", [4], ["label"], [])
    assert sum(len(c) for c in engine.calls) - before == 60  # cohort prompts differ per chunk

    capsys.readouterr()
    assert progress.main(["--data-dir", str(chunk_dir), "--outputs-dir", str(workspace.outputs),
                          "--icf-data-dir", str(workspace.data), "--models", "qwen35-4b",
                          "qwen35-27b", "--ops", "1:1", "4:label", "5:4", "--detail"]) == 0
    out = capsys.readouterr().out
    assert "30/30" in out and "29/30" in out
    line = next(x for x in out.splitlines() if x.startswith("pi1"))
    assert line.split()[-2:] == ["done", "-"]
    assert "qwen35-4b" in out and "pi4 l1: 60/60" in out

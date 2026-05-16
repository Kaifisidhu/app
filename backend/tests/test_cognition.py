"""AXON-COGNITION continual learning + P2 polish tests (iteration 5)."""
import os
import time
import pytest
import requests

BASE_URL = os.environ.get("REACT_APP_BACKEND_URL", "https://nexus-hpc.preview.emergentagent.com").rstrip("/")
API = f"{BASE_URL}/api"


@pytest.fixture(scope="module")
def s():
    return requests.Session()


def _layout(rows=8, cols=10, block=((2, 6), (3, 8))):
    L = [[0.0] * cols for _ in range(rows)]
    (r0, r1), (c0, c1) = block
    for r in range(r0, r1):
        for c in range(c0, c1):
            L[r][c] = 1.0
    return L


def _wait_complete(s, jid, timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        d = s.get(f"{API}/jobs/{jid}").json()
        if d.get("status") in ("COMPLETED", "FAILED"):
            return d
        time.sleep(1)
    return s.get(f"{API}/jobs/{jid}").json()


# --- Begin from a clean slate so warmstart counters/history are deterministic ---
@pytest.fixture(scope="module", autouse=True)
def _clean(s):
    s.delete(f"{API}/jobs")
    s.post(f"{API}/cognition/reset")
    yield
    s.delete(f"{API}/jobs")
    s.post(f"{API}/cognition/reset")


# ---------- /api/cognition/state structure ----------
def test_cognition_state_initial(s):
    r = s.get(f"{API}/cognition/state")
    assert r.status_code == 200, r.text
    d = r.json()
    for k in (
        "enabled",
        "n_params",
        "corpus_size",
        "trained_corpus_size",
        "last_trained_at",
        "train_history",
        "weights_present",
        "warmstart_samples",
    ):
        assert k in d, f"missing {k} in {d}"
    assert isinstance(d["enabled"], bool)
    # ~18817 params
    assert 18000 < d["n_params"] < 20000, f"n_params unexpected: {d['n_params']}"
    assert d["trained_corpus_size"] == 0
    assert d["last_trained_at"] is None
    assert d["train_history"] == []
    assert d["weights_present"] is False
    assert isinstance(d["warmstart_samples"], list)


# ---------- /api/system/info includes cognition block ----------
def test_system_info_cognition_block(s):
    r = s.get(f"{API}/system/info")
    assert r.status_code == 200
    d = r.json()
    assert "cognition" in d
    c = d["cognition"]
    for k in ("enabled", "trained", "corpus_size", "trained_corpus_size"):
        assert k in c, f"missing {k}"
    assert isinstance(c["enabled"], bool)
    assert isinstance(c["trained"], bool)
    assert isinstance(c["corpus_size"], int)
    assert isinstance(c["trained_corpus_size"], int)


# ---------- /api/cognition/retrain validation ----------
def test_cognition_retrain_too_few_corpus(s):
    # corpus is 0 after reset
    r = s.post(f"{API}/cognition/retrain")
    assert r.status_code == 400, r.text


# ---------- End-to-end warm-start flow ----------
@pytest.fixture(scope="module")
def cold_jobs(s):
    """Submit 3 small jobs to grow corpus and prepare for retrain."""
    jids = []
    layouts = [
        _layout(8, 10, ((2, 6), (3, 8))),
        _layout(8, 10, ((1, 5), (2, 7))),
        _layout(8, 10, ((3, 7), (4, 9))),
    ]
    for i, L in enumerate(layouts):
        r = s.post(f"{API}/jobs/submit",
                   json={"target_layout": L, "time_steps": 30, "name": f"TEST_cog_{i}"})
        assert r.status_code == 200, r.text
        jids.append(r.json()["job_id"])
    for jid in jids:
        d = _wait_complete(s, jid, timeout=120)
        assert d.get("status") == "COMPLETED", f"job {jid} status={d.get('status')}"
        # cold-start jobs must not be warm-started (no weights yet)
        assert d.get("warm_started") in (False, None)
    return jids, layouts


def test_cognition_retrain_queues_and_trains(s, cold_jobs):
    jids, _ = cold_jobs
    r = s.post(f"{API}/cognition/retrain")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["queued"] is True
    assert d["corpus_size"] >= 3

    # Poll state for up to 30s for training to complete
    deadline = time.time() + 30
    state = None
    while time.time() < deadline:
        state = s.get(f"{API}/cognition/state").json()
        if state.get("last_trained_at") and len(state.get("train_history", [])) >= 1:
            break
        time.sleep(1)
    assert state["last_trained_at"] is not None, f"never trained: {state}"
    assert len(state["train_history"]) >= 1
    assert state["trained_corpus_size"] >= 3
    assert state["weights_present"] is True
    # train_history entry shape (server uses 'corpus' key)
    h = state["train_history"][-1]
    for k in ("ts", "epochs", "first_loss", "final_loss"):
        assert k in h, f"history missing {k}: {h}"
    # reduction can be computed: ensure first_loss >= final_loss (training reduced loss)
    assert h["first_loss"] >= h["final_loss"]
    # corpus_size field is exposed either as 'corpus' or 'corpus_size'
    assert ("corpus" in h) or ("corpus_size" in h), f"history missing corpus key: {h}"


# ---------- Toggle warm-start ----------
def test_cognition_toggle_disable_enable(s):
    r = s.post(f"{API}/cognition/toggle", json={"enabled": False})
    assert r.status_code == 200
    assert r.json()["enabled"] is False
    state = s.get(f"{API}/cognition/state").json()
    assert state["enabled"] is False

    r2 = s.post(f"{API}/cognition/toggle", json={"enabled": True})
    assert r2.status_code == 200
    assert r2.json()["enabled"] is True
    state2 = s.get(f"{API}/cognition/state").json()
    assert state2["enabled"] is True


# ---------- Submit one more job after training -> warm_started=True ----------
def test_warm_started_after_training(s, cold_jobs):
    # Ensure enabled
    s.post(f"{API}/cognition/toggle", json={"enabled": True})
    L = _layout(8, 10, ((2, 6), (3, 8)))
    r = s.post(f"{API}/jobs/submit",
               json={"target_layout": L, "time_steps": 30, "name": "TEST_warm_after"})
    assert r.status_code == 200
    jid = r.json()["job_id"]
    d = _wait_complete(s, jid, timeout=120)
    assert d.get("status") == "COMPLETED"
    # Bookkeeping (warm_started/warmstart_quality) is written AFTER status=COMPLETED.
    # Poll briefly for the warm_started field to land.
    deadline = time.time() + 15
    while time.time() < deadline:
        d = s.get(f"{API}/jobs/{jid}").json()
        if d.get("warm_started") is not None:
            break
        time.sleep(0.5)
    assert d.get("warm_started") is True, f"expected warm_started=True, got {d.get('warm_started')}"
    q = d.get("warmstart_quality")
    assert q is not None, "warmstart_quality missing"
    assert isinstance(q, (int, float))
    assert 0.0 <= float(q) <= 1.0, f"warmstart_quality out of range: {q}"


# ---------- Reset wipes state ----------
def test_cognition_reset_wipes(s):
    r = s.post(f"{API}/cognition/reset")
    assert r.status_code == 200
    d = r.json()
    assert d["last_trained_at"] is None
    assert d["trained_corpus_size"] == 0
    assert d["train_history"] == []
    assert d["weights_present"] is False


# ---------- P2: Qdrant reindex returns batch_size ----------
def test_qdrant_reindex_batch_size_field(s):
    # Submit one job to ensure something to index
    L = _layout(6, 8, ((1, 5), (2, 6)))
    r = s.post(f"{API}/jobs/submit",
               json={"target_layout": L, "time_steps": 15, "name": "TEST_reindex"})
    assert r.status_code == 200
    jid = r.json()["job_id"]
    _wait_complete(s, jid, timeout=60)

    rr = s.post(f"{API}/qdrant/reindex")
    assert rr.status_code == 200, rr.text
    d = rr.json()
    assert "indexed" in d and "failed" in d and "batch_size" in d
    assert d["batch_size"] == 100
    assert isinstance(d["indexed"], int)
    assert isinstance(d["failed"], int)

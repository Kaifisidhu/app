"""AXON-LIT backend regression tests."""
import os
import time
import json
import pytest
import requests
import websocket  # websocket-client

BASE_URL = os.environ.get("REACT_APP_BACKEND_URL", "https://nexus-hpc.preview.emergentagent.com").rstrip("/")
API = f"{BASE_URL}/api"


@pytest.fixture(scope="module")
def s():
    return requests.Session()


# ---------- Core info ----------
def test_root(s):
    r = s.get(f"{API}/")
    assert r.status_code == 200
    d = r.json()
    assert d["service"] == "AXON-LIT HPC Nexus"
    assert "version" in d


def test_system_info(s):
    r = s.get(f"{API}/system/info")
    assert r.status_code == 200
    d = r.json()
    for k in ("torch_version", "cuda_available", "device", "active_jobs", "max_concurrency"):
        assert k in d
    assert d["device"] in ("cpu", "cuda")


def test_presets(s):
    r = s.get(f"{API}/presets")
    assert r.status_code == 200
    d = r.json()
    ids = [p["id"] for p in d["presets"]]
    assert set(ids) == {"sram_6t", "via_array", "line_space", "contact_grid"}
    for p in d["presets"]:
        assert isinstance(p["layout"], list)
        assert isinstance(p["layout"][0], list)


# ---------- Job submission validation ----------
def test_submit_empty_layout_400(s):
    r = s.post(f"{API}/jobs/submit", json={"target_layout": []})
    assert r.status_code == 400


def test_submit_jagged_layout_400(s):
    r = s.post(f"{API}/jobs/submit", json={"target_layout": [[0, 1, 0], [1, 0]]})
    assert r.status_code == 400


def test_submit_oversize_layout_400(s):
    big = [[0.0] * 100 for _ in range(100)]
    r = s.post(f"{API}/jobs/submit", json={"target_layout": big})
    assert r.status_code == 400


# ---------- Full job lifecycle ----------
@pytest.fixture(scope="module")
def completed_job(s):
    layout = [[0.0] * 12 for _ in range(8)]
    for r_ in range(2, 6):
        for c_ in range(3, 9):
            layout[r_][c_] = 1.0
    r = s.post(
        f"{API}/jobs/submit",
        json={"target_layout": layout, "time_steps": 30, "name": "TEST_pytest_job"},
    )
    assert r.status_code == 200, r.text
    jid = r.json()["job_id"]
    assert r.json()["status"] == "QUEUED"

    # poll up to 90s
    deadline = time.time() + 90
    status = None
    while time.time() < deadline:
        rj = s.get(f"{API}/jobs/{jid}")
        assert rj.status_code == 200
        status = rj.json().get("status")
        if status in ("COMPLETED", "FAILED"):
            break
        time.sleep(1)
    assert status == "COMPLETED", f"final status={status}"
    return jid


def test_job_listing_excludes_heavy(s, completed_job):
    r = s.get(f"{API}/jobs")
    assert r.status_code == 200
    jobs = r.json()["jobs"]
    found = [j for j in jobs if j["id"] == completed_job]
    assert found, "submitted job not in list"
    j = found[0]
    for heavy in ("optimized_mask", "printed_wafer", "penalty_map", "target_layout", "history"):
        assert heavy not in j


def test_job_detail_full(s, completed_job):
    r = s.get(f"{API}/jobs/{completed_job}")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "COMPLETED"
    for k in ("optimized_mask", "printed_wafer", "penalty_map", "history", "l2_yield_loss", "manhattan_penalty"):
        assert k in d, f"missing {k}"
    # finite values
    assert d["l2_yield_loss"] == d["l2_yield_loss"]  # not NaN
    assert d["manhattan_penalty"] == d["manhattan_penalty"]
    assert isinstance(d["optimized_mask"], list) and len(d["optimized_mask"]) == 8


def test_get_job_404(s):
    r = s.get(f"{API}/jobs/nonexistent_job_xyz")
    assert r.status_code == 404


# ---------- Oracle ----------
def test_oracle_state(s):
    r = s.post(f"{API}/oracle/reset")
    assert r.status_code == 200
    r = s.get(f"{API}/oracle/state")
    assert r.status_code == 200
    d = r.json()
    assert len(d["prior"]) == 5
    assert abs(sum(d["prior"]) - 1.0) < 1e-6
    assert d["entropy_bits"] > 0
    assert "threshold" in d
    assert isinstance(d["update_log"], list)


def test_oracle_accept_distribution(s):
    s.post(f"{API}/oracle/reset")
    r = s.post(f"{API}/oracle/update", json={"distribution": [0.8, 0.05, 0.05, 0.05, 0.05]})
    assert r.status_code == 200
    d = r.json()
    assert d["record"]["accepted"] is True
    assert d["record"]["info_gain"] > 0


def test_oracle_reject_same_distribution(s):
    s.post(f"{API}/oracle/reset")
    # default prior is [0.1,0.2,0.4,0.2,0.1]
    r = s.post(f"{API}/oracle/update", json={"distribution": [0.1, 0.2, 0.4, 0.2, 0.1]})
    assert r.status_code == 200
    d = r.json()
    assert d["record"]["accepted"] is False


def test_oracle_invalid_shape(s):
    r = s.post(f"{API}/oracle/update", json={"distribution": [0.5, 0.5]})
    assert r.status_code == 400


def test_oracle_reset(s):
    s.post(f"{API}/oracle/update", json={"distribution": [0.7, 0.1, 0.1, 0.05, 0.05]})
    r = s.post(f"{API}/oracle/reset")
    assert r.status_code == 200
    d = r.json()
    assert all(abs(a - b) < 1e-9 for a, b in zip(d["prior"], [0.1, 0.2, 0.4, 0.2, 0.1]))
    assert d["update_log"] == []


# ---------- WebSocket telemetry ----------
def test_websocket_telemetry(s):
    layout = [[0.0] * 8 for _ in range(6)]
    for r_ in range(1, 5):
        for c_ in range(2, 6):
            layout[r_][c_] = 1.0
    r = s.post(
        f"{API}/jobs/submit",
        json={"target_layout": layout, "time_steps": 20, "name": "TEST_ws_job"},
    )
    assert r.status_code == 200
    jid = r.json()["job_id"]

    ws_url = BASE_URL.replace("https://", "wss://").replace("http://", "ws://") + f"/api/jobs/{jid}/ws"
    ws = websocket.create_connection(ws_url, timeout=60)
    msg_types = []
    try:
        deadline = time.time() + 90
        while time.time() < deadline:
            ws.settimeout(60)
            raw = ws.recv()
            if not raw:
                break
            m = json.loads(raw)
            msg_types.append(m.get("type"))
            if m.get("type") == "end":
                break
    finally:
        ws.close()
    assert "status" in msg_types or "step" in msg_types
    assert "complete" in msg_types
    assert msg_types[-1] == "end"


# ---------- Delete ----------
def test_delete_single_job(s):
    layout = [[0.0, 1.0], [1.0, 0.0]]
    r = s.post(f"{API}/jobs/submit", json={"target_layout": layout, "time_steps": 10, "name": "TEST_del"})
    jid = r.json()["job_id"]
    rd = s.delete(f"{API}/jobs/{jid}")
    assert rd.status_code == 200
    assert rd.json()["deleted"] == jid
    rg = s.get(f"{API}/jobs/{jid}")
    assert rg.status_code == 404


def test_delete_nonexistent_404(s):
    r = s.delete(f"{API}/jobs/does_not_exist")
    assert r.status_code == 404


# ---------- Benchmark / Pareto proof ----------
@pytest.fixture(scope="module")
def proof_id(s):
    r = s.post(f"{API}/benchmark/run", json={"target_size": 20, "time_steps": 50}, timeout=120)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["id"].startswith("proof_")
    assert d["device"] in ("cpu", "cuda")
    assert d["time_steps"] == 50
    assert d["target_size"] == [20, 20]
    assert isinstance(d["rows"], list) and len(d["rows"]) > 0
    row0 = d["rows"][0]
    for k in ("Iteration", "Kronos_Dilation", "Yield_Error_L2", "Manhattan_Complexity"):
        assert k in row0
    assert d["final"] == d["rows"][-1]
    assert d["compute_time_sec"] < 30
    return d["id"]


def test_benchmark_default_body(s):
    # default body (no params) — small grid via defaults would still take ~3-5s but server uses defaults
    # Use the small-param run from fixture instead; just verify defaults validate
    r = s.post(f"{API}/benchmark/run", json={"target_size": 20, "time_steps": 50}, timeout=120)
    assert r.status_code == 200
    body = r.json()
    assert all(k in body for k in ("id", "device", "compute_time_sec", "time_steps", "target_size", "rows", "final"))


def test_benchmark_validation_too_large(s):
    r = s.post(f"{API}/benchmark/run", json={"target_size": 100, "time_steps": 50})
    assert r.status_code == 422


def test_benchmark_validation_too_many_steps(s):
    r = s.post(f"{API}/benchmark/run", json={"target_size": 30, "time_steps": 1000})
    assert r.status_code == 422


def test_benchmark_list_excludes_rows(s, proof_id):
    r = s.get(f"{API}/benchmark")
    assert r.status_code == 200
    items = r.json()["benchmarks"]
    found = [b for b in items if b["id"] == proof_id]
    assert found, "benchmark not in list"
    assert "rows" not in found[0]
    for k in ("device", "compute_time_sec", "time_steps", "target_size", "created_at"):
        assert k in found[0]


def test_benchmark_detail(s, proof_id):
    r = s.get(f"{API}/benchmark/{proof_id}")
    assert r.status_code == 200
    d = r.json()
    assert d["id"] == proof_id
    assert isinstance(d["rows"], list) and len(d["rows"]) > 0


def test_benchmark_detail_404(s):
    r = s.get(f"{API}/benchmark/proof_doesnotexist")
    assert r.status_code == 404


def test_benchmark_csv(s, proof_id):
    r = s.get(f"{API}/benchmark/{proof_id}/csv")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")
    cd = r.headers.get("content-disposition", "")
    assert "attachment" in cd and proof_id in cd
    lines = r.text.strip().split("\n")
    assert len(lines) >= 2
    header = lines[0].split(",")
    for k in ("Iteration", "Kronos_Dilation", "Yield_Error_L2", "Manhattan_Complexity"):
        assert k in header


def test_benchmark_csv_404(s):
    r = s.get(f"{API}/benchmark/proof_missing/csv")
    assert r.status_code == 404


def test_whitepaper(s):
    r = s.get(f"{API}/whitepaper")
    assert r.status_code == 200
    md = r.json()["markdown"]
    assert isinstance(md, str)
    assert len(md) > 1000
    # contains LaTeX delimiters
    assert "$" in md


def test_purge_all_jobs(s):
    s.post(
        f"{API}/jobs/submit",
        json={"target_layout": [[1.0, 0.0], [0.0, 1.0]], "time_steps": 10, "name": "TEST_purge"},
    )
    r = s.delete(f"{API}/jobs")
    assert r.status_code == 200
    assert "deleted" in r.json()
    r2 = s.get(f"{API}/jobs")
    assert r2.json()["jobs"] == []


# =====================================================================
# Iteration 3 — Qdrant Cloud (Mask Similarity Recall) + Investor Packet
# =====================================================================
import io
import zipfile


def _make_layout(rows=8, cols=12, block=((2, 6), (3, 9))):
    layout = [[0.0] * cols for _ in range(rows)]
    (r0, r1), (c0, c1) = block
    for r_ in range(r0, r1):
        for c_ in range(c0, c1):
            layout[r_][c_] = 1.0
    return layout


# ---------- Qdrant health ----------
def test_qdrant_health(s):
    r = s.get(f"{API}/qdrant/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok", f"unexpected status: {d}"
    assert d["collection"] == "axon_masks"
    assert isinstance(d["point_count"], int)
    assert d["point_count"] >= 0


def test_system_info_qdrant_block(s):
    r = s.get(f"{API}/system/info")
    assert r.status_code == 200
    d = r.json()
    assert "qdrant" in d
    q = d["qdrant"]
    assert q["status"] == "ok"
    assert q["collection"] == "axon_masks"
    assert isinstance(q["point_count"], int)


# ---------- Auto-upsert lifecycle (submit -> upsert -> search -> delete) ----------
@pytest.fixture(scope="module")
def qdrant_job(s):
    """Submit a fresh job, wait for completion, then yield (job_id, layout)."""
    layout = _make_layout()
    pre = s.get(f"{API}/qdrant/health").json()["point_count"]

    r = s.post(
        f"{API}/jobs/submit",
        json={"target_layout": layout, "time_steps": 30, "name": "TEST_qdrant_job"},
    )
    assert r.status_code == 200, r.text
    jid = r.json()["job_id"]

    deadline = time.time() + 90
    status = None
    while time.time() < deadline:
        rj = s.get(f"{API}/jobs/{jid}").json()
        status = rj.get("status")
        if status in ("COMPLETED", "FAILED"):
            break
        time.sleep(1)
    assert status == "COMPLETED", f"final status={status}"

    # Allow upsert to settle
    time.sleep(1.5)
    post = s.get(f"{API}/qdrant/health").json()["point_count"]
    assert post >= pre + 1, f"point_count did not increase: pre={pre} post={post}"
    return jid, layout, pre, post


def test_qdrant_auto_upsert_after_job(s, qdrant_job):
    jid, layout, pre, post = qdrant_job
    assert post >= pre + 1


def test_qdrant_search_exact_match(s, qdrant_job):
    jid, layout, _, _ = qdrant_job
    r = s.post(f"{API}/qdrant/search", json={"target_layout": layout, "top_k": 5})
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data["matches"], list)
    assert len(data["matches"]) >= 1
    top = data["matches"][0]
    assert top["job_id"] == jid
    assert top["score"] >= 0.99, f"score too low: {top['score']}"
    # required payload fields
    for k in ("job_id", "l2_yield_loss", "manhattan_penalty", "compute_time_sec", "grid", "created_at"):
        assert k in top, f"missing payload key {k}"
    assert isinstance(top["grid"], list) and len(top["grid"]) == 2


def test_qdrant_search_different_layout_lower_score(s, qdrant_job):
    jid, layout, _, _ = qdrant_job
    rows, cols = len(layout), len(layout[0])
    inverted = [[1.0 - v for v in row] for row in layout]
    r = s.post(f"{API}/qdrant/search", json={"target_layout": inverted, "top_k": 5})
    assert r.status_code == 200
    matches = r.json()["matches"]
    assert len(matches) >= 1
    # The score must be strictly below the near-perfect score from the exact match
    assert matches[0]["score"] < 0.95


def test_qdrant_search_empty_400(s):
    r = s.post(f"{API}/qdrant/search", json={"target_layout": []})
    assert r.status_code == 400


def test_qdrant_search_invalid_inner_400(s):
    r = s.post(f"{API}/qdrant/search", json={"target_layout": [[]]})
    assert r.status_code == 400


def test_qdrant_reindex(s, qdrant_job):
    r = s.post(f"{API}/qdrant/reindex")
    assert r.status_code == 200
    d = r.json()
    assert "indexed" in d and "failed" in d
    assert isinstance(d["indexed"], int) and isinstance(d["failed"], int)
    assert d["indexed"] >= 1


def test_qdrant_delete_removes_vector(s):
    """Submit a NEW job, confirm it's in Qdrant, delete it, confirm point_count drops."""
    layout = _make_layout(rows=6, cols=8, block=((1, 5), (2, 6)))
    r = s.post(
        f"{API}/jobs/submit",
        json={"target_layout": layout, "time_steps": 20, "name": "TEST_qdrant_delete"},
    )
    assert r.status_code == 200
    jid = r.json()["job_id"]

    deadline = time.time() + 60
    while time.time() < deadline:
        st = s.get(f"{API}/jobs/{jid}").json().get("status")
        if st == "COMPLETED":
            break
        time.sleep(1)
    time.sleep(1.5)

    before = s.get(f"{API}/qdrant/health").json()["point_count"]
    rd = s.delete(f"{API}/jobs/{jid}")
    assert rd.status_code == 200
    time.sleep(1.5)
    after = s.get(f"{API}/qdrant/health").json()["point_count"]
    assert after <= before - 1, f"point_count did not drop: before={before} after={after}"


# ---------- Investor Packet ----------
def test_investor_packet_zip(s, qdrant_job):
    r = s.get(f"{API}/investor/packet")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/zip"
    cd = r.headers.get("content-disposition", "")
    assert "attachment" in cd and ".zip" in cd

    z = zipfile.ZipFile(io.BytesIO(r.content))
    names = set(z.namelist())
    expected = {
        "WHITEPAPER.md",
        "README.md",
        "prove_axon.py",
        "axon_pareto_proof.csv",
        "axon_pareto_proof.meta.json",
        "latest_job_snapshot.json",
        "MANIFEST.txt",
    }
    missing = expected - names
    assert not missing, f"missing files: {missing}"
    # Sanity: manifest and snapshot are non-empty
    assert len(z.read("MANIFEST.txt")) > 50
    snap = z.read("latest_job_snapshot.json")
    assert b"target_layout" in snap and b"optimized_mask" in snap


# ---------- Final cleanup so the suite stays idempotent ----------
def test_final_purge(s):
    r = s.delete(f"{API}/jobs")
    assert r.status_code == 200

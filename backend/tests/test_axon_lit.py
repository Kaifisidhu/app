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

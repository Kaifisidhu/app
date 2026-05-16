import React from "react";

export default function JobTable({ jobs, selected, onSelect, onDelete }) {
  return (
    <div className="overflow-auto h-full">
      <table className="ax-table" data-testid="job-table">
        <thead>
          <tr>
            <th>JOB ID</th>
            <th>NAME</th>
            <th>STATUS</th>
            <th>GRID</th>
            <th>STEPS</th>
            <th>L2 LOSS</th>
            <th>MANHATTAN</th>
            <th>COMPUTE (s)</th>
            <th>CREATED</th>
            <th></th>
          </tr>
        </thead>
        <tbody>
          {jobs.length === 0 && (
            <tr>
              <td colSpan="10" style={{ textAlign: "center", padding: 24, color: "var(--ax-text-mute)" }}>
                No jobs in queue. Submit a target layout to begin.
              </td>
            </tr>
          )}
          {jobs.map((j) => (
            <tr
              key={j.id}
              className={selected === j.id ? "selected" : ""}
              onClick={() => onSelect(j.id)}
              style={{ cursor: "pointer" }}
              data-testid={`job-row-${j.id}`}
            >
              <td style={{ color: "var(--ax-cyan)" }}>{j.id.replace("job_axon_", "…")}</td>
              <td>{j.name || "—"}</td>
              <td>
                <span className={`ax-pill ${j.status?.toLowerCase()}`}>{j.status}</span>
              </td>
              <td>
                {j.params?.grid?.[0] || "—"}×{j.params?.grid?.[1] || "—"}
              </td>
              <td>{j.params?.time_steps ?? "—"}</td>
              <td>
                {j.l2_yield_loss !== undefined ? (
                  <span style={{ color: "var(--ax-amber)" }}>{j.l2_yield_loss.toFixed(5)}</span>
                ) : (
                  "—"
                )}
              </td>
              <td>
                {j.manhattan_penalty !== undefined
                  ? j.manhattan_penalty.toFixed(4)
                  : "—"}
              </td>
              <td>{j.compute_time_sec ?? "—"}</td>
              <td>{j.created_at ? new Date(j.created_at).toLocaleTimeString() : "—"}</td>
              <td>
                <button
                  className="ax-tool"
                  style={{ height: 22, padding: "0 8px" }}
                  onClick={(e) => {
                    e.stopPropagation();
                    onDelete(j.id);
                  }}
                  data-testid={`delete-job-${j.id}`}
                >
                  ✕
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

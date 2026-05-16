import React from "react";

export default function ParamsPanel({ params, setParams, disabled }) {
  const setKey = (k) => (e) => {
    const v = Number(e.target.value);
    setParams({ ...params, [k]: Number.isFinite(v) ? v : params[k] });
  };

  return (
    <div className="flex flex-col gap-3 p-3" data-testid="params-panel">
      <Section title="OPTICS / EUV">
        <Row>
          <Field label="Wavelength (nm)">
            <input
              className="ax-input mono"
              type="number"
              step="0.1"
              value={params.wavelength_nm}
              onChange={setKey("wavelength_nm")}
              disabled={disabled}
              data-testid="param-wavelength"
            />
          </Field>
          <Field label="Dose (mJ/cm²)">
            <input
              className="ax-input mono"
              type="number"
              step="0.5"
              value={params.dose_mj}
              onChange={setKey("dose_mj")}
              disabled={disabled}
              data-testid="param-dose"
            />
          </Field>
        </Row>
      </Section>

      <Section title="GRID GEOMETRY">
        <Row>
          <Field label="Rows (L)">
            <input
              className="ax-input mono"
              type="number"
              min="4"
              max="80"
              value={params.rows}
              onChange={setKey("rows")}
              disabled={disabled}
              data-testid="param-rows"
            />
          </Field>
          <Field label="Cols (W)">
            <input
              className="ax-input mono"
              type="number"
              min="4"
              max="80"
              value={params.cols}
              onChange={setKey("cols")}
              disabled={disabled}
              data-testid="param-cols"
            />
          </Field>
        </Row>
      </Section>

      <Section title="KRONOS NASH SCHEDULER">
        <Field label={`Time Steps (${params.time_steps})`}>
          <input
            className="ax-slider"
            type="range"
            min="20"
            max="400"
            step="10"
            value={params.time_steps}
            onChange={setKey("time_steps")}
            disabled={disabled}
            data-testid="param-time-steps"
          />
        </Field>
        <Row>
          <Field label="LR Yield (P1)">
            <input
              className="ax-input mono"
              type="number"
              step="0.005"
              value={params.lr_yield}
              onChange={setKey("lr_yield")}
              disabled={disabled}
              data-testid="param-lr-yield"
            />
          </Field>
          <Field label="LR Manhattan (P2)">
            <input
              className="ax-input mono"
              type="number"
              step="0.005"
              value={params.lr_manhattan}
              onChange={setKey("lr_manhattan")}
              disabled={disabled}
              data-testid="param-lr-manhattan"
            />
          </Field>
        </Row>
      </Section>
    </div>
  );
}

function Section({ title, children }) {
  return (
    <div className="ax-panel">
      <div className="ax-panel-head">
        <span>
          <span className="dot" />
          {title}
        </span>
      </div>
      <div className="p-3 flex flex-col gap-3">{children}</div>
    </div>
  );
}
function Row({ children }) {
  return <div className="grid grid-cols-2 gap-2">{children}</div>;
}
function Field({ label, children }) {
  return (
    <div className="ax-field">
      <label>{label}</label>
      {children}
    </div>
  );
}

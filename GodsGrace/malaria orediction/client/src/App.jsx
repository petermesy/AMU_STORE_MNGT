import "./modern.css";
import { useEffect, useMemo, useState } from "react";

const API_BASE = "/api";

async function fetchJSON(path, options) {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) throw new Error(`Request failed: ${res.status}`);
  const text = await res.text();
  return text ? JSON.parse(text) : null;
}

const Panel = ({ title, children }) => (
  <section className="panel">
    <header>
      <h2>{title}</h2>
    </header>
    <div className="panel-body">{children}</div>
  </section>
);

function useAsync(asyncFn, deps = []) {
  const [state, setState] = useState({ loading: true, error: null, data: null });
  useEffect(() => {
    let mounted = true;
    setState({ loading: true, error: null, data: null });
    asyncFn()
      .then((data) => mounted && setState({ loading: false, error: null, data }))
      .catch((error) => mounted && setState({ loading: false, error, data: null }));
    return () => {
      mounted = false;
    };
  }, deps);
  return state;
}

export default function App() {
  const [selectedModel, setSelectedModel] = useState("");
  const [selectedWoreda, setSelectedWoreda] = useState("");
  const [featureInputs, setFeatureInputs] = useState({});
  const [futureResult, setFutureResult] = useState(null);
  const [futureError, setFutureError] = useState(null);
  const [nWeeks, setNWeeks] = useState(4);
  const [multiResult, setMultiResult] = useState(null);
  const [multiError, setMultiError] = useState(null);

  const { data: models = [], loading: loadingModels } = useAsync(
    () => fetchJSON("/models")
  , []);

  useEffect(() => {
    if ((models || []).length && !(models || []).includes(selectedModel)) {
      setSelectedModel((models || [""])[0]);
    }
  }, [models, selectedModel]);

  const { data: woredas = [] } = useAsync(
    () => (selectedModel ? fetchJSON(`/models/${selectedModel}/woredas`) : Promise.resolve([]))
  , [selectedModel]);

  useEffect(() => {
    if ((woredas || []).length && !(woredas || []).includes(selectedWoreda)) {
      setSelectedWoreda((woredas || [""])[0]);
    }
  }, [woredas, selectedWoreda]);

  const { data: metricsData = [] } = useAsync(
    () => (selectedModel ? fetchJSON(`/models/${selectedModel}/metrics`) : Promise.resolve([]))
  , [selectedModel]);

  const currentMetrics = useMemo(() =>
    (metricsData || []).filter((row) => row.Woreda === selectedWoreda),
  [metricsData, selectedWoreda]);

  const { data: highAcc } = useAsync(
    () => (selectedModel ? fetchJSON(`/models/${selectedModel}/metrics/high-accuracy`) : Promise.resolve(null))
  , [selectedModel]);

  const { data: predictions = [] } = useAsync(
    () => (
      selectedModel && selectedWoreda
        ? fetchJSON(`/models/${selectedModel}/woredas/${encodeURIComponent(selectedWoreda)}/predictions`)
        : Promise.resolve([])
    )
  , [selectedModel, selectedWoreda]);

  const { data: diagnostics = [] } = useAsync(
    () => (selectedModel ? fetchJSON(`/models/${selectedModel}/diagnostics`) : Promise.resolve([]))
  , [selectedModel]);
  
    // Fetch prediction plots for selected model/woreda
    const { data: plotFiles = [] } = useAsync(
      () => (
        selectedModel && selectedWoreda
          ? fetchJSON(`/models/${selectedModel}/woredas/${encodeURIComponent(selectedWoreda)}/plots`)
          : Promise.resolve([])
      )
    , [selectedModel, selectedWoreda]);

  const { data: bestModelData } = useAsync(
    () => (selectedWoreda ? fetchJSON(`/best-model/${encodeURIComponent(selectedWoreda)}`) : Promise.resolve(null))
  , [selectedWoreda]);

  const { data: artifactBundle } = useAsync(
    () => (
      selectedModel && selectedWoreda
        ? fetchJSON(`/models/${selectedModel}/woredas/${encodeURIComponent(selectedWoreda)}/artifact`)
        : Promise.resolve(null)
    )
  , [selectedModel, selectedWoreda]);

  useEffect(() => {
    if (!artifactBundle?.features?.length) {
      setFeatureInputs({});
      return;
    }
    const defaults = {};
    artifactBundle.features.forEach((feature, idx) => {
      const fallback = artifactBundle.default_row?.[idx] ?? 0;
      defaults[feature] = Number(fallback);
    });
    setFeatureInputs(defaults);
  }, [artifactBundle]);

  async function handleFuturePredict(event) {
    event.preventDefault();
    if (!selectedModel || !selectedWoreda) return;
    try {
      setFutureError(null);
      setFutureResult(null);
      const payload = { ...featureInputs };
      const res = await fetchJSON(
        `/models/${selectedModel}/woredas/${encodeURIComponent(selectedWoreda)}/predict`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        }
      );
      setFutureResult(res?.prediction ?? null);
    } catch (err) {
      setFutureError(err.message);
    }
  }

  async function handleMultiPredict(event) {
    event.preventDefault();
    if (!selectedModel || !selectedWoreda) return;
    try {
      setMultiError(null);
      setMultiResult(null);
      const payload = { n_weeks: nWeeks };
      const res = await fetchJSON(
        `/models/${selectedModel}/woredas/${encodeURIComponent(selectedWoreda)}/predict/multi`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        }
      );
      console.log("Multi predict response:", res);
      setMultiResult(res?.predictions ?? null);
    } catch (err) {
      console.error("Multi predict error:", err);
      setMultiError(err.message);
    }
  }

  const metricsTable = currentMetrics.length ? (
    <table className="data-table">
      <thead>
        <tr>{Object.keys((currentMetrics[0] || {})).map((key) => <th key={key}>{key}</th>)}</tr>
      </thead>
      <tbody>
        {(currentMetrics || []).map((row, idx) => (
          <tr key={idx}>
            {Object.values(row).map((value, colIdx) => <td key={colIdx}>{value}</td>)}
          </tr>
        ))}
      </tbody>
    </table>
  ) : <p>No metrics for this selection.</p>;

  return (
    <div className="app-shell">
      <header className="topbar">
        <h1>Woreda Prediction Explorer</h1>
        <div className="selector-row">
          <label>
            Model
            <select value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)}>
              {(models || []).map((model) => <option key={model}>{model}</option>)}
            </select>
          </label>
          <label>
            Woreda
            <select value={selectedWoreda} onChange={(e) => setSelectedWoreda(e.target.value)}>
              {(woredas || []).map((woreda) => <option key={woreda}>{woreda}</option>)}
            </select>
          </label>
        </div>
      </header>

      {bestModelData && (
        <aside className="best-model-sidebar">
          <div className="best-model-card">
            <h3>🏆 Models performance for {selectedWoreda}</h3>
            {bestModelData.models && bestModelData.models.length ? (
              <table className="data-table small">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>R²</th>
                    <th>RMSE</th>
                    <th>MAE</th>
                  </tr>
                </thead>
                <tbody>
                  {bestModelData.models.map((m, idx) => {
                    const isBest = idx === 0;
                    return (
                      <tr key={m.Model} style={isBest ? { background: '#fff7c2' } : undefined}>
                        <td><strong>{m.Model}</strong></td>
                        <td>{m.R2 != null ? m.R2.toFixed(3) : '—'}</td>
                        <td>{m.RMSE != null ? m.RMSE.toFixed(3) : '—'}</td>
                        <td>{m.MAE != null ? m.MAE.toFixed(3) : '—'}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            ) : (
              <p>No model metrics available for this woreda.</p>
            )}
          </div>
        </aside>
      )}

      <main>
          <Panel title="Prediction Plots">
            {plotFiles && plotFiles.length ? (
              <div className="image-grid">
                {plotFiles.map((filename) => (
                  <img
                    key={filename}
                    src={`${API_BASE}/models/${selectedModel}/woredas/${encodeURIComponent(selectedWoreda)}/plots/${encodeURIComponent(filename)}`}
                    alt={filename}
                    loading="lazy"
                    style={{ maxWidth: "300px", margin: "8px" }}
                  />
                ))}
              </div>
            ) : (
              <p>No prediction plots for this woreda.</p>
            )}
          </Panel>
        <Panel title="Model Metrics">{metricsTable}</Panel>

        <Panel title="High Accuracy Woredas">
          {highAcc?.rows?.length ? (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Woreda</th>
                  <th>Accuracy</th>
                </tr>
              </thead>
              <tbody>
                {(highAcc.rows || []).map((row, idx) => (
                  <tr key={idx}>
                    <td>{row.Woreda}</td>
                    <td>{highAcc.is_fraction ? Number(row[highAcc.column]) * 100 : row[highAcc.column]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : <p>No woredas above threshold.</p>}
        </Panel>

        <Panel title="Global Diagnostics">
          {diagnostics && diagnostics.length ? (
            <div className="image-grid">
              {(diagnostics || []).map((url) => (
                <img key={url} src={url} alt="diagnostic" loading="lazy" />
              ))}
            </div>
          ) : (
            <p>No diagnostic charts.</p>
          )}
        </Panel>

        <Panel title="Prediction Samples">
          {predictions && predictions.length ? (
            <table className="data-table">
              <thead>
                <tr>{Object.keys((predictions[0] || {})).map((col) => <th key={col}>{col}</th>)}</tr>
              </thead>
              <tbody>
                {(predictions || []).map((row, idx) => (
                  <tr key={idx}>
                    {Object.values(row).map((value, colIdx) => <td key={colIdx}>{value}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          ) : <p>No prediction CSV for this woreda.</p>}
        </Panel>

        <Panel title="Future Week Prediction">
          {artifactBundle?.features?.length ? (
            <form onSubmit={handleFuturePredict} className="future-form">
              {(artifactBundle.features || []).map((feature) => (
                <label key={feature}>
                  {feature}
                  <input
                    type="number"
                    step="0.01"
                    value={featureInputs[feature] ?? ""}
                    onChange={(e) =>
                      setFeatureInputs((prev) => ({
                        ...prev,
                        [feature]: Number(e.target.value)
                      }))
                    }
                  />
                </label>
              ))}
              <button type="submit">Predict</button>
              {futureResult !== null && <p className="success">Projected cases: {futureResult.toFixed(2)}</p>}
              {futureError && <p className="error">{futureError}</p>}
            </form>
          ) : (
            <p>Artifacts missing for this woreda.</p>
          )}
        </Panel>

        <Panel title="Multi-Week Prediction">
          <form onSubmit={handleMultiPredict} className="future-form">
            <label>
              Number of weeks
              <input
                type="number"
                min="1"
                max="12"
                value={nWeeks}
                onChange={(e) => setNWeeks(Number(e.target.value))}
              />
            </label>
            <button type="submit">Predict Multi-Week</button>
            {multiResult && (
              <div>
                <h3>Predictions:</h3>
                <ul>
                  {multiResult.map((pred, idx) => (
                    <li key={idx}>Week {idx + 1}: {pred.toFixed(2)} cases</li>
                  ))}
                </ul>
              </div>
            )}
            {multiError && <p className="error">{multiError}</p>}
          </form>
        </Panel>
      </main>
    </div>
  );
}

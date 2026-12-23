import type { Prediction } from "./api";

export default function Result({ data }: { data: Prediction }) {
  const pct = Math.round(data.probability * 100);
  return (
    <section className={data.at_risk ? "risk" : "safe"}>
      <h2>{data.at_risk ? "Likely to leave" : "Likely to stay"}</h2>
      <p className="score">{pct}%</p>
      <div className="meter" role="img" aria-label={`Churn probability ${pct}%`}>
        <i style={{ width: `${pct}%` }} />
        <b style={{ left: `${data.threshold * 100}%` }} />
      </div>
      <p>The line marks the action threshold, {Math.round(data.threshold * 100)}%.</p>
      <h3>What raises the risk</h3>
      <ul>{data.reasons.map((r) => <li key={r}>{r}</li>)}</ul>
      <h3>Suggested action</h3>
      <p>{data.action}</p>
    </section>
  );
}

import { lazy, Suspense, useState, type FormEvent } from "react";
import { getPrediction, type Prediction } from "./api";
import { initial, label, options, update } from "./fields";

const Result = lazy(() => import("./Result"));

export default function App() {
  const [customer, setCustomer] = useState(initial);
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true); setError(""); setResult(null);
    try { setResult(await getPrediction(customer)); }
    catch (err) { setError((err as Error).message); }
    finally { setBusy(false); }
  }
  const set = (k: string, v: string | number) => { setCustomer((c) => update(c, k, v)); setResult(null); };

  return (
    <main>
      <header><h1>ChurnGuard</h1><p>See who is likely to leave, and why.</p></header>
      <form onSubmit={submit}>
        {["tenure", "MonthlyCharges", "TotalCharges"].map((k) => (
          <label key={k}>{k === "tenure" ? "Tenure (months)" : label(k)}
            <input type="number" min="0" max={k === "tenure" ? 100 : undefined} step={k === "tenure" ? 1 : 0.01}
              required value={customer[k]} onChange={(e) => set(k, e.target.value === "" ? "" : Number(e.target.value))} />
          </label>
        ))}
        <label>Senior citizen
          <select value={customer.SeniorCitizen} onChange={(e) => set("SeniorCitizen", Number(e.target.value))}>
            <option value={0}>No</option><option value={1}>Yes</option>
          </select>
        </label>
        {Object.entries(options).map(([k, values]) => (
          <label key={k}>{label(k)}
            <select value={customer[k]} onChange={(e) => set(k, e.target.value)}>
              {values.map((v) => <option key={v}>{v}</option>)}
            </select>
          </label>
        ))}
        <button disabled={busy}>{busy ? "Checking risk" : "Check churn risk"}</button>
      </form>
      <aside aria-live="polite">
        {error && <p role="alert">{error}</p>}
        {result ? <Suspense fallback={<p>Loading</p>}><Result data={result} /></Suspense>
          : !error && <p>Enter the customer’s details, then check the risk.</p>}
      </aside>
    </main>
  );
}

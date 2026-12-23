export type Customer = Record<string, string | number>;
export interface Prediction { probability: number; threshold: number; at_risk: boolean; reasons: string[]; action: string }

export async function getPrediction(c: Customer): Promise<Prediction> {
  const res = await fetch(`${import.meta.env.VITE_API_URL ?? "/api"}/predict`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(c),
  });
  if (!res.ok) throw new Error("Could not get a prediction. Check that the API is running and the model is trained.");
  return res.json();
}

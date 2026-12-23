import type { Customer } from "./api";
const yn = ["No", "Yes"];
const addon = ["No", "Yes", "No internet service"];
export const addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"];
export const options: Record<string, string[]> = {
  Contract: ["Month-to-month", "One year", "Two year"], InternetService: ["Fiber optic", "DSL", "No"],
  PaymentMethod: ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
  gender: ["Female", "Male"], Partner: yn, Dependents: yn, PhoneService: ["Yes", "No"],
  MultipleLines: ["No", "Yes", "No phone service"], PaperlessBilling: ["Yes", "No"],
  ...Object.fromEntries(addons.map((a) => [a, addon])),
};
export const initial: Customer = {
  tenure: 2, MonthlyCharges: 80, TotalCharges: 160, SeniorCitizen: 0,
  ...Object.fromEntries(Object.entries(options).map(([k, v]) => [k, v[0]])),
};
// Keep dependent services consistent with the parent service.
export function update(c: Customer, key: string, value: string | number): Customer {
  const next = { ...c, [key]: value };
  if (key === "InternetService") addons.forEach((a) => (next[a] = value === "No" ? "No internet service" : "No"));
  if (key === "PhoneService") next.MultipleLines = value === "No" ? "No phone service" : "No";
  return next;
}
export const label = (k: string) => {
  const s = k.replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase();
  return s[0].toUpperCase() + s.slice(1);
};

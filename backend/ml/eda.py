import pandas as pd
import plotly.express as px

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["churned"] = (df.Churn == "Yes").astype(int)
df["TotalCharges"] = pd.to_numeric(df.TotalCharges, errors="coerce")
print(f"Churn rate: {df.churned.mean():.1%}\n{df.groupby('Contract').churned.mean()}")
charts = {
    "contract": px.bar(df.groupby("Contract", as_index=False).churned.mean(), x="Contract", y="churned"),
    "tenure": px.histogram(df, x="tenure", color="Churn", barmode="overlay"),
    "charges": px.box(df, x="Churn", y="MonthlyCharges"),
    "correlation": px.imshow(df[["tenure", "MonthlyCharges", "TotalCharges", "churned"]].corr(), text_auto=".2f"),
}
for name, fig in charts.items():
    fig.write_html(f"reports/{name}.html")

import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import mannwhitneyu

df = pd.read_csv("reports/results/casia2_metrics.csv")

metrics = [
    "noise_result.noise_mean",
    "noise_result.noise_std",
    "noise_result.noise_energy",
    "ela_result.ela_mean",
    "ela_result.ela_std",
    "ela_result.ela_max",
    "ela_result.changed_pixels_percent",
    "frequency_result.high_frequency_ratio",
    "frequency_result.spectrum_mean",
    "frequency_result.spectrum_std"
]

df["value"] = pd.to_numeric(df["value"], errors="coerce")

df = df[
    (df["metric"].isin(metrics))
    & (df["label"].isin(["authentic", "manipulated"]))
]

results = []

for metric in metrics:

    subset = df[df["metric"] == metric]

    authentic = subset[
        subset["label"] == "authentic"
    ]["value"].dropna()

    manipulated = subset[
        subset["label"] == "manipulated"
    ]["value"].dropna()

    if len(authentic) < 2 or len(manipulated) < 2:
        continue

    # AUC : une valeur élevée indique une meilleure séparation
    y_true = (
        subset["label"] == "manipulated"
    ).astype(int)

    auc = roc_auc_score(subset["label"].map({
        "authentic": 0,
        "manipulated": 1
    }), subset["value"])

    # P-value du test de Mann-Whitney
    statistic, p_value = mannwhitneyu(
        authentic,
        manipulated,
        alternative="two-sided"
    )

    # Cohen's d
    pooled_std = (
        ((len(authentic) - 1) * authentic.var()
         + (len(manipulated) - 1) * manipulated.var())
        / (len(authentic) + len(manipulated) - 2)
    ) ** 0.5

    cohens_d = (
        (manipulated.mean() - authentic.mean()) / pooled_std
        if pooled_std > 0 else 0
    )

    # Orientation de l'AUC : on retient la meilleure direction
    auc = max(auc, 1 - auc)

    results.append({
        "metric": metric,
        "AUC": round(auc, 4),
        "p_value": round(p_value, 6),
        "Cohens_d": round(cohens_d, 4)
    })

result_df = pd.DataFrame(results)

print("\n========== EVALUATION DES CARACTERISTIQUES ==========\n")
print(result_df.to_string(index=False))

result_df.to_csv(
    "reports/results/casia2_feature_evaluation.csv",
    index=False
)

print("\nRésultats sauvegardés dans :")
print("reports/results/casia2_feature_evaluation.csv")

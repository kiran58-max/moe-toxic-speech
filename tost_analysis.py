"""
TOST equivalence analysis for the MoE toxic speech paper.
Reproduces the p-values in Section 5.2, Table 5 (sensitivity) and the
Nadeau-Bengio corrected values in Section 7 from the fold-level
scores in Tables 3 and 4. Needs numpy and scipy only.
"""
import numpy as np
from scipy import stats

# Tables 3 and 4: (standard DistilBERT, DistilBERT-MoE) per fold
ACC = {"Davidson": ([94.40, 92.20, 94.70, 95.30, 94.80], [95.20, 92.80, 94.40, 95.30, 93.90]),
       "HatEval":  ([75.10, 78.50, 75.60, 76.30, 76.30], [75.00, 78.70, 75.10, 76.50, 76.10])}
F1  = {"Davidson": ([89.85, 87.45, 90.22, 91.68, 89.35], [90.62, 87.84, 89.91, 91.15, 87.68]),
       "HatEval":  ([74.85, 76.82, 75.01, 76.15, 75.62], [72.91, 76.21, 73.05, 74.82, 73.41])}
K, N_TEST, N_TRAIN = 5, 1000, 4000

def tost(std, moe, margin, corrected=False):
    d = np.array(moe) - np.array(std)
    n = len(d); mean = d.mean(); var = d.var(ddof=1)
    se = np.sqrt(var * (1 / n + N_TEST / N_TRAIN)) if corrected else np.sqrt(var / n)
    t1, t2 = (mean + margin) / se, (mean - margin) / se
    p = max(stats.t.sf(t1, n - 1), stats.t.cdf(t2, n - 1))
    return mean, se, t1, t2, p

def min_margin(std, moe, corrected=False):
    for m in np.arange(0.01, 10.0, 0.01):
        if tost(std, moe, m, corrected)[4] < 0.05:
            return round(m, 2)

for name, table in (("Accuracy", ACC), ("Macro-F1", F1)):
    print(f"\n=== {name} ===")
    for ds, (s, m) in table.items():
        mean, se, t1, t2, p = tost(s, m, 1.0)
        pc = tost(s, m, 1.0, corrected=True)[4]
        print(f"{ds}: mean diff {mean:+.3f} pp, SE {se:.4f}, t1 {t1:.3f}, t2 {t2:.3f}, max p at 1pp {p:.4f}, "
              f"smallest margin {min_margin(s, m)} pp | corrected max p {pc:.4f}, smallest margin {min_margin(s, m, True)} pp")

print("\n=== Table 5: accuracy sensitivity (max p) ===")
for margin in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
    row = [f"{tost(*ACC[ds], margin)[4]:.4f}" for ds in ACC]
    print(f"margin {margin:>4}: Davidson {row[0]}  HatEval {row[1]}")

import pandas as pd
import numpy as np
from statsmodels.stats.contingency_tables import mcnemar
from itertools import combinations
from scipy.stats import chi2_contingency

df = pd.read_csv(r'C:\Users\fzkar\OneDrive\Desktop\Fawzia_Zehra-Work\WOAH\full_results_MERGED.csv')
clean = df[(df['error'] == False) & (df['dataset'] != 'HateXplain')].copy()
refusals = ["I'm sorry", "I cannot", "I can't assist", 
            "I'm unable", "I apologize"]
mask = clean['C2_translation'].str.contains('|'.join(refusals), 
                                             na=False)
print(f"Refusal rows excluded: {mask.sum()}")
clean = clean[~mask]

pivot_instability = clean.pivot_table(
    index=['dataset', 'text_original'],
    columns='model',
    values='instability'
).dropna()

pivot_missed = clean.pivot_table(
    index=['dataset', 'text_original'],
    columns='model',
    values='missed_in_urdu'
).dropna()

models = pivot_instability.columns.tolist()
correction_threshold = 0.05 / 10

def sig_stars(p, threshold):
    if p < threshold / 10:
        return "***"
    elif p < threshold / 5:
        return "**"
    elif p < threshold:
        return "*"
    else:
        return "n.s."

# ── TEST 1: McNemar on instability between models ─────────────────────────────
print("=" * 70)
print("TEST 1: Label instability between models (McNemar, Bonferroni-corrected)")
print(f"Threshold: p < {correction_threshold}")
print("=" * 70)
print(f"Instances: {len(pivot_instability)}\n")
print(f"{'Model A':<22} {'Model B':<22} {'stat':>8} {'p-value':>10} {'sig':>6}")
print("-" * 70)

for m1, m2 in combinations(models, 2):
    a = pivot_instability[m1].values.astype(int)
    b = pivot_instability[m2].values.astype(int)
    table = [
        [((a==0) & (b==0)).sum(), ((a==0) & (b==1)).sum()],
        [((a==1) & (b==0)).sum(), ((a==1) & (b==1)).sum()]
    ]
    result = mcnemar(table, exact=False, correction=True)
    print(f"{m1:<22} {m2:<22} {result.statistic:>8.2f} "
          f"{result.pvalue:>10.4f} {sig_stars(result.pvalue, correction_threshold):>6}")

# ── TEST 2: Chi-square on missed-in-Urdu between models ──────────────────────
print("\n")
print("=" * 70)
print("TEST 2: Missed-in-Urdu between models (chi-square, Bonferroni-corrected)")
print(f"Threshold: p < {correction_threshold}")
print("=" * 70)
print(f"Instances: {len(pivot_missed)}\n")
print(f"{'Model A':<22} {'Model B':<22} {'stat':>8} {'p-value':>10} {'sig':>6}")
print("-" * 70)

for m1, m2 in combinations(models, 2):
    a = pivot_missed[m1].values.astype(int)
    b = pivot_missed[m2].values.astype(int)
    n00 = ((a==0) & (b==0)).sum()
    n01 = ((a==0) & (b==1)).sum()
    n10 = ((a==1) & (b==0)).sum()
    n11 = ((a==1) & (b==1)).sum()
    table = [[n00, n01], [n10, n11]]
    stat, p, dof, expected = chi2_contingency(table, correction=True)
    print(f"{m1:<22} {m2:<22} {stat:>8.2f} "
          f"{p:>10.4f} {sig_stars(p, correction_threshold):>6}")

# ── TEST 3: Stuart-Maxwell on C1 vs C2 label shift ───────────────────────────
print("\n")
print("=" * 70)
print("TEST 3: C1 vs C2 label shift per model (Stuart-Maxwell)")
print("Tests whether marginal label distributions differ significantly")
print("between original Urdu (C1) and English translation (C2)")
print("=" * 70)

def stuart_maxwell(observed):
    """
    Stuart-Maxwell test for a square contingency table.
    observed: k x k numpy array where rows=C1 labels, cols=C2 labels.
    Returns chi-square statistic and p-value.
    """
    from scipy.stats import chi2
    k = observed.shape[0]
    n = observed.sum()
    # marginal differences
    row_margins = observed.sum(axis=1)
    col_margins = observed.sum(axis=0)
    d = row_margins - col_margins          # vector of marginal differences
    # variance-covariance matrix of d
    S = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            if i == j:
                S[i, j] = row_margins[i] + col_margins[i] - 2 * observed[i, i]
            else:
                S[i, j] = -(observed[i, j] + observed[j, i])
    # drop last row/col (redundant constraint)
    d_red = d[:-1]
    S_red = S[:-1, :-1]
    # test statistic
    try:
        S_inv = np.linalg.inv(S_red)
        stat = float(d_red @ S_inv @ d_red)
        df = k - 1
        p = 1 - chi2.cdf(stat, df)
        return stat, p, df
    except np.linalg.LinAlgError:
        return np.nan, np.nan, k - 1

label_map = {'Hate': 0, 'Offensive': 1, 'Normal': 2}

print(f"\n{'Model':<22} {'chi2':>8} {'df':>4} {'p-value':>10} {'sig':>6}")
print("-" * 55)

for model in models:
    mdf = clean[clean['model'] == model].copy()
    # map labels to integers — adjust column names if needed
    c1 = mdf['C1_label'].str.strip().str.capitalize().map(label_map)
    c2 = mdf['C2_label'].str.strip().str.capitalize().map(label_map)
    valid = mdf[c1.notna() & c2.notna()]
    c1v = c1[c1.notna() & c2.notna()].astype(int)
    c2v = c2[c1.notna() & c2.notna()].astype(int)
    # build 3x3 contingency table
    table = np.zeros((3, 3), dtype=int)
    for i, j in zip(c1v, c2v):
        table[i, j] += 1
    stat, p, df = stuart_maxwell(table)
    sig = sig_stars(p, 0.05) if not np.isnan(p) else "err"
    print(f"{model:<22} {stat:>8.2f} {df:>4} {p:>10.4f} {sig:>6}")
    print(f"  3x3 table (rows=C1, cols=C2, order: Hate/Offensive/Normal):")
    print(f"  {table}")

print("\nDone.")
print("Stars: *** p<0.0005  ** p<0.001  * p<0.005  n.s. not significant")
print("(Tests 1 and 2 Bonferroni-corrected; Test 3 uses alpha=0.05 per model)")
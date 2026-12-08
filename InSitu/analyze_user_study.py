"""
analyze_user_study.py — statistics for study/responses.csv

Per condition: mean, SD, 95% bootstrap CI (over participants). Omnibus Friedman
test across conditions (participant-level means), then pairwise Wilcoxon
signed-rank tests with Holm correction. Reports n; warns if n < 15.
    python analyze_user_study.py --csv study/responses.csv
"""
import argparse, itertools, json
import numpy as np, pandas as pd
from scipy import stats


def holm(p):
    order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * p[idx]); adj[idx] = min(1, run)
    return adj


def main(a):
    df = pd.read_csv(a.csv); n = df.participant.nunique()
    out = {"n_participants": int(n), "n_ratings": len(df)}
    md = [f"# User study (n = {n} participants, {len(df)} ratings)\n"]
    if n < 15:
        md.append(f"> WARNING: only {n} participants — treat as pilot data.\n")
    rng = np.random.default_rng(0)
    for metric in ("like", "harmony"):
        pm = df.groupby(["participant", "condition"])[metric].mean().unstack().dropna()
        md += [f"## {metric}", "| Condition | Mean | SD | 95% CI |", "|---|---|---|---|"]
        for c in pm:
            v = pm[c].values
            bs = [rng.choice(v, len(v)).mean() for _ in range(5000)]
            md.append(f"| {c} | {v.mean():.2f} | {v.std(ddof=1):.2f} | [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}] |")
            out[f"{metric}|{c}"] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)))
        if pm.shape[1] >= 3 and len(pm) >= 3:
            chi, p = stats.friedmanchisquare(*[pm[c] for c in pm]); md.append(f"\nFriedman: chi2={chi:.2f}, p={p:.4f}")
        pairs = list(itertools.combinations(pm.columns, 2)); ps = []
        for x, y in pairs:
            try:
                ps.append(stats.wilcoxon(pm[x], pm[y]).pvalue)
            except ValueError:
                ps.append(1.0)
        if pairs:
            md += ["", "| Pair | Wilcoxon p | Holm-adjusted p |", "|---|---|---|"]
            md += [f"| {x} vs {y} | {p:.4f} | {q:.4f} |" for (x, y), p, q in zip(pairs, ps, holm(np.array(ps)))]
        md.append("")
    open(a.csv.replace(".csv", "_analysis.md"), "w").write("\n".join(md))
    json.dump(out, open(a.csv.replace(".csv", "_analysis.json"), "w"), indent=2)
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", default="study/responses.csv"); main(ap.parse_args())

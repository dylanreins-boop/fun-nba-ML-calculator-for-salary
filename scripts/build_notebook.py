"""Assemble the GitHub-facing notebook from markdown/code cell sources."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# NBA Contract Value Model — 2025-26

Predicting what NBA players *should* earn from their on-court stats, then comparing
against their actual salaries.

**Two approaches in this notebook:**
1. **Random forest regression** — trained on ~70 features (box score, advanced, tracking,
   hustle) to predict salary, with surplus value = predicted − actual.
2. **Comparables (KNN) tool** — enter any stat line, find the 8 most similar real players,
   and estimate salary from what they earn.

**Data sources**
- [stats.nba.com](https://www.nba.com/stats) via the [`nba_api`](https://github.com/swar/nba_api) package — per-game, advanced, tracking, and hustle stats
- [basketball-reference.com](https://www.basketball-reference.com/contracts/players.html) — 2025-26 salaries plus PER / WS / BPM / VORP

> The full scraping pipeline lives in `scripts/01`–`04` of this repo. This notebook
> loads the processed dataset (`data/comp_data.csv` and `data/processed/model_ready.csv`)
> so it runs in seconds without hitting external sites.
""")

code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA = Path("..") / "data"
pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
""")

md("""
## 1. Load the dataset

395 players from the 2025-26 season, filtered to at least 15 games and 10 minutes per game
so small samples don't add noise.
""")

code("""
df = pd.read_csv(DATA / "processed" / "model_ready.csv")
print(f"{df.shape[0]} players, {df.shape[1]} columns")
df[["PLAYER_NAME", "TEAM_ABBREVIATION", "AGE", "PTS", "REB", "AST",
    "bref_PER", "bref_VORP", "Sal2526"]].head(10)
""")

md("""
## 2. Explore: what does the salary distribution look like?

NBA salaries are heavily right-skewed — a long tail of supermax deals above a large
mass of minimum and mid-level contracts. That's why the model predicts **log(salary)**.
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df["Sal2526"] / 1e6, bins=40, color="#c98a3e", edgecolor="white")
axes[0].set_xlabel("2025-26 salary ($M)")
axes[0].set_ylabel("Players")
axes[0].set_title("Raw salaries: heavily skewed")

axes[1].hist(np.log(df["Sal2526"]), bins=40, color="#3f8f5f", edgecolor="white")
axes[1].set_xlabel("log(salary)")
axes[1].set_title("Log salaries: closer to normal")
plt.tight_layout()
plt.show()
""")

md("""
## 3. Train the salary model

Compare a linear baseline (Ridge) against two tree ensembles with 5-fold cross-validation,
predicting log-salary from every numeric feature.
""")

code("""
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ID_COLS = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "Tm", "bref_Pos"]
TARGET_COLS = ["Sal2526", "Guaranteed"]
feature_cols = [c for c in df.columns if c not in ID_COLS + TARGET_COLS]

X = df[feature_cols]
y_log = np.log(df["Sal2526"])

models = {
    "ridge": Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=5.0))]),
    "random_forest": RandomForestRegressor(
        n_estimators=400, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1),
    "gradient_boosting": GradientBoostingRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42),
}

cv = KFold(n_splits=5, shuffle=True, random_state=42)
for name, model in models.items():
    scores = cross_val_score(model, X, y_log, cv=cv, scoring="r2")
    print(f"{name:>18}: R^2 = {scores.mean():.3f} (+/- {scores.std():.3f})")
""")

md("""
The random forest wins. Stats explain roughly **60% of salary variance** — the rest is
contract history, market size, injuries, and negotiating leverage that box scores can't see.

## 4. Surplus value: who outplays their contract?

Key detail: we use **out-of-fold predictions** (`cross_val_predict`), so each player's
"expected salary" comes from a model that never saw them during training. Ranking on
train-set predictions would leak each player's own salary into their valuation.
""")

code("""
rf = RandomForestRegressor(
    n_estimators=400, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1)

oof_log = cross_val_predict(rf, X, y_log, cv=cv)
df["predicted_salary"] = np.exp(oof_log)
df["surplus_value"] = df["predicted_salary"] - df["Sal2526"]

cols = ["PLAYER_NAME", "TEAM_ABBREVIATION", "Sal2526", "predicted_salary", "surplus_value"]
print("=== Most UNDERPAID (model thinks they earn less than they produce) ===")
display(df.nlargest(10, "surplus_value")[cols].reset_index(drop=True))

print("=== Most OVERPAID (salary far above stat-based estimate) ===")
display(df.nsmallest(10, "surplus_value")[cols].reset_index(drop=True))
""")

md("""
**Reading these tables honestly:**
- Rookie-scale bargains (Austin Reaves-tier) *should* look underpaid — that's the CBA's
  rookie wage scale, not a market failure.
- Stars coming off injuries look "overpaid" because the model only sees this season's
  reduced counting stats, not who they are healthy.

## 5. What drives predicted salary?
""")

code("""
rf.fit(X, y_log)
importances = pd.Series(rf.feature_importances_, index=feature_cols).nlargest(12)

fig, ax = plt.subplots(figsize=(8, 5))
importances[::-1].plot.barh(ax=ax, color="#c98a3e")
ax.set_title("Random forest feature importance (top 12)")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.show()
""")

md("""
Experience and shot volume dominate — the model mostly learned
*"veteran high-usage scorers get paid."*

## 6. Comparables tool: estimate salary from any stat line

Instead of a black-box prediction, find the 8 most statistically similar real players
and average their salaries (weighted by similarity). Each stat is **z-scored** first so
"2 extra assists" and "2 extra points" count relative to how much each varies league-wide.

This is the same logic behind the Streamlit app in this repo (`streamlit_app.py`).
""")

code("""
comp_df = pd.read_csv(DATA / "comp_data.csv")
FEATURES = ["pts", "reb", "ast", "tov", "fg_pct", "fg3_pct", "per", "vorp"]

def find_comps(stat_line, n_comps=8):
    means, stds = comp_df[FEATURES].mean(), comp_df[FEATURES].std()
    X = (comp_df[FEATURES] - means) / stds
    q = (pd.Series(stat_line, index=FEATURES) - means) / stds

    dist = np.sqrt(((X - q) ** 2).sum(axis=1))
    comps = comp_df.assign(distance=dist).nsmallest(n_comps, "distance")

    weights = 1.0 / (comps["distance"] + 0.1)
    estimate = np.average(comps["salary"], weights=weights)
    return comps, estimate

# Example: a 24.5 pts / 6.1 reb / 5.8 ast star season
star_line = [24.5, 6.1, 5.8, 2.9, 0.48, 0.37, 21.5, 3.2]
comps, estimate = find_comps(star_line)

print(f"Estimated salary: ${estimate:,.0f}")
print(f"Comp range: ${comps['salary'].min():,.0f} - ${comps['salary'].max():,.0f}")
comps[["player", "team", "pos", "pts", "reb", "ast", "per", "vorp", "salary"]].reset_index(drop=True)
""")

code("""
# Try your own stat line here:
#             PTS   REB  AST  TOV  FG%    3P%    PER   VORP
my_line = [   12.0, 4.0, 2.5, 1.2, 0.46,  0.37,  14.0, 0.8 ]

comps, estimate = find_comps(my_line)
print(f"Estimated salary: ${estimate:,.0f}")
comps[["player", "team", "pos", "pts", "reb", "ast", "per", "vorp", "salary"]].reset_index(drop=True)
""")

md("""
## Limitations

- **One season of data.** The model values this season's production at this season's
  prices; it can't distinguish a career year from a career norm.
- **Contract mechanics are invisible.** Rookie scale, max/supermax rules, and Bird rights
  constrain salaries independent of performance.
- **No injuries, no intangibles.** Availability, leadership, and market draw all pay,
  but none of them show up in tracking data.

*Data collected July 2026 · 395 players · scraping pipeline in `scripts/`*
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}

out = "C:/Users/dytho/Desktop/PYTHON/nba_contract_model/notebooks/nba_contract_model.ipynb"
import os
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Wrote {out} with {len(cells)} cells")

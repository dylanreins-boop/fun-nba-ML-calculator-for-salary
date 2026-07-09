"""Player-comparables salary estimator.

Enter a stat line (PTS, REB, AST, TOV, FG%, 3P%, PER, VORP) and get the
most statistically similar players from the 2025-26 dataset plus a salary
estimate weighted by similarity.

Usage:
    python 06_player_comp_tool.py                     # interactive prompts
    python 06_player_comp_tool.py 24.5 6.1 5.8 2.9 0.48 0.37 21.5 3.2
"""
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROCESSED = "C:/Users/dytho/Desktop/PYTHON/nba_contract_model/data/processed"

COMP_FEATURES = {
    "PTS": "Points per game",
    "REB": "Rebounds per game",
    "AST": "Assists per game",
    "TOV": "Turnovers per game",
    "FG_PCT": "Field goal % (e.g. 0.48)",
    "FG3_PCT": "Three point % (e.g. 0.37)",
    "bref_PER": "PER (league avg ~15)",
    "bref_VORP": "VORP / value over replacement",
}
N_COMPS = 8


def load_data():
    df = pd.read_csv(f"{PROCESSED}/model_ready.csv")
    cols = list(COMP_FEATURES.keys())
    df = df.dropna(subset=cols + ["Sal2526"]).reset_index(drop=True)
    return df, cols


def get_inputs():
    if len(sys.argv) == 9:
        return [float(v) for v in sys.argv[1:]]
    print("Enter the player's averages:")
    values = []
    for key, label in COMP_FEATURES.items():
        while True:
            try:
                values.append(float(input(f"  {label}: ")))
                break
            except ValueError:
                print("    Please enter a number.")
    return values


def find_comps(df, cols, stat_line):
    scaler = StandardScaler()
    X = scaler.fit_transform(df[cols])
    q = scaler.transform(pd.DataFrame([stat_line], columns=cols))[0]

    dist = np.sqrt(((X - q) ** 2).sum(axis=1))
    order = np.argsort(dist)[:N_COMPS]
    comps = df.iloc[order].copy()
    comps["distance"] = dist[order]

    # similarity-weighted salary estimate: closer comps count more
    weights = 1.0 / (comps["distance"] + 0.1)
    estimate = float(np.average(comps["Sal2526"], weights=weights))
    return comps, estimate


def main():
    df, cols = load_data()
    stat_line = get_inputs()
    comps, estimate = find_comps(df, cols, stat_line)

    print("\n=== Most similar players (2025-26) ===")
    for _, row in comps.iterrows():
        print(f"  {row['PLAYER_NAME']:<28} {row['TEAM_ABBREVIATION']:<4} "
              f"{row['PTS']:5.1f} pts {row['REB']:4.1f} reb {row['AST']:4.1f} ast  "
              f"PER {row['bref_PER']:5.1f}  ->  ${row['Sal2526']:,.0f}")

    lo = comps["Sal2526"].min()
    hi = comps["Sal2526"].max()
    print(f"\n=== Salary estimate ===")
    print(f"  Similarity-weighted estimate: ${estimate:,.0f}")
    print(f"  Comp range:                   ${lo:,.0f} - ${hi:,.0f}")


if __name__ == "__main__":
    main()

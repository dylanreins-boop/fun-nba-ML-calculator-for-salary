"""NBA Salary Comp Tool - Streamlit app.

Required inputs: Age, PTS, REB, AST, FG%, 3P%.
Optional add-ons: any other stat sharpens the match when provided.

Run locally:   streamlit run streamlit_app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

DATA_PATH = Path(__file__).parent / "data" / "comp_data.csv"

REQUIRED = {
    "age": "Age",
    "pts": "PTS / game",
    "reb": "REB / game",
    "ast": "AST / game",
    "fg_pct": "FG% (0-1)",
    "fg3_pct": "3P% (0-1)",
}

# label shown in the picker -> column in comp_data.csv
OPTIONAL = {
    "MIN — Minutes Per Game": "min",
    "GP — Games Played": "gp",
    "TO — Turnovers Per Game": "tov",
    "STL — Steals Per Game": "stl",
    "BLK — Blocks Per Game": "blk",
    "OR — Offensive Rebounds Per Game": "oreb",
    "DR — Defensive Rebounds Per Game": "dreb",
    "FGM — Field Goals Made Per Game": "fgm",
    "FGA — Field Goals Attempted Per Game": "fga",
    "3PM — Threes Made Per Game": "fg3m",
    "3PA — Threes Attempted Per Game": "fg3a",
    "FTM — Free Throws Made Per Game": "ftm",
    "FTA — Free Throws Attempted Per Game": "fta",
    "FT% — Free Throw Percentage (0-1)": "ft_pct",
    "PF — Fouls Per Game": "pf",
    "AST/TO — Assist To Turnover Ratio": "ast_to",
    "STL/TO — Steal To Turnover Ratio": "stl_to",
    "SC-EFF — Scoring Efficiency (PTS per FGA)": "sc_eff",
    "SH-EFF — Shooting Efficiency (eFG%)": "sh_eff",
    "DD2 — Double Doubles (season total)": "dd2",
    "TD3 — Triple Doubles (season total)": "td3",
    "PER — Player Efficiency Rating": "per",
    "VORP — Value Over Replacement Player": "vorp",
}

N_COMPS = 8

# preset values for the required stats: [age, pts, reb, ast, fg%, 3p%]
PRESETS = {
    "Star": [27.0, 27.0, 6.5, 6.0, 0.500, 0.380],
    "Solid starter": [26.0, 16.5, 5.5, 3.5, 0.480, 0.365],
    "Role player": [25.0, 9.0, 3.5, 1.8, 0.450, 0.355],
    "End of bench": [24.0, 4.5, 2.0, 1.0, 0.430, 0.320],
}
DEFAULT = [25.0, 20.0, 5.0, 4.0, 0.470, 0.360]


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def find_comps(df, stat_line, cols):
    """Z-score the chosen stats, rank players by per-dimension RMS distance.

    RMS (rather than raw Euclidean) keeps distances comparable whether the
    user provided 6 stats or 20.
    """
    means = df[cols].mean()
    stds = df[cols].std().replace(0, 1)
    X = (df[cols] - means) / stds
    q = (pd.Series(stat_line, index=cols) - means) / stds

    rms = np.sqrt(((X - q) ** 2).mean(axis=1))
    comps = df.assign(distance=rms).nsmallest(N_COMPS, "distance").copy()

    weights = 1.0 / (comps["distance"] + 0.05)
    estimate = float(np.average(comps["salary"], weights=weights))
    comps["match"] = ((1 - comps["distance"] / 2.2).clip(lower=0) * 100)
    return comps, estimate


def money(v):
    return f"${v / 1e6:.1f}M" if v >= 1e6 else f"${v / 1e3:.0f}K"


st.set_page_config(page_title="NBA Salary Comp Tool", page_icon="🏀", layout="wide")

st.title("🏀 NBA Salary Comp Tool")
st.caption(
    "Enter age plus core averages (required), add any optional stats to sharpen the match, "
    "and see the most statistically similar players from the 2025-26 season with a "
    "similarity-weighted salary estimate. Built on 395 players (min. 15 games, 10 MPG). "
    "Sources: stats.nba.com and basketball-reference.com."
)

df = load_data()

with st.sidebar:
    st.header("Required")

    pick = st.selectbox(
        "Autofill from a real player",
        ["(manual entry)"] + sorted(df["player"].tolist()),
    )
    preset = st.radio("Or use a preset", ["(none)"] + list(PRESETS), horizontal=True)

    player_row = None
    if pick != "(manual entry)":
        player_row = df.loc[df["player"] == pick].iloc[0]
        base = [float(player_row[c]) for c in REQUIRED]
    elif preset != "(none)":
        base = PRESETS[preset]
    else:
        base = DEFAULT

    c1, c2 = st.columns(2)
    age = c1.number_input("Age", 18.0, 45.0, base[0], 1.0)
    pts = c2.number_input("PTS / game", 0.0, 45.0, base[1], 0.1)
    reb = c1.number_input("REB / game", 0.0, 20.0, base[2], 0.1)
    ast = c2.number_input("AST / game", 0.0, 15.0, base[3], 0.1)
    fg = c1.number_input("FG% (0-1)", 0.0, 1.0, base[4], 0.001, format="%.3f")
    fg3 = c2.number_input("3P% (0-1)", 0.0, 1.0, base[5], 0.001, format="%.3f")

    st.header("Optional add-ons")
    st.caption("Each stat you add is included in the similarity match.")
    chosen = st.multiselect("Add stats", list(OPTIONAL), placeholder="Pick stats to add...")

    optional_values = {}
    if chosen:
        oc1, oc2 = st.columns(2)
        for i, label in enumerate(chosen):
            col = OPTIONAL[label]
            if player_row is not None:
                default = float(player_row[col])
            else:
                default = float(df[col].median())
            short = label.split(" — ")[0]
            target = oc1 if i % 2 == 0 else oc2
            step = 0.001 if df[col].max() <= 1.5 else (1.0 if df[col].max() > 50 else 0.1)
            fmt = "%.3f" if step == 0.001 else ("%.0f" if step == 1.0 else "%.1f")
            optional_values[col] = target.number_input(short, value=default, step=step, format=fmt)

cols = list(REQUIRED.keys()) + list(optional_values.keys())
stat_line = [age, pts, reb, ast, fg, fg3] + list(optional_values.values())

comps, estimate = find_comps(df, stat_line, cols)

m1, m2, m3 = st.columns(3)
m1.metric("Estimated salary", money(estimate))
m2.metric("Comp range (low)", money(comps["salary"].min()))
m3.metric("Comp range (high)", money(comps["salary"].max()))
st.caption(f"Matching on {len(cols)} stats: " + ", ".join(c.upper().replace('_', '/') for c in cols))

st.subheader("Closest comparables")
show_cols = ["player", "team", "pos"] + cols + ["salary", "match"]
column_config = {
    "player": "Player", "team": "Team", "pos": "Pos",
    "age": st.column_config.NumberColumn("Age", format="%.0f"),
    "salary": st.column_config.NumberColumn("2025-26 Salary", format="dollar"),
    "match": st.column_config.ProgressColumn("Match", format="%.0f%%", min_value=0, max_value=100),
}
for col in cols:
    if col in ("age",):
        continue
    fmt = "%.3f" if df[col].max() <= 1.5 else ("%.0f" if float(df[col].max()) > 50 else "%.1f")
    column_config[col] = st.column_config.NumberColumn(col.upper().replace("_", "/"), format=fmt)

st.dataframe(
    comps[show_cols],
    hide_index=True,
    use_container_width=True,
    column_config=column_config,
)

st.bar_chart(comps.set_index("player")["salary"], horizontal=True)

st.caption(
    "Estimate = average of the 8 nearest comps' actual salaries, weighted by 1/distance "
    "so near-identical players count more. Stats are z-scored before measuring distance, "
    "and distance is averaged per-stat so adding optional stats refines the match rather "
    "than diluting it. Age is required because two players with identical stats earn very "
    "differently at 24 vs 34. Note: DQ, ejections, flagrant/technical fouls, and games "
    "started aren't tracked in this dataset. Comps' salaries reflect their contract "
    "situations (rookie scale, max deals), not pure market value."
)

"""NBA Salary Comp Tool - Streamlit app.

Enter a stat line, see the most statistically similar 2025-26 NBA players,
and get a similarity-weighted salary estimate.

Run locally:   streamlit run streamlit_app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

DATA_PATH = Path(__file__).parent / "data" / "comp_data.csv"

FEATURES = ["pts", "reb", "ast", "tov", "fg_pct", "fg3_pct", "per", "vorp"]
N_COMPS = 8

PRESETS = {
    "Star": [27.0, 6.5, 6.0, 3.0, 0.500, 0.380, 24.0, 4.5],
    "Solid starter": [16.5, 5.5, 3.5, 1.8, 0.480, 0.365, 16.5, 1.5],
    "Role player": [9.0, 3.5, 1.8, 1.0, 0.450, 0.355, 12.5, 0.3],
    "End of bench": [4.5, 2.0, 1.0, 0.6, 0.430, 0.320, 9.0, -0.3],
}
DEFAULT = [20.0, 5.0, 4.0, 2.0, 0.470, 0.360, 18.0, 1.5]


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def find_comps(df, stat_line):
    """Z-score all stats, rank players by Euclidean distance to the input line."""
    means = df[FEATURES].mean()
    stds = df[FEATURES].std()
    X = (df[FEATURES] - means) / stds
    q = (pd.Series(stat_line, index=FEATURES) - means) / stds

    dist = np.sqrt(((X - q) ** 2).sum(axis=1))
    comps = df.assign(distance=dist).nsmallest(N_COMPS, "distance").copy()

    weights = 1.0 / (comps["distance"] + 0.1)
    estimate = float(np.average(comps["salary"], weights=weights))
    comps["match"] = (1 - comps["distance"] / 6).clip(lower=0) * 100
    return comps, estimate


def money(v):
    return f"${v / 1e6:.1f}M" if v >= 1e6 else f"${v / 1e3:.0f}K"


st.set_page_config(page_title="NBA Salary Comp Tool", page_icon="🏀", layout="wide")

st.title("🏀 NBA Salary Comp Tool")
st.caption(
    "Enter a stat line and find the most statistically similar players from the "
    "2025-26 season, with a salary estimate weighted by similarity. "
    "Built on 395 players (min. 15 games, 10 MPG). "
    "Sources: stats.nba.com and basketball-reference.com."
)

df = load_data()

with st.sidebar:
    st.header("Stat Line")

    pick = st.selectbox(
        "Autofill from a real player",
        ["(manual entry)"] + sorted(df["player"].tolist()),
    )
    preset = st.radio("Or use a preset", ["(none)"] + list(PRESETS), horizontal=True)

    if pick != "(manual entry)":
        row = df.loc[df["player"] == pick].iloc[0]
        base = [float(row[f]) for f in FEATURES]
    elif preset != "(none)":
        base = PRESETS[preset]
    else:
        base = DEFAULT

    c1, c2 = st.columns(2)
    pts = c1.number_input("PTS / game", 0.0, 45.0, base[0], 0.1)
    reb = c2.number_input("REB / game", 0.0, 20.0, base[1], 0.1)
    ast = c1.number_input("AST / game", 0.0, 15.0, base[2], 0.1)
    tov = c2.number_input("TOV / game", 0.0, 8.0, base[3], 0.1)
    fg = c1.number_input("FG% (0-1)", 0.0, 1.0, base[4], 0.001, format="%.3f")
    fg3 = c2.number_input("3P% (0-1)", 0.0, 1.0, base[5], 0.001, format="%.3f")
    per = c1.number_input("PER", -5.0, 40.0, base[6], 0.1)
    vorp = c2.number_input("VORP", -3.0, 10.0, base[7], 0.1)

stat_line = [pts, reb, ast, tov, fg, fg3, per, vorp]
comps, estimate = find_comps(df, stat_line)

m1, m2, m3 = st.columns(3)
m1.metric("Estimated salary", money(estimate))
m2.metric("Comp range (low)", money(comps["salary"].min()))
m3.metric("Comp range (high)", money(comps["salary"].max()))

st.subheader("Closest comparables")
table = comps[["player", "team", "pos", "pts", "reb", "ast", "tov",
               "fg_pct", "fg3_pct", "per", "vorp", "salary", "match"]].copy()
st.dataframe(
    table,
    hide_index=True,
    use_container_width=True,
    column_config={
        "player": "Player",
        "team": "Team",
        "pos": "Pos",
        "pts": st.column_config.NumberColumn("PTS", format="%.1f"),
        "reb": st.column_config.NumberColumn("REB", format="%.1f"),
        "ast": st.column_config.NumberColumn("AST", format="%.1f"),
        "tov": st.column_config.NumberColumn("TOV", format="%.1f"),
        "fg_pct": st.column_config.NumberColumn("FG%", format="%.3f"),
        "fg3_pct": st.column_config.NumberColumn("3P%", format="%.3f"),
        "per": st.column_config.NumberColumn("PER", format="%.1f"),
        "vorp": st.column_config.NumberColumn("VORP", format="%.1f"),
        "salary": st.column_config.NumberColumn("2025-26 Salary", format="dollar"),
        "match": st.column_config.ProgressColumn("Match", format="%.0f%%", min_value=0, max_value=100),
    },
)

st.bar_chart(comps.set_index("player")["salary"], horizontal=True)

st.caption(
    "Estimate = average of the 8 nearest comps' actual salaries, weighted by 1/distance "
    "so near-identical players count more. Stats are z-scored before measuring distance, "
    "so each stat contributes relative to how much it varies league-wide. "
    "Remember: comps' salaries reflect their contract situations (rookie scale, max deals), "
    "not pure market value."
)

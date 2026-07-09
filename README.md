# NBA Contract Value Model

Predicting what NBA players *should* earn from their 2025-26 on-court stats, then
comparing against their actual salaries to find the most over- and underpaid contracts.

## What's here

| Piece | File | What it does |
|---|---|---|
| **Streamlit app** | `streamlit_app.py` | Enter any stat line → see the 8 most similar real players and a salary estimate |
| **Notebook** | `notebooks/nba_contract_model.ipynb` | Full walkthrough: data, model comparison, surplus-value rankings, comp tool |
| **Pipeline** | `scripts/01`–`05` | Scrapes stats.nba.com + Basketball-Reference, merges, trains models |
| **Comp tool (CLI)** | `scripts/06_player_comp_tool.py` | Same comparables logic from the command line |
| **Data** | `data/comp_data.csv` | 395 players: per-game stats, PER, VORP, 2025-26 salary |

## Run the app locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Publish to Streamlit Community Cloud (free)

1. Push this folder to a GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app** → pick your repo → set **Main file path** to `streamlit_app.py`.
4. Deploy. You get a public `*.streamlit.app` URL you can share.

The app only needs `data/comp_data.csv`, which ships in the repo — no scraping or
API keys at runtime.

## How the salary estimate works

1. **Required inputs:** Age, PTS, REB, AST, FG%, 3P%. Age matters because two players
   with identical stats earn very differently at 24 (rookie scale) vs 34 (vet market).
2. **Optional add-ons:** MIN, GP, TO, STL, BLK, OR/DR, FGM/FGA, 3PM/3PA, FTM/FTA/FT%,
   PF, AST/TO, STL/TO, SC-EFF, SH-EFF, DD2, TD3, PER, VORP — each one you provide is
   added to the similarity match.
3. Every chosen stat is **z-scored** against the league, so each counts relative to how
   much it varies. Players are ranked by per-stat RMS distance (so adding stats refines
   the match rather than diluting it).
4. The estimate is the average of the 8 nearest players' actual salaries, **weighted by
   1/distance** so near-identical comps dominate.

The notebook also trains a random forest on ~70 features (tracking + hustle stats
included), reaching cross-validated **R² ≈ 0.62** on log-salary — stats explain about
60% of pay; the rest is contract history, market size, injuries, and leverage.

## Refreshing the data

```bash
python scripts/01_collect_stats.py        # stats.nba.com (11 bulk calls)
python scripts/02_collect_contracts.py    # Basketball-Reference contracts + advanced
python scripts/03_merge_data.py           # match players across sources
python scripts/04_feature_engineering.py  # filter + build model_ready.csv
python scripts/05_train_model.py          # retrain, rebuild valuations
```

## Caveats

- Rookie-scale players *should* look underpaid — that's the CBA, not a market failure.
- Injured stars look "overpaid" because the model sees reduced stats, not reduced ability.
- Salaries are 2025-26 cap hits, not what a player would command renegotiating today.

Data sources: [stats.nba.com](https://www.nba.com/stats) (via
[`nba_api`](https://github.com/swar/nba_api)) and
[basketball-reference.com](https://www.basketball-reference.com/contracts/players.html).

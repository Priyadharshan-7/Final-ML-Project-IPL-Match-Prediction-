# 🏏 IPL Match Winner Predictor

An end-to-end machine learning project that predicts the winner of a hypothetical
IPL match **before it starts**, using only pre-match information: each team's
historical form, their record at the chosen venue, their head-to-head history, and
the toss outcome. Wrapped in a polished, animated **Streamlit** web app.

---

## 📁 Project Structure & File Formats

| File | Format | Purpose |
|---|---|---|
| `ipl_matches_dataset.csv` | CSV (1,062 rows × 17 cols) | Raw historical match data — the "ground truth" every other file is built from |
| `ipl_engineered_features.csv` | CSV (1,062 rows × 15 cols) | Same matches, converted into ML-ready numeric features (leakage-free) |
| `IPL_Winner_Prediction.ipynb` | Jupyter Notebook | The full data-science workflow: EDA → feature engineering → 5-fold cross-validation → tuning → evaluation → saving the model |
| `ipl_winner_model.pkl` | Pickle (via `joblib`) | The trained, serialized model + metadata, ready for inference |
| `team_stats.pkl` | Pickle (via `joblib`) | A lookup table of each team's *latest* win-rates, venue history and head-to-head record, used by the app to build features for a brand-new match |
| `app.py` | Python / Streamlit | The interactive web app — loads the two `.pkl` files and serves predictions |
| `requirements.txt` | Plain text | Exact package versions needed to run everything |

### Why two `.pkl` files instead of one?
A machine learning model only knows how to turn **numbers** into a **prediction** — it
has no idea what "Mumbai Indians" or "Wankhede Stadium" means. `team_stats.pkl` is the
"memory" that translates a real-world matchup into the numeric features the model
expects. This mirrors how production ML systems separate the **model** from the
**feature store**.

---

## 1. `ipl_matches_dataset.csv` — the raw data

Columns: `match_id, season, date, city, venue, team1, team2, toss_winner,
toss_decision, team1_score, team1_wickets, team2_score, team2_wickets, winner,
loser, win_margin_type, win_margin`

It covers all 10 current IPL franchises across the **2008–2024** seasons (1,062
matches total). Because a single clean, fully-labeled real IPL ball-by-ball dataset
isn't something I can pull from memory reliably, this file is **synthetically
generated** with realistic, IPL-accurate structure:

- Real team names, home venues, and cities
- Season-by-season franchise activity (e.g. Gujarat Titans & Lucknow Super Giants only from 2022, matching real IPL history)
- Each team assigned a long-run "strength" rating (e.g. CSK/MI historically stronger) plus random season-to-season form drift
- Home-ground advantage, toss-decision bias (modern IPL teams prefer chasing), and realistic T20 score ranges (~95–245)
- Winners are computed from a logistic win-probability model driven by the strength differential — not randomly assigned

This makes the dataset statistically realistic enough to demonstrate genuine
patterns (home advantage, toss impact, strong vs. weak teams) — perfect for
learning and portfolio purposes. **If you want to swap in real historical IPL data
later**, just replace this CSV with the same column names and rerun the notebook.

---

## 2. `ipl_engineered_features.csv` — the ML-ready dataset

This is produced by the notebook's feature-engineering step. The single most
important design decision in this project is **avoiding data leakage**:

> ❌ **Wrong approach:** compute "Team X's win rate" using the *entire* dataset,
> then use it as a feature. This leaks future results into the past.
>
> ✅ **Correct approach (used here):** walk through matches in chronological order
> and, for every match, compute each feature using **only matches that happened
> before it**.

Columns produced:

| Column | Meaning |
|---|---|
| `team1_win_pct` | Team1's win rate in all prior matches |
| `team2_win_pct` | Team2's win rate in all prior matches |
| `team1_form5` | Team1's win rate in just their last 5 matches (recent form) |
| `team2_form5` | Team2's win rate in just their last 5 matches |
| `team1_venue_win_pct` | Team1's historical win rate specifically at this venue |
| `h2h_team1_win_pct` | Team1's win rate specifically against Team2 |
| `toss_winner_is_team1` | 1 if Team1 won the toss, else 0 |
| `toss_decision_field` | 1 if the toss winner chose to field first |
| `team1_wins` | **Target** — 1 if Team1 won, 0 if Team2 won |

---

## 3. `IPL_Winner_Prediction.ipynb` — the ML pipeline

Open this in Jupyter/VS Code/Anaconda. It's organized into 10 sections:

1. **Load the dataset** — shape, dtypes, summary stats
2. **EDA** — win counts by team, toss-impact pie chart, toss-decision vs outcome,
   score distributions, most-used venues
3. **Feature engineering** — the leakage-free pipeline described above, plus a
   correlation heatmap of features vs. the target
4. **Train/test split** — 80/20, stratified so both splits have the same win/loss ratio
5. **5-fold Stratified Cross-Validation** — compares **Logistic Regression, Random
   Forest, Gradient Boosting, and SVM (RBF)** on the training set, with a boxplot of
   fold-by-fold accuracy
6. **GridSearchCV** — hyperparameter-tunes whichever model won step 5
7. **Held-out test evaluation** — accuracy, classification report, confusion matrix,
   feature importance/coefficients
8. **Refit on all data + save artifacts** — writes `ipl_winner_model.pkl` and
   `team_stats.pkl`
9. **Quick manual prediction** — a `predict_match()` helper you can call directly
10. **Summary** — what was built and ideas for extending it

**Result on this run:** Logistic Regression was the best model
(mean CV accuracy ≈ 65%, held-out test accuracy ≈ 69%). This might look modest
compared to a typical 90%+ classroom demo — that's intentional and honest. Cricket
match outcomes are genuinely hard to predict (that's what makes the sport exciting!),
and any IPL model — professional analytics companies included — that claims >75%
accuracy on a single pre-match feature set should be viewed with skepticism.

---

## 4. `ipl_winner_model.pkl` — the saved model

Created with `joblib.dump()`. It's a Python dictionary containing:

```python
{
  "model": <the trained scikit-learn estimator>,
  "model_name": "Logistic Regression",
  "features": ["team1_win_pct", "team2_win_pct", ...],   # exact column order the model expects
  "cv_accuracy": 0.651,
  "test_accuracy": 0.690,
}
```

Bundling metadata alongside the model (instead of saving the bare model object) means
`app.py` never has to hard-code the feature list or accuracy numbers — it reads them
straight from the file.

## 5. `team_stats.pkl` — the feature-store lookup

```python
{
  "team_win_pct":  {"Mumbai Indians": 0.58, ...},
  "team_form5":    {"Mumbai Indians": 0.6, ...},
  "venue_win_pct": {"Mumbai Indians||Wankhede Stadium": 0.71, ...},
  "h2h_win_pct":   {"Mumbai Indians||Chennai Super Kings": 0.52, ...},
  "teams": [...], "venues": [...], "cities": [...]
}
```

This is what lets the Streamlit app answer "what if these two teams played *today*
at *this* venue?" — it looks up each team's latest stats instead of recalculating
from scratch.

---

## 6. `app.py` — the Streamlit web app

**Run it with:**
```bash
pip install -r requirements.txt
streamlit run app.py
```

**UI design:**
- Dark, stadium-inspired gradient theme with each team's real franchise color
- Sidebar match-setup panel: pick Team 1, Team 2, Venue, Toss Winner, Toss Decision
- Two side-by-side **team cards** showing live stats (overall win%, recent form,
  venue record, head-to-head) that update instantly as you change dropdowns
- On clicking **Predict Winner**:
  - An animated banner announcing the predicted winner in that team's color
  - A stacked horizontal probability bar (Team1 % vs Team2 %) built with Plotly
  - A **radar chart** comparing both teams across 4 dimensions at a glance
  - An expandable panel showing the exact numeric features fed into the model
    (great for explaining "how" the model decided, in interviews)

**How prediction works internally:** the app rebuilds the exact same 8 features
used in training (via `team_stats.pkl`), passes them to `model.predict_proba()`,
and renders both class probabilities.

---

## 7. `requirements.txt`

Pinned to the exact versions used to train the model in this environment. If you
retrain locally with different scikit-learn/pandas versions, **retrain and re-save
the `.pkl` files in that same environment** — pickle files are version-sensitive,
which is exactly the version-mismatch issue you hit on your last few projects.
Keeping the training notebook and the app's `pip freeze` in sync avoids it entirely.

---

## 💡 Why this project is a strong portfolio piece

- Demonstrates **data leakage awareness** (point-in-time feature engineering) — a
  detail most beginner sports-prediction projects get wrong, and a great interview
  talking point
- Shows **proper model selection methodology**: cross-validation → grid search →
  held-out test, not just "train one model and report accuracy"
- Has a genuinely **interactive, unique UI** (radar chart + live stat cards) instead
  of a bare form-and-output page
- Is **extensible**: swap in real ball-by-ball IPL data, add player-level features,
  or replace win-percentages with an Elo rating system

## 🗣️ Interview Talking Points

- *"How did you avoid data leakage?"* → explain the chronological feature computation
- *"Why did you choose cross-validation over a single train/test split?"* → more
  reliable estimate of generalization, reduces variance from a single lucky/unlucky split
- *"Why is accuracy only ~65-70%?"* → cricket has high inherent variance; discuss the
  bias-variance tradeoff and what additional data (player form, weather, pitch report)
  could improve it
- *"How would you deploy this?"* → separate the model artifact from the feature store,
  exactly as `ipl_winner_model.pkl` and `team_stats.pkl` do here

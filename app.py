"""
🏏 IPL Match Winner Predictor
=============================
A Streamlit app that predicts the winner of a hypothetical IPL match using
a Logistic Regression model trained with 5-fold cross-validation on
historical team form, venue history, and head-to-head record.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# ----------------------------------------------------------------------
# Page config + global style
# ----------------------------------------------------------------------
st.set_page_config(page_title="IPL Winner Predictor", page_icon="🏏", layout="wide")

TEAM_COLORS = {
    "Mumbai Indians": "#004BA0",
    "Chennai Super Kings": "#FDB913",
    "Kolkata Knight Riders": "#3A225D",
    "Royal Challengers Bengaluru": "#EC1C24",
    "Delhi Capitals": "#17449B",
    "Punjab Kings": "#ED1B24",
    "Rajasthan Royals": "#254AA5",
    "Sunrisers Hyderabad": "#F26522",
    "Gujarat Titans": "#1C1C4E",
    "Lucknow Super Giants": "#A5D6E8",
}
TEAM_SHORT = {
    "Mumbai Indians": "MI", "Chennai Super Kings": "CSK", "Kolkata Knight Riders": "KKR",
    "Royal Challengers Bengaluru": "RCB", "Delhi Capitals": "DC", "Punjab Kings": "PBKS",
    "Rajasthan Royals": "RR", "Sunrisers Hyderabad": "SRH", "Gujarat Titans": "GT",
    "Lucknow Super Giants": "LSG",
}

st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #0f1720 0%, #1a2634 55%, #0f1720 100%); }
h1, h2, h3, h4, p, label, span, div { color: #eef2f6; }
.hero {
    text-align:center; padding: 22px 10px 6px 10px;
}
.hero h1 { font-size: 2.6rem; margin-bottom:0; letter-spacing:1px;}
.hero p { color:#9fb3c8; font-size:1.05rem; margin-top:4px;}
.team-card {
    border-radius: 16px; padding: 18px; text-align:center;
    box-shadow: 0 6px 18px rgba(0,0,0,0.35); border: 1px solid rgba(255,255,255,0.08);
}
.badge {
    display:inline-block; padding: 6px 14px; border-radius: 999px; font-weight:700;
    font-size: 0.85rem; color:white; margin: 4px 3px;
}
.stat-row { display:flex; justify-content:space-between; padding: 3px 0; font-size:0.92rem; color:#c7d3de;}
.vs-text { font-size:2.2rem; font-weight:800; text-align:center; color:#f2c94c; padding-top: 40px;}
.result-banner {
    border-radius: 18px; padding: 22px; text-align:center; margin-top:10px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
}
footer {visibility:hidden;}
            section[data-testid="stSidebar"] {
    background: #111827;   /* ← Change this color */
}
            /* Sidebar background */
section[data-testid="stSidebar"] {
    background: #0f1720;   /* Change this color */
}
            
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🏏 IPL Match Winner Predictor</h1>
<p>Machine Learning model trained with 5-fold Stratified Cross-Validation on historical IPL form, venue &amp; head-to-head data</p>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Load artifacts
# ----------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    bundle = joblib.load("ipl_winner_model.pkl")
    stats = joblib.load("team_stats.pkl")
    return bundle, stats

try:
    bundle, stats = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Please make sure `ipl_winner_model.pkl` and `team_stats.pkl` "
             "are in the same folder as app.py.")
    st.stop()

model = bundle["model"]
FEATURES = bundle["features"]
TEAMS = stats["teams"]
VENUES = stats["venues"]

# ----------------------------------------------------------------------
# Sidebar - match setup
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Match Setup")
    team1 = st.selectbox("Home / Team 1", TEAMS, index=TEAMS.index("Mumbai Indians") if "Mumbai Indians" in TEAMS else 0)
    team2 = st.selectbox("Away / Team 2", [t for t in TEAMS if t != team1],
                          index=0)
    venue = st.selectbox("Venue", VENUES)
    toss_winner = st.radio("Toss Winner", [team1, team2], horizontal=True)
    toss_decision = st.radio("Toss Decision", ["field", "bat"], horizontal=True)

    st.markdown("---")
    st.caption(f"Model: **{bundle['model_name']}**")
    st.caption(f"Cross-validated accuracy: **{bundle['cv_accuracy']*100:.1f}%**")
    st.caption(f"Held-out test accuracy: **{bundle['test_accuracy']*100:.1f}%**")
    predict_btn = st.button("🔮 Predict Winner", use_container_width=True, type="primary")

# ----------------------------------------------------------------------
# Helper: fetch stats safely
# ----------------------------------------------------------------------
def get_win_pct(d, key, default=0.5):
    return d.get(key, default)

t1_win_pct = get_win_pct(stats["team_win_pct"], team1)
t2_win_pct = get_win_pct(stats["team_win_pct"], team2)
t1_form = get_win_pct(stats["team_form5"], team1)
t2_form = get_win_pct(stats["team_form5"], team2)
t1_venue_pct = get_win_pct(stats["venue_win_pct"], f"{team1}||{venue}")
h2h_pct = get_win_pct(stats["h2h_win_pct"], f"{team1}||{team2}")

# ----------------------------------------------------------------------
# Team cards
# ----------------------------------------------------------------------
c1, c2, c3 = st.columns([4, 1, 4])
with c1:
    color = TEAM_COLORS.get(team1, "#444")
    st.markdown(f"""
    <div class="team-card" style="border-top:5px solid {color};">
      <span class="badge" style="background:{color};">{TEAM_SHORT.get(team1, team1)}</span>
      <h3>{team1}</h3>
      <div class="stat-row"><span>Overall Win %</span><b>{t1_win_pct*100:.1f}%</b></div>
      <div class="stat-row"><span>Recent Form (last 5)</span><b>{t1_form*100:.1f}%</b></div>
      <div class="stat-row"><span>Win % at {venue.split(',')[0]}</span><b>{t1_venue_pct*100:.1f}%</b></div>
      <div class="stat-row"><span>Head-to-Head vs {TEAM_SHORT.get(team2, team2)}</span><b>{h2h_pct*100:.1f}%</b></div>
    </div>
    """, unsafe_allow_html=True)
with c2:
    st.markdown('<div class="vs-text">VS</div>', unsafe_allow_html=True)
with c3:
    color2 = TEAM_COLORS.get(team2, "#444")
    st.markdown(f"""
    <div class="team-card" style="border-top:5px solid {color2};">
      <span class="badge" style="background:{color2};">{TEAM_SHORT.get(team2, team2)}</span>
      <h3>{team2}</h3>
      <div class="stat-row"><span>Overall Win %</span><b>{t2_win_pct*100:.1f}%</b></div>
      <div class="stat-row"><span>Recent Form (last 5)</span><b>{t2_form*100:.1f}%</b></div>
      <div class="stat-row"><span>Toss Winner</span><b>{toss_winner}</b></div>
      <div class="stat-row"><span>Decision</span><b>{toss_decision.title()}</b></div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# ----------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------
if predict_btn:
    row = pd.DataFrame([{
        "team1_win_pct": t1_win_pct,
        "team2_win_pct": t2_win_pct,
        "team1_form5": t1_form,
        "team2_form5": t2_form,
        "team1_venue_win_pct": t1_venue_pct,
        "h2h_team1_win_pct": h2h_pct,
        "toss_winner_is_team1": int(toss_winner == team1),
        "toss_decision_field": int(toss_decision == "field"),
    }])[FEATURES]

    proba = model.predict_proba(row)[0]          # [P(team2 wins), P(team1 wins)]
    p_team1, p_team2 = proba[1], proba[0]
    winner = team1 if p_team1 >= p_team2 else team2
    win_prob = max(p_team1, p_team2)
    winner_color = TEAM_COLORS.get(winner, "#2ecc71")

    st.markdown(f"""
    <div class="result-banner" style="background:linear-gradient(135deg,{winner_color}33,{winner_color}11); border:1px solid {winner_color}66;">
        <h2>🏆 Predicted Winner: <span style="color:{winner_color};">{winner}</span></h2>
        <p style="font-size:1.1rem;">Win Probability: <b>{win_prob*100:.1f}%</b></p>
    </div>
    """, unsafe_allow_html=True)

    # Probability gauge / bar chart
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[p_team1 * 100], y=[TEAM_SHORT.get(team1, team1)], orientation="h",
        marker_color=TEAM_COLORS.get(team1, "#4A90D9"), name=team1,
        text=[f"{p_team1*100:.1f}%"], textposition="inside"
    ))
    fig.add_trace(go.Bar(
        x=[p_team2 * 100], y=[TEAM_SHORT.get(team2, team2)], orientation="h",
        marker_color=TEAM_COLORS.get(team2, "#E67E22"), name=team2,
        text=[f"{p_team2*100:.1f}%"], textposition="inside"
    ))
    fig.update_layout(
        barmode="stack", height=180, showlegend=False,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(range=[0, 100], showgrid=False, visible=False),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#eef2f6", size=16),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Radar-style comparison
    categories = ["Overall Win%", "Recent Form", "Venue Win%", "H2H Win%"]
    t1_vals = [t1_win_pct, t1_form, t1_venue_pct, h2h_pct]
    t2_vals = [t2_win_pct, t2_form, 1 - t1_venue_pct, 1 - h2h_pct]

    radar = go.Figure()
    radar.add_trace(go.Scatterpolar(r=[v*100 for v in t1_vals] + [t1_vals[0]*100],
                                     theta=categories + [categories[0]],
                                     fill="toself", name=team1,
                                     line=dict(color=TEAM_COLORS.get(team1, "#4A90D9"))))
    radar.add_trace(go.Scatterpolar(r=[v*100 for v in t2_vals] + [t2_vals[0]*100],
                                     theta=categories + [categories[0]],
                                     fill="toself", name=team2,
                                     line=dict(color=TEAM_COLORS.get(team2, "#E67E22"))))
    radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100], color="#9fb3c8"),
                   bgcolor="rgba(0,0,0,0)"),
        showlegend=True, height=420,
        paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#eef2f6"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.15),
    )
    st.plotly_chart(radar, use_container_width=True)

    with st.expander("🔍 See the exact features fed into the model"):
        st.dataframe(row.T.rename(columns={0: "value"}), use_container_width=True)

else:
    st.info("Configure the match on the left sidebar, then click **Predict Winner** 🔮")

st.markdown("---")
st.caption("Built with Streamlit • scikit-learn • Plotly  |  Educational project — predictions are for entertainment/portfolio purposes only.")

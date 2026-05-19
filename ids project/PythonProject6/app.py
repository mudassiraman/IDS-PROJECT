# ============================================================
# APP.PY — Elite Sports Intelligence Suite with Team Crests
# ============================================================
# Run using:
#   streamlit run app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Set elite page structural configuration
st.set_page_config(
    page_title="StatStrike Pro | Elite Sports Intelligence",
    page_icon="📊",
    layout="wide"
)

# ============================================================
# VERIFIED PREMIUM TEAM CREST ASSET RESOURCE DICTIONARY
# ============================================================
TEAM_LOGOS = {
    "Arsenal": "https://upload.wikimedia.org/wikipedia/en/5/53/Arsenal_FC.svg",
    "Aston Villa": "https://upload.wikimedia.org/wikipedia/en/9/9f/Aston_Villa_logo.svg",
    "Bournemouth": "https://upload.wikimedia.org/wikipedia/en/e/e5/AFC_Bournemouth_%282013%29.svg",
    "Brentford": "https://upload.wikimedia.org/wikipedia/en/2/2a/Brentford_FC_crest.svg",
    "Brighton": "https://upload.wikimedia.org/wikipedia/en/f/fd/Brighton_%26_Hove_Albion_FC_crest.svg",
    "Burnley": "https://upload.wikimedia.org/wikipedia/en/6/62/Burnley_F.C._Logo.svg",
    "Chelsea": "https://upload.wikimedia.org/wikipedia/en/c/cc/Chelsea_FC.svg",
    "Crystal Palace": "https://upload.wikimedia.org/wikipedia/en/a/a2/Crystal_Palace_FC_crest_%282022%29.svg",
    "Everton": "https://upload.wikimedia.org/wikipedia/en/7/7c/Everton_FC_crest.svg",
    "Fulham": "https://upload.wikimedia.org/wikipedia/en/c/c2/Fulham_FC_%28shield%29.svg",
    "Leeds": "https://upload.wikimedia.org/wikipedia/en/5/54/Leeds_United_F.C._logo.svg",
    "Liverpool": "https://upload.wikimedia.org/wikipedia/en/0/0c/Liverpool_FC.svg",
    "Man City": "https://upload.wikimedia.org/wikipedia/en/e/eb/Manchester_City_FC_badge.svg",
    "Man United": "https://upload.wikimedia.org/wikipedia/en/7/7a/Manchester_United_FC_crest.svg",
    "Newcastle": "https://upload.wikimedia.org/wikipedia/en/5/56/Newcastle_United_F.C._crest.svg",
    "Nott'm Forest": "https://upload.wikimedia.org/wikipedia/en/e/e5/Nottingham_Forest_F.C._logo.svg",
    "Sunderland": "https://upload.wikimedia.org/wikipedia/en/7/77/Sunderland_AFC_crest.svg",
    "Tottenham": "https://upload.wikimedia.org/wikipedia/en/b/b4/Tottenham_Hotspur.svg",
    "West Ham": "https://upload.wikimedia.org/wikipedia/en/c/c2/West_Ham_United_FC_crest.svg",
    "Wolves": "https://upload.wikimedia.org/wikipedia/en/f/fc/Wolverhampton_Wanderers.svg"
}


def get_logo_url(team_name):
    """Safely retrieves a logo asset URL, fallback to neutral football icon if undefined."""
    return TEAM_LOGOS.get(team_name, "https://upload.wikimedia.org/wikipedia/commons/d/d3/Soccerball.svg")


# ============================================================
# HIGH-END EXECUTIVE VISUAL STYLING (OPTICAL CORPORATE THEME)
# ============================================================
st.markdown("""
    <style>
    /* Global Base Styling */
    .main { background-color: #0b0f19; color: #f1f5f9; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    div[data-testid="stHeader"] { background-color: rgba(11, 15, 25, 0); }

    /* Control Panel & Sidebar Customization */
    div[data-testid="stSidebar"] { background-color: #0f172a !important; border-right: 1px solid #1e293b; }
    .stSelectbox div[data-baseweb="select"], .stDatePicker div {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 6px !important;
        color: #ffffff !important;
    }
    .stSelectbox label, .stDatePicker label, .sidebar-title {
        color: #94a3b8 !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-size: 11px;
    }

    /* Professional Top Branding Header */
    .brand-container {
        padding: 25px 0;
        border-bottom: 1px solid #1e293b;
        margin-bottom: 25px;
    }
    .brand-title { font-size: 32px; font-weight: 800; color: #ffffff; letter-spacing: -0.02em; }
    .brand-title span { color: #3b82f6; }
    .brand-subtitle { color: #64748b; font-size: 14px; margin-top: 2px; }

    /* Match Week Fixture Row Grid Ribbons */
    .fixture-ribbon {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 8px;
        padding: 14px 25px;
        margin-bottom: 12px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        transition: transform 0.2s, border-color 0.2s;
    }
    .fixture-ribbon:hover { border-color: #334155; transform: translateY(-1px); }

    .ribbon-team-side { flex: 2; font-size: 16px; font-weight: 600; color: #f8fafc; display: flex; align-items: center; gap: 14px; }
    .ribbon-team-side.home { justify-content: flex-end; text-align: right; }
    .ribbon-team-side.away { justify-content: flex-start; text-align: left; }
    .ribbon-crest { width: 28px; height: 28px; object-fit: contain; }

    .ribbon-score-center {
        flex: 1;
        background-color: #1e293b;
        border-radius: 6px;
        padding: 6px 16px;
        font-weight: 700;
        font-size: 18px;
        color: #3b82f6;
        text-align: center;
        font-family: monospace;
        max-width: 90px;
        border: 1px solid #334155;
    }

    .ribbon-verdict-badge {
        flex: 1.5;
        text-align: center;
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
    }

    /* Deep Profiling Analytical Grid Cards */
    .profile-card {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 20px;
        height: 100%;
    }
    .profile-header {
        font-size: 11px;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin-bottom: 12px;
        border-bottom: 1px solid #1e293b;
        padding-bottom: 6px;
    }

    /* Corporate Form Badge Container Row */
    .form-wrapper { display: flex; gap: 4px; justify-content: center; margin-top: 6px; }
    .form-dot {
        width: 24px;
        height: 24px;
        border-radius: 4px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 11px;
        font-weight: 700;
        color: #ffffff;
    }
    .dot-w { background-color: #10b981; }
    .dot-d { background-color: #475569; }
    .dot-l { background-color: #dc2626; }
    </style>
""", unsafe_allow_html=True)


# ============================================================
# 1. LOAD MODEL, SCALER, AND HISTORICAL DATA ARTIFACTS
# ============================================================
@st.cache_resource
def load_pipeline_artifacts():
    try:
        model = joblib.load("models/best_model.pkl")
        model_name = joblib.load("models/best_model_name.pkl")
    except FileNotFoundError:
        st.error("❌ Model artifacts missing! Please verify execution of modeling.py and evaluation.py.")
        st.stop()

    scaler = None
    if os.path.exists("models/scaler.pkl"):
        scaler = joblib.load("models/scaler.pkl")

    return model, model_name, scaler


@st.cache_data
def load_historical_dataset():
    if os.path.exists("E0.csv"):
        df = pd.read_csv("E0.csv")
        df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%Y', errors='coerce')
        return df
    else:
        st.error("❌ Data context asset 'E0.csv' could not be located in directory!")
        st.stop()


model, model_name, scaler = load_pipeline_artifacts()
train_df = load_historical_dataset()

if hasattr(model, "feature_names_in_"):
    feat_cols = list(model.feature_names_in_)
else:
    feat_cols = ["home_avg_gf", "home_avg_ga", "away_avg_gf", "away_avg_ga", "home_pts", "away_pts"]

teams = sorted(list(set(train_df['HomeTeam'].dropna().unique())))


# ============================================================
# 2. PROCESSING METRICS & CORPORATE BADGES STREAK ENGINE
# ============================================================
def get_team_stats(team, date, df, n=5):
    past_games = df[((df['HomeTeam'] == team) | (df['AwayTeam'] == team)) & (df['Date'] < date)]
    past_games = past_games.sort_values(by='Date', ascending=False).head(n)

    games_played = len(past_games)
    if games_played == 0:
        return {"avg_gf": 1.0, "avg_ga": 1.0, "games": 0, "points": 0, "form": []}

    gf, ga, pts, form_streak = [], [], 0, []

    for _, row in past_games.iterrows():
        if row['HomeTeam'] == team:
            gf.append(row['FTHG'])
            ga.append(row['FTAG'])
            if row['FTR'] == 'H':
                pts += 3; form_streak.append('W')
            elif row['FTR'] == 'A':
                form_streak.append('L')
            else:
                pts += 1; form_streak.append('D')
        else:
            gf.append(row['FTAG'])
            ga.append(row['FTHG'])
            if row['FTR'] == 'A':
                pts += 3; form_streak.append('W')
            elif row['FTR'] == 'H':
                form_streak.append('L')
            else:
                pts += 1; form_streak.append('D')

    return {"avg_gf": np.mean(gf), "avg_ga": np.mean(ga), "games": games_played, "points": pts, "form": form_streak}


def build_features(home_stats, away_stats, feature_order):
    data = {
        "home_avg_gf": [home_stats["avg_gf"]], "home_avg_ga": [home_stats["avg_ga"]],
        "away_avg_gf": [away_stats["avg_gf"]], "away_avg_ga": [away_stats["avg_ga"]],
        "home_pts": [home_stats["points"]], "away_pts": [away_stats["points"]]
    }
    return pd.DataFrame(data).reindex(columns=feature_order, fill_value=0)


def calculate_team_rating(stats):
    rating = (stats["avg_gf"] * 3.5) + (stats["points"] * 0.5) - (stats["avg_ga"] * 2.0)
    return max(1.0, min(10.0, round(5.0 + rating, 1)))


def generate_form_html(form_list):
    if not form_list: return "<div style='color:#64748b; font-size:12px;'>No records</div>"
    html = '<div class="form-wrapper">'
    for res in form_list:
        cls = 'dot-w' if res == 'W' else ('dot-d' if res == 'D' else 'dot-l')
        html += f'<div class="form-dot {cls}">{res}</div>'
    html += '</div>'
    return html


# ============================================================
# 3. COMPACT MATCH PREDICTION PIPELINE ENGINE
# ============================================================
def predict_match(home, away, match_date):
    dt = pd.Timestamp(match_date)
    home_stats = get_team_stats(home, dt, train_df, n=5)
    away_stats = get_team_stats(away, dt, train_df, n=5)

    X = build_features(home_stats, away_stats, feat_cols)
    if scaler is not None:
        X_scaled = pd.DataFrame(scaler.transform(X), columns=feat_cols)
        proba = model.predict_proba(X_scaled)[0]
    else:
        proba = model.predict_proba(X)[0]

    away_prob, draw_prob, home_prob = round(proba[0] * 100, 1), round(proba[1] * 100, 1), round(proba[2] * 100, 1)
    result_map = {0: "Away Win", 1: "Draw", 2: "Home Win"}
    predicted = result_map[int(np.argmax(proba))]

    home_goals = int(round((home_stats["avg_gf"] * 0.6) + (away_stats["avg_ga"] * 0.4)))
    away_goals = int(round((away_stats["avg_gf"] * 0.6) + (home_stats["avg_ga"] * 0.4)))

    if predicted == "Home Win" and home_goals <= away_goals:
        home_goals = away_goals + 1
    elif predicted == "Away Win" and away_goals <= home_goals:
        away_goals = home_goals + 1
    elif predicted == "Draw" and home_goals != away_goals:
        max_g = max(home_goals, away_goals)
        home_goals, away_goals = max_g, max_g

    return {
        "predicted": predicted, "home_prob": home_prob, "draw_prob": draw_prob, "away_prob": away_prob,
        "home_goals": home_goals, "away_goals": away_goals, "home_rating": calculate_team_rating(home_stats),
        "away_rating": calculate_team_rating(away_stats), "home_form_html": generate_form_html(home_stats["form"]),
        "away_form_html": generate_form_html(away_stats["form"]), "home_metrics": home_stats, "away_metrics": away_stats
    }


# ============================================================
# 4. STRUCTURED APPLICATION LAYOUT DRAWING
# ============================================================

# Brand Banner Frame
st.markdown("""
    <div class="brand-container">
        <h1 class="brand-title">STATSTRIKE // <span>INTELLIGENCE SUITE</span></h1>
        <p class="brand-subtitle">Automated Multi-Engine Predictive Modeling • English Premier League</p>
    </div>
""", unsafe_allow_html=True)

# ─── SIDEBAR: CUSTOM FIXTURE SIMULATOR ───
st.sidebar.markdown("<p class='sidebar-title'>Custom Match Engine</p>", unsafe_allow_html=True)
sb_home = st.sidebar.selectbox("🏠 Select Home Side", teams, index=0)
sb_away = st.sidebar.selectbox("✈️ Select Away Side", teams, index=1 if len(teams) > 1 else 0)
sb_date = st.sidebar.date_input("📅 Simulation Reference Date", pd.Timestamp("2026-05-19"))
run_custom = st.sidebar.button("🔮 Simulate Custom Fixture", type="primary", use_container_width=True)

# Main Application Frame Tabs
tab_auto, tab_custom = st.tabs(["📅 Automated Upcoming Matchweek", "🔮 Custom Simulation Matrix"])

# ─── TAB 1: AUTOMATED NEXT FIXTURES MATRIX ───
with tab_auto:
    st.write("Below are the calculated expectations for the upcoming Premier League round-robin matchweek:")

    # 10 Balanced Premier League Fixture Pairings for a Full Matchweek
    upcoming_fixtures = [
        ("Arsenal", "Everton"), ("Chelsea", "Man United"), ("Man City", "Liverpool"),
        ("Tottenham", "Wolves"), ("Newcastle", "Aston Villa"), ("West Ham", "Brighton"),
        ("Crystal Palace", "Bournemouth"), ("Fulham", "Brentford"), ("Leeds", "Burnley"),
        ("Nott'm Forest", "Sunderland")
    ]

    # Reference upcoming date (Next fixture block following dataset max date)
    auto_ref_date = pd.Timestamp("2026-05-19")

    for home, away in upcoming_fixtures:
        res = predict_match(home, away, auto_ref_date)
        home_logo = get_logo_url(home)
        away_logo = get_logo_url(away)

        # Color coding indicators for clean visual guidance
        verdict_color = "#10b981" if res['predicted'] == "Home Win" else (
            "#dc2626" if res['predicted'] == "Away Win" else "#94a3b8")

        st.markdown(f"""
            <div class="fixture-ribbon">
                <div class="ribbon-team-side home">
                    <span>{home}</span>
                    <img class="ribbon-crest" src="{home_logo}"/>
                </div>
                <div class="ribbon-score-center">{res['home_goals']} – {res['away_goals']}</div>
                <div class="ribbon-team-side away">
                    <img class="ribbon-crest" src="{away_logo}"/>
                    <span>{away}</span>
                </div>
                <div class="ribbon-verdict-badge" style="color: {verdict_color};">● {res['predicted']}</div>
            </div>
        """, unsafe_allow_html=True)

# ─── TAB 2: SIDEBAR CUSTOM SIMULATION ARCHIVE VIEW ───
with tab_custom:
    if sb_home == sb_away:
        st.info("💡 Select two distinct clubs from the left sidebar control panel to parse individual configurations.")
    else:
        # Run prediction for sidebar selections dynamically
        res = predict_match(sb_home, sb_away, sb_date)
        sb_home_logo = get_logo_url(sb_home)
        sb_away_logo = get_logo_url(sb_away)

        st.markdown(f"""
            <div style="background-color: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 30px; text-align: center; margin-bottom: 25px;">
                <div style="text-transform: uppercase; font-size:11px; letter-spacing:0.07em; color:#64748b; font-weight:700; margin-bottom:15px;">Custom Simulation Verdict</div>
                <h2 style="margin:0 0 25px 0; font-weight:800; color:#3b82f6; letter-spacing: 0.05em;">{res['predicted'].upper()}</h2>
                <div style="display:flex; justify-content:center; align-items:center; gap:20px; max-width:900px; margin:0 auto;">
                    <div style="flex:2; display:flex; align-items:center; justify-content:flex-end; gap:18px;">
                        <span style="font-size:26px; font-weight:700; color:#f8fafc;">{sb_home}</span>
                        <img src="{sb_home_logo}" style="width:55px; height:55px; object-fit:contain;"/>
                    </div>
                    <div style="font-size:46px; font-weight:900; background-color:#1e293b; border:1px solid #334155; padding:6px 28px; border-radius:8px; font-family:monospace; color:#ffffff; min-width:120px; text-align:center;">{res['home_goals']} – {res['away_goals']}</div>
                    <div style="flex:2; display:flex; align-items:center; justify-content:flex-start; gap:18px;">
                        <img src="{sb_away_logo}" style="width:55px; height:55px; object-fit:contain;"/>
                        <span style="font-size:26px; font-weight:700; color:#f8fafc;">{sb_away}</span>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        cl, cm, cr = st.columns(3)
        with cl:
            st.markdown(f"""
                <div class="profile-card">
                    <div class="profile-header">🏠 {sb_home} Analytics</div>
                    <p style="color:#94a3b8; font-size:13px; margin-bottom:2px;">Performance Rating:</p>
                    <h3 style="margin-top:0; color:#f8fafc; font-weight:700;">{res['home_rating']} / 10</h3>
                    <p style="color:#94a3b8; font-size:13px; margin-bottom:2px; margin-top:15px;">Form Streak (Recent Match on Left):</p>
                    {res['home_form_html']}
                    <div style="margin-top:18px; font-size:13px; color:#94a3b8; border-top:1px solid #1e293b; padding-top:12px; line-height:1.6;">
                        • Avg Goals Scored: <b style="color:#f8fafc;">{res['home_metrics']['avg_gf']:.2f}</b><br>
                        • Avg Goals Conceded: <b style="color:#f8fafc;">{res['home_metrics']['avg_ga']:.2f}</b><br>
                        • Match Streak Points: <b style="color:#f8fafc;">{res['home_metrics']['points']} pts</b>
                    </div>
                </div>
            """, unsafe_allow_html=True)

        with cm:
            st.markdown(f"""
                <div class="profile-card" style="text-align:center;">
                    <div class="profile-header">📊 Probability Matrix</div>
                    <div style="margin:14px 0;">
                        <p style="color:#64748b; font-size:12px; margin:0;">HOME WIN DISTRIBUTION</p>
                        <h3 style="color:#10b981; margin:2px 0; font-weight:800;">{res['home_prob']}%</h3>
                    </div>
                    <div style="margin:14px 0; border-top:1px solid #1e293b; padding-top:10px;">
                        <p style="color:#64748b; font-size:12px; margin:0;">EQUAL DISTRIBUTION DRAW</p>
                        <h3 style="color:#94a3b8; margin:2px 0; font-weight:800;">{res['draw_prob']}%</h3>
                    </div>
                    <div style="margin:14px 0; border-top:1px solid #1e293b; padding-top:10px;">
                        <p style="color:#64748b; font-size:12px; margin:0;">AWAY WIN DISTRIBUTION</p>
                        <h3 style="color:#dc2626; margin:2px 0; font-weight:800;">{res['away_prob']}%</h3>
                    </div>
                </div>
            """, unsafe_allow_html=True)

        with cr:
            st.markdown(f"""
                <div class="profile-card">
                    <div class="profile-header">✈️ {sb_away} Analytics</div>
                    <p style="color:#94a3b8; font-size:13px; margin-bottom:2px;">Performance Rating:</p>
                    <h3 style="margin-top:0; color:#f8fafc; font-weight:700;">{res['away_rating']} / 10</h3>
                    <p style="color:#94a3b8; font-size:13px; margin-bottom:2px; margin-top:15px;">Form Streak (Recent Match on Left):</p>
                    {res['away_form_html']}
                    <div style="margin-top:18px; font-size:13px; color:#94a3b8; border-top:1px solid #1e293b; padding-top:12px; line-height:1.6;">
                        • Avg Goals Scored: <b style="color:#f8fafc;">{res['away_metrics']['avg_gf']:.2f}</b><br>
                        • Avg Goals Conceded: <b style="color:#f8fafc;">{res['away_metrics']['avg_ga']:.2f}</b><br>
                        • Match Streak Points: <b style="color:#f8fafc;">{res['away_metrics']['points']} pts</b>
                    </div>
                </div>
            """, unsafe_allow_html=True)

# Footer Tracking Frame
st.markdown("<br><hr style='border-color:#1e293b;'>", unsafe_allow_html=True)
st.markdown(
    f"<p style='text-align:center; color:#475569; font-size:11px; letter-spacing:0.04em;'>ACTIVE WORKSPACE ASSET PIPELINE VIA: {model_name.upper()} BACKEND ENGINE</p>",
    unsafe_allow_html=True)
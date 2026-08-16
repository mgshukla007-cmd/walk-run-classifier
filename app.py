"""
Walk/Run Activity Classifier
Loads a frozen Random Forest pipeline (trained exactly per
Walk-Run_Classification.ipynb) and classifies wearable sensor readings
(accelerometer + gyroscope, 3 axes each, plus wrist) as Walking or
Running, then animates a stick figure performing the predicted activity
in a continuously looping, dependency-free CSS/SVG gait cycle.
"""
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Activity Sensor Classifier | Walk / Run",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="collapsed",
)

@st.cache_resource
def load_bundle():
    return joblib.load("walkrun_pipeline.joblib")

B = load_bundle()
MODEL = B["model"]
FEATURE_COLUMNS = B["feature_columns"]
FEATURE_LABELS = B["feature_labels"]
ACTIVITY_LABELS = B["activity_labels"]
NUMERIC_STATS = B["numeric_stats"]
IMPORTANCES = B["feature_importances"]
DEMO_WALK = B["demo_walk"]
DEMO_RUN = B["demo_run"]
METRICS = B["metrics"]
N_ROWS = B["n_rows"]

AXIS_COLS = ["acceleration_x", "acceleration_y", "acceleration_z",
             "gyro_x", "gyro_y", "gyro_z"]

# --------------------------------------------------------------------------
# Styling -- sensor-dashboard / fitness-tracker theme: charcoal base, teal
# for Walking, coral for Running, mono readouts for sensor precision
# --------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

:root {
  --bg-dark: #0e1216;
  --bg: #131a20;
  --panel: #171f26;
  --teal: #2dd4bf;
  --teal-dim: rgba(45,212,191,0.16);
  --coral: #fb7a3c;
  --coral-dim: rgba(251,122,60,0.16);
  --ink: #12161a;
  --paper: #eef1ee;
  --chalk: #e7ebe8;
  --muted: rgba(231,235,232,0.55);
  --line: rgba(231,235,232,0.12);
}

#MainMenu, footer, header {visibility: hidden;}
.stApp {
  background:
    radial-gradient(1000px 500px at 90% -10%, rgba(45,212,191,0.08), transparent),
    radial-gradient(900px 500px at 5% 110%, rgba(251,122,60,0.06), transparent),
    linear-gradient(180deg, var(--bg-dark) 0%, var(--bg) 55%, var(--bg-dark) 100%);
  color: var(--chalk);
  font-family: 'Inter', sans-serif;
}
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1240px;}
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; color: var(--chalk); letter-spacing: -0.01em; }

.dossier-eyebrow {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.72rem; letter-spacing: 0.26em; text-transform: uppercase;
  color: var(--teal);
  border: 1px solid rgba(45,212,191,0.35);
  display: inline-block; padding: 4px 12px; border-radius: 2px; margin-bottom: 14px;
}
.dossier-title { font-size: 2.6rem; font-weight: 700; line-height: 1.08; margin: 0 0 10px 0; }
.dossier-sub { color: rgba(231,235,232,0.72); font-size: 1.0rem; max-width: 680px; line-height: 1.55; }
.dossier-meta {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.76rem; color: rgba(45,212,191,0.85);
  margin-top: 14px; border-top: 1px solid var(--line); padding-top: 12px;
  display: flex; gap: 26px; flex-wrap: wrap;
}

.section-label {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem; letter-spacing: 0.18em;
  text-transform: uppercase; color: var(--teal);
  margin: 6px 0 10px 2px; border-left: 2px solid var(--coral); padding-left: 10px;
}

.stTabs [data-baseweb="tab-list"] { gap: 2px; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.76rem; letter-spacing: 0.04em;
  text-transform: uppercase; color: rgba(231,235,232,0.55); padding: 10px 14px; background: transparent;
}
.stTabs [aria-selected="true"] { color: var(--teal) !important; border-bottom: 2px solid var(--coral) !important; }

.stSlider label, .stSelectbox label, .stRadio label {
  font-family: 'Inter', sans-serif !important; font-size: 0.86rem !important;
  color: rgba(231,235,232,0.85) !important; font-weight: 500;
}
.stSlider [data-baseweb="slider"] > div > div {background: var(--teal) !important;}
div[data-testid="stThumbValue"] {color: var(--teal) !important; font-family: 'IBM Plex Mono', monospace;}

.stButton > button {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; letter-spacing: 0.07em;
  text-transform: uppercase; border-radius: 3px; padding: 0.6rem 1.1rem;
  border: 1px solid var(--teal); transition: all 0.15s ease;
}
.stButton > button[kind="primary"] { background: var(--coral); color: var(--ink); font-weight: 700; border-color: var(--coral); }
.stButton > button[kind="primary"]:hover { background: #fc9161; }
.stButton > button[kind="secondary"] { background: transparent; color: var(--teal); }
.stButton > button[kind="secondary"]:hover { background: rgba(45,212,191,0.1); }

.report-card {
  background: var(--panel); border: 1px solid var(--line); border-radius: 6px;
  padding: 8px 8px 20px 8px; position: relative; overflow: hidden;
}
.stage {
  background: linear-gradient(180deg, rgba(255,255,255,0.02), transparent 40%);
  border-radius: 4px; height: 260px; position: relative; overflow: hidden;
  display: flex; align-items: flex-end; justify-content: center;
}
.track {
  position: absolute; bottom: 34px; left: 0; right: 0; height: 2px;
  background: repeating-linear-gradient(90deg, rgba(231,235,232,0.25) 0 16px, transparent 16px 30px);
}
.track.run-track { animation: trackmove 0.5s linear infinite; }
.track.walk-track { animation: trackmove 1.1s linear infinite; }
@keyframes trackmove { from {background-position: 0 0;} to {background-position: -46px 0;} }

.result-banner { display: flex; align-items: center; justify-content: space-between; padding: 14px 20px 4px 20px; }
.result-label { font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; letter-spacing: 0.2em; text-transform: uppercase; color: var(--muted); }
.result-activity { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 1.7rem; }
.result-activity.is-walk { color: var(--teal); }
.result-activity.is-run { color: var(--coral); }
.result-conf { font-family: 'IBM Plex Mono', monospace; font-size: 0.82rem; color: var(--muted); text-align: right; }

.placeholder-card {
  background: rgba(23,31,38,0.6); border: 1px dashed rgba(45,212,191,0.35); border-radius: 6px;
  padding: 60px 30px; text-align: center; color: rgba(231,235,232,0.55); font-size: 0.92rem; line-height: 1.6;
}

.dossier-footer {
  margin-top: 48px; padding-top: 18px; border-top: 1px solid var(--line);
  font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem; color: rgba(231,235,232,0.45); line-height: 1.7;
}

/* ---------------- Gait figure ---------------- */
.figure-svg line { stroke-linecap: round; }
.gait .torso, .gait .head { transform-box: fill-box; transform-origin: 50% 100%; }
.gait .pivot { transform-box: fill-box; transform-origin: 0px 0px; }
.gait .body-bounce { transform-box: fill-box; transform-origin: 50% 100%; }

/* Walking cycle: gentle, slower cadence */
.gait.walk .body-bounce { animation: walkBounce 1.1s ease-in-out infinite; }
.gait.walk .torso { animation: walkLean 1.1s ease-in-out infinite; }
.gait.walk .thigh-l { animation: walkThighL 1.1s ease-in-out infinite; }
.gait.walk .thigh-r { animation: walkThighR 1.1s ease-in-out infinite; }
.gait.walk .shin-l { animation: walkShinL 1.1s ease-in-out infinite; }
.gait.walk .shin-r { animation: walkShinR 1.1s ease-in-out infinite; }
.gait.walk .arm-l { animation: walkArmL 1.1s ease-in-out infinite; }
.gait.walk .arm-r { animation: walkArmR 1.1s ease-in-out infinite; }

@keyframes walkBounce { 0%,100%{transform:translateY(0);} 25%{transform:translateY(-3px);} 50%{transform:translateY(0);} 75%{transform:translateY(-3px);} }
@keyframes walkLean { 0%,100%{transform:rotate(0deg);} 50%{transform:rotate(0deg);} }
@keyframes walkThighL { 0%{transform:rotate(-22deg);} 50%{transform:rotate(22deg);} 100%{transform:rotate(-22deg);} }
@keyframes walkThighR { 0%{transform:rotate(22deg);} 50%{transform:rotate(-22deg);} 100%{transform:rotate(22deg);} }
@keyframes walkShinL { 0%{transform:rotate(6deg);} 30%{transform:rotate(20deg);} 60%{transform:rotate(-4deg);} 100%{transform:rotate(6deg);} }
@keyframes walkShinR { 0%{transform:rotate(-4deg);} 30%{transform:rotate(6deg);} 80%{transform:rotate(20deg);} 100%{transform:rotate(-4deg);} }
@keyframes walkArmL { 0%{transform:rotate(18deg);} 50%{transform:rotate(-18deg);} 100%{transform:rotate(18deg);} }
@keyframes walkArmR { 0%{transform:rotate(-18deg);} 50%{transform:rotate(18deg);} 100%{transform:rotate(-18deg);} }

/* Running cycle: faster cadence, larger amplitude, forward lean, bigger bounce */
.gait.run .body-bounce { animation: runBounce 0.5s ease-in-out infinite; }
.gait.run .torso { animation: runLean 0.5s ease-in-out infinite; }
.gait.run .thigh-l { animation: runThighL 0.5s ease-in-out infinite; }
.gait.run .thigh-r { animation: runThighR 0.5s ease-in-out infinite; }
.gait.run .shin-l { animation: runShinL 0.5s ease-in-out infinite; }
.gait.run .shin-r { animation: runShinR 0.5s ease-in-out infinite; }
.gait.run .arm-l { animation: runArmL 0.5s ease-in-out infinite; }
.gait.run .arm-r { animation: runArmR 0.5s ease-in-out infinite; }

@keyframes runBounce { 0%,100%{transform:translateY(0);} 25%{transform:translateY(-9px);} 50%{transform:translateY(-1px);} 75%{transform:translateY(-9px);} }
@keyframes runLean { 0%,100%{transform:rotate(8deg);} 50%{transform:rotate(8deg);} }
@keyframes runThighL { 0%{transform:rotate(-48deg);} 50%{transform:rotate(48deg);} 100%{transform:rotate(-48deg);} }
@keyframes runThighR { 0%{transform:rotate(48deg);} 50%{transform:rotate(-48deg);} 100%{transform:rotate(48deg);} }
@keyframes runShinL { 0%{transform:rotate(45deg);} 25%{transform:rotate(70deg);} 60%{transform:rotate(-10deg);} 100%{transform:rotate(45deg);} }
@keyframes runShinR { 0%{transform:rotate(-10deg);} 25%{transform:rotate(45deg);} 75%{transform:rotate(70deg);} 100%{transform:rotate(-10deg);} }
@keyframes runArmL { 0%{transform:rotate(40deg);} 50%{transform:rotate(-40deg);} 100%{transform:rotate(40deg);} }
@keyframes runArmR { 0%{transform:rotate(-40deg);} 50%{transform:rotate(40deg);} 100%{transform:rotate(-40deg);} }
</style>
""", unsafe_allow_html=True)


def gait_figure_svg(mode: str) -> str:
    """mode: 'walk' or 'run'. Returns an inline, dependency-free SVG stick
    figure whose limbs are animated by pure CSS keyframes -- an
    infinitely looping gait cycle with zero image/GIF payload."""
    color = "#2dd4bf" if mode == "walk" else "#fb7a3c"
    return f"""
    <svg class="figure-svg" width="140" height="200" viewBox="0 0 140 200" xmlns="http://www.w3.org/2000/svg">
      <g class="gait {mode}">
        <g class="body-bounce" transform="translate(70,40)">
          <g class="pivot torso" transform="translate(0,0)">
            <line class="torso" x1="0" y1="0" x2="0" y2="45" stroke="{color}" stroke-width="6"/>
            <circle class="head" cx="0" cy="-16" r="13" fill="{color}"/>
          </g>
          <!-- Left leg: hip at (0,45) -->
          <g class="pivot" transform="translate(0,45)">
            <g class="pivot thigh-l">
              <line x1="0" y1="0" x2="0" y2="34" stroke="{color}" stroke-width="6"/>
              <g class="pivot" transform="translate(0,34)">
                <g class="pivot shin-l">
                  <line x1="0" y1="0" x2="0" y2="32" stroke="{color}" stroke-width="5"/>
                </g>
              </g>
            </g>
          </g>
          <!-- Right leg -->
          <g class="pivot" transform="translate(0,45)">
            <g class="pivot thigh-r">
              <line x1="0" y1="0" x2="0" y2="34" stroke="{color}" stroke-width="6" opacity="0.75"/>
              <g class="pivot" transform="translate(0,34)">
                <g class="pivot shin-r">
                  <line x1="0" y1="0" x2="0" y2="32" stroke="{color}" stroke-width="5" opacity="0.75"/>
                </g>
              </g>
            </g>
          </g>
          <!-- Left arm: shoulder at (0,6) -->
          <g class="pivot" transform="translate(0,6)">
            <g class="pivot arm-l">
              <line x1="0" y1="0" x2="0" y2="28" stroke="{color}" stroke-width="4.5" opacity="0.75"/>
            </g>
          </g>
          <!-- Right arm -->
          <g class="pivot" transform="translate(0,6)">
            <g class="pivot arm-r">
              <line x1="0" y1="0" x2="0" y2="28" stroke="{color}" stroke-width="4.5"/>
            </g>
          </g>
        </g>
      </g>
    </svg>
    """

# --------------------------------------------------------------------------
# Session state -- form seeds with a real, confidently-classified Running
# sample so the demo is lively and the figure animates immediately.
# --------------------------------------------------------------------------
def seed_from(record):
    st.session_state["wrist_select"] = "Right" if record["wrist"] == 1 else "Left"
    for col in AXIS_COLS:
        st.session_state[col] = float(record[col])

if "seeded" not in st.session_state:
    seed_from(DEMO_RUN)
    st.session_state["seeded"] = True
if "result" not in st.session_state:
    st.session_state["result"] = None

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown(f"""
<div class="dossier-eyebrow">Wearable Sensor Analytics &middot; Real-Time Classification</div>
<div class="dossier-title">Walk / Run Activity Classifier</div>
<div class="dossier-sub">
Classify a single wearable-sensor reading (3-axis accelerometer, 3-axis gyroscope,
wrist position) as Walking or Running, trained on {N_ROWS:,} labeled sensor
samples from a fitness-tracker dataset.
</div>
<div class="dossier-meta">
  <span>MODEL&nbsp; Random Forest (100 trees)</span>
  <span>TEST ACCURACY&nbsp; {METRICS['accuracy']*100:.2f}%</span>
  <span>TEST SAMPLES&nbsp; {METRICS['n_test']:,}</span>
</div>
""", unsafe_allow_html=True)

st.write("")
st.write("")

left, right = st.columns([1.05, 1], gap="large")

# --------------------------------------------------------------------------
# LEFT -- sensor input form
# --------------------------------------------------------------------------
with left:
    st.markdown('<div class="section-label">Sensor Reading</div>', unsafe_allow_html=True)

    bcol1, bcol2, bcol3 = st.columns([1, 1, 1.3])
    with bcol1:
        if st.button("\u21bb  Walk sample", use_container_width=True, type="secondary", key="demo_walk_btn"):
            seed_from(DEMO_WALK)
            st.session_state["result"] = None
    with bcol2:
        if st.button("\u21bb  Run sample", use_container_width=True, type="secondary", key="demo_run_btn"):
            seed_from(DEMO_RUN)
            st.session_state["result"] = None
    with bcol3:
        predict_clicked = st.button("\u25b6  Classify Activity", use_container_width=True,
                                     type="primary", key="predict_btn")

    tab1, tab2, tab3 = st.tabs(["Accelerometer", "Gyroscope", "Device"])

    with tab1:
        for col in ["acceleration_x", "acceleration_y", "acceleration_z"]:
            stats = NUMERIC_STATS[col]
            st.slider(FEATURE_LABELS[col], float(np.floor(stats["min"])), float(np.ceil(stats["max"])),
                       step=0.01, key=col)
    with tab2:
        for col in ["gyro_x", "gyro_y", "gyro_z"]:
            stats = NUMERIC_STATS[col]
            st.slider(FEATURE_LABELS[col], float(np.floor(stats["min"])), float(np.ceil(stats["max"])),
                       step=0.01, key=col)
    with tab3:
        st.selectbox("Wrist Worn On", ["Left", "Right"], key="wrist_select")
        st.caption("Which wrist the device is worn on \u2014 a minor signal (under 2% of the "
                    "model's decision weight) since accelerometer/gyroscope patterns dominate.")

# --------------------------------------------------------------------------
# Predict
# --------------------------------------------------------------------------
def current_row_dict():
    d = {col: float(st.session_state[col]) for col in AXIS_COLS}
    d["wrist"] = 1.0 if st.session_state["wrist_select"] == "Right" else 0.0
    return d

if predict_clicked:
    row = current_row_dict()
    X_row = pd.DataFrame([row])[FEATURE_COLUMNS]
    pred = int(MODEL.predict(X_row)[0])
    proba = MODEL.predict_proba(X_row)[0]
    st.session_state["result"] = {"pred": pred, "p_walk": float(proba[0]), "p_run": float(proba[1])}

# --------------------------------------------------------------------------
# RIGHT -- animated figure + result
# --------------------------------------------------------------------------
with right:
    st.markdown('<div class="section-label">Classification Result</div>', unsafe_allow_html=True)

    if st.session_state["result"] is None:
        st.markdown("""
        <div class="placeholder-card">
          No reading classified yet.<br><br>
          The sensor panel is pre-filled with a real running sample.
          Click <strong>Classify Activity</strong> to see the figure move.
        </div>
        """, unsafe_allow_html=True)
    else:
        r = st.session_state["result"]
        mode = "run" if r["pred"] == 1 else "walk"
        activity_name = ACTIVITY_LABELS[r["pred"]]
        confidence = r["p_run"] if r["pred"] == 1 else r["p_walk"]
        css_class = "is-run" if mode == "run" else "is-walk"

        svg = gait_figure_svg(mode)
        st.markdown(f"""
        <div class="report-card">
          <div class="result-banner">
            <div>
              <div class="result-label">Predicted Activity</div>
              <div class="result-activity {css_class}">{activity_name}</div>
            </div>
            <div class="result-conf">
              Confidence<br><strong style="font-size:1.05rem;color:#e7ebe8;">{confidence*100:.1f}%</strong>
            </div>
          </div>
          <div class="stage">
            {svg}
            <div class="track {mode}-track"></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        top_imp = sorted(IMPORTANCES.items(), key=lambda x: -x[1])
        labels = [FEATURE_LABELS[k] for k, _ in top_imp]
        values = [v * 100 for _, v in top_imp]

        fig = go.Figure(go.Bar(
            x=values[::-1], y=labels[::-1], orientation="h",
            marker=dict(color="#2dd4bf", line=dict(color="#fb7a3c", width=1)),
            text=[f"{v:.1f}%" for v in values[::-1]], textposition="outside",
            textfont=dict(color="rgba(231,235,232,0.85)", family="IBM Plex Mono"),
        ))
        fig.update_layout(
            title=dict(text="What Drives This Classification", font=dict(size=13, color="rgba(231,235,232,0.75)",
                                                                           family="Inter"), x=0),
            xaxis=dict(title="Relative importance (%)", showgrid=False,
                       tickfont=dict(size=10, color="rgba(231,235,232,0.5)"),
                       title_font=dict(size=10, color="rgba(231,235,232,0.5)")),
            yaxis=dict(tickfont=dict(size=11, color="rgba(231,235,232,0.85)", family="Inter")),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=40, t=40, b=30), height=280,
            font=dict(family="Inter"),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# --------------------------------------------------------------------------
# Footer
# --------------------------------------------------------------------------
st.markdown(f"""
<div class="dossier-footer">
METHODOLOGY &mdash; 7 features (wrist position + 3-axis accelerometer + 3-axis gyroscope) after
dropping identifier columns (date, time, username \u2014 the latter had a single constant value
across all 88,588 records). Four models were compared: Logistic Regression (86.39%),
Decision Tree (98.60%), Random Forest (99.14%, selected), and K-Nearest Neighbors (99.13%).
GridSearchCV confirmed the default Random Forest configuration (100 trees, unlimited depth,
min_samples_split=2) was already near-optimal. The gait figure is a pure CSS/SVG animation,
not an image or video file, so it loops indefinitely at effectively zero extra page weight.
Full analysis in the accompanying notebook.
</div>
""", unsafe_allow_html=True)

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
/* Limb motion is driven by native SVG <animateTransform> (SMIL) elements
   generated in gait_figure_svg(), not CSS -- SMIL rotates a group around
   an explicit local pivot, avoiding CSS transform-origin/fill-box
   ambiguity across nested joints. No CSS keyframes needed here. */
.figure-svg { display: block; }
</style>
""", unsafe_allow_html=True)


def _flatten_html(html: str) -> str:
    """Strip leading whitespace from every line before handing HTML to
    st.markdown. Streamlit's Markdown parser treats 4+ leading spaces as
    an indented code block, which can make nested, indented HTML render
    as literal visible text instead of being parsed as markup -- this
    guarantees that never happens regardless of how the f-string is
    indented in the source for readability."""
    return "\n".join(line.strip() for line in html.strip("\n").split("\n"))


def _anim(attr_name, values, dur, key_times=None):
    kt = f' keyTimes="{key_times}"' if key_times else ""
    return (f'<animateTransform attributeName="transform" attributeType="XML" '
            f'type="{attr_name}" values="{values}"{kt} dur="{dur}s" repeatCount="indefinite"/>')


def gait_figure_svg(mode: str) -> str:
    """mode: 'walk' or 'run'. Returns an inline, dependency-free SVG stick
    figure whose limbs are animated with native SVG <animateTransform>
    (SMIL) rather than CSS transform-origin tricks -- SMIL rotates a
    group around an explicit pivot given directly in that group's own
    local coordinate space, so it composes correctly through nested
    joints (hip -> knee, shoulder) with no browser cross-compatibility
    ambiguity. The whole gait cycle loops indefinitely at zero image/GIF
    payload -- it's pure vector markup, a few KB of text."""
    color = "#2dd4bf" if mode == "walk" else "#fb7a3c"
    is_run = mode == "run"
    dur = "0.5" if is_run else "1.1"

    thigh_l = "-48;48;-48" if is_run else "-22;22;-22"
    thigh_r = "48;-48;48" if is_run else "22;-22;22"
    shin_l = _anim("rotate", "45;70;-10;45" if is_run else "6;20;-4;6", dur,
                    "0;0.25;0.6;1" if is_run else "0;0.3;0.6;1")
    shin_r = _anim("rotate", "-10;45;70;-10" if is_run else "-4;6;20;-4", dur,
                    "0;0.25;0.75;1" if is_run else "0;0.3;0.8;1")
    arm_l = "40;-40;40" if is_run else "18;-18;18"
    arm_r = "-40;40;-40" if is_run else "-18;18;-18"
    bounce = _anim("translate", "0,0;0,-9;0,-1;0,-9;0,0" if is_run else "0,0;0,-3;0,0;0,-3;0,0",
                    dur, "0;0.25;0.5;0.75;1")
    torso_lean = 'transform="rotate(8)"' if is_run else ""

    svg = f'''
    <svg class="figure-svg" width="140" height="200" viewBox="0 0 140 200" xmlns="http://www.w3.org/2000/svg">
      <g transform="translate(70,40)">
        <g>
          {bounce}
          <g {torso_lean}>
            <line x1="0" y1="0" x2="0" y2="45" stroke="{color}" stroke-width="6" stroke-linecap="round"/>
            <circle cx="0" cy="-16" r="13" fill="{color}"/>
          </g>
          <g transform="translate(0,45)">
            <g>
              {_anim("rotate", thigh_l, dur)}
              <line x1="0" y1="0" x2="0" y2="34" stroke="{color}" stroke-width="6" stroke-linecap="round"/>
              <g transform="translate(0,34)">
                <g>
                  {shin_l}
                  <line x1="0" y1="0" x2="0" y2="32" stroke="{color}" stroke-width="5" stroke-linecap="round"/>
                </g>
              </g>
            </g>
          </g>
          <g transform="translate(0,45)">
            <g>
              {_anim("rotate", thigh_r, dur)}
              <line x1="0" y1="0" x2="0" y2="34" stroke="{color}" stroke-width="6" stroke-linecap="round" opacity="0.75"/>
              <g transform="translate(0,34)">
                <g>
                  {shin_r}
                  <line x1="0" y1="0" x2="0" y2="32" stroke="{color}" stroke-width="5" stroke-linecap="round" opacity="0.75"/>
                </g>
              </g>
            </g>
          </g>
          <g transform="translate(0,6)">
            <g>
              {_anim("rotate", arm_l, dur)}
              <line x1="0" y1="0" x2="0" y2="28" stroke="{color}" stroke-width="4.5" stroke-linecap="round" opacity="0.75"/>
            </g>
          </g>
          <g transform="translate(0,6)">
            <g>
              {_anim("rotate", arm_r, dur)}
              <line x1="0" y1="0" x2="0" y2="28" stroke="{color}" stroke-width="4.5" stroke-linecap="round"/>
            </g>
          </g>
        </g>
      </g>
    </svg>
    '''
    return _flatten_html(svg)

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
st.markdown(_flatten_html(f"""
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
"""), unsafe_allow_html=True)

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
        st.markdown(_flatten_html("""
        <div class="placeholder-card">
          No reading classified yet.<br><br>
          The sensor panel is pre-filled with a real running sample.
          Click <strong>Classify Activity</strong> to see the figure move.
        </div>
        """), unsafe_allow_html=True)
    else:
        r = st.session_state["result"]
        mode = "run" if r["pred"] == 1 else "walk"
        activity_name = ACTIVITY_LABELS[r["pred"]]
        confidence = r["p_run"] if r["pred"] == 1 else r["p_walk"]
        css_class = "is-run" if mode == "run" else "is-walk"

        svg = gait_figure_svg(mode)
        st.markdown(_flatten_html(f"""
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
        """), unsafe_allow_html=True)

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
st.markdown(_flatten_html(f"""
<div class="dossier-footer">
METHODOLOGY &mdash; 7 features (wrist position + 3-axis accelerometer + 3-axis gyroscope) after
dropping identifier columns (date, time, username \u2014 the latter had a single constant value
across all 88,588 records). Four models were compared: Logistic Regression (86.39%),
Decision Tree (98.60%), Random Forest (99.14%, selected), and K-Nearest Neighbors (99.13%).
GridSearchCV confirmed the default Random Forest configuration (100 trees, unlimited depth,
min_samples_split=2) was already near-optimal. The gait figure is a pure inline SVG animation
(native SMIL, no CSS keyframes, no image or video file), so it loops indefinitely at
effectively zero extra page weight. Demo sensor readings were chosen to be robust: each
correctly classifies its activity regardless of which wrist is selected, since wrist position
is a legitimate but minor signal (under 2% importance) and should never flip a prediction on
its own for a clean demo reading. Full analysis in the accompanying notebook.
</div>
"""), unsafe_allow_html=True)

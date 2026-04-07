import streamlit as st
import joblib
import numpy as np

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CGPA → Package Predictor",
    page_icon="🎓",
    layout="centered",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Global Reset ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0a0a0f;
    color: #e8e8f0;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding-top: 2rem;
    max-width: 680px;
}

/* ── Animated gradient background ── */
body::before {
    content: '';
    position: fixed;
    inset: 0;
    background:
        radial-gradient(ellipse 60% 50% at 20% 10%, rgba(99,102,241,0.18) 0%, transparent 60%),
        radial-gradient(ellipse 50% 40% at 80% 85%, rgba(236,72,153,0.14) 0%, transparent 55%),
        radial-gradient(ellipse 70% 60% at 50% 50%, rgba(16,185,129,0.06) 0%, transparent 70%);
    pointer-events: none;
    z-index: -1;
    animation: bgPulse 8s ease-in-out infinite alternate;
}
@keyframes bgPulse {
    from { opacity: 0.7; }
    to   { opacity: 1.0; }
}

/* ── Hero Section ── */
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.35);
    border-radius: 999px;
    padding: 4px 14px;
    font-size: 0.72rem;
    font-weight: 500;
    color: #a5b4fc;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 1.2rem;
}

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2rem, 5vw, 3.2rem);
    font-weight: 800;
    line-height: 1.1;
    margin: 0 0 0.6rem 0;
    background: linear-gradient(135deg, #e8e8f0 30%, #a5b4fc 70%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-sub {
    font-size: 0.97rem;
    color: #7c7c9a;
    margin-bottom: 2.4rem;
    font-weight: 300;
    line-height: 1.6;
}

/* ── Card ── */
.card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 20px;
    padding: 2rem 2rem 1.6rem 2rem;
    backdrop-filter: blur(12px);
    margin-bottom: 1.4rem;
    box-shadow: 0 4px 40px rgba(0,0,0,0.35);
}

/* ── CGPA Slider Label ── */
.input-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #7c7c9a;
    margin-bottom: 0.4rem;
}

/* ── Number Input ── */
div[data-testid="stNumberInput"] input {
    background: rgba(255,255,255,0.06) !important;
    border: 1.5px solid rgba(255,255,255,0.12) !important;
    border-radius: 12px !important;
    color: #e8e8f0 !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 2rem !important;
    font-weight: 700 !important;
    text-align: center !important;
    padding: 0.9rem !important;
    transition: border-color 0.2s, box-shadow 0.2s;
}
div[data-testid="stNumberInput"] input:focus {
    border-color: rgba(99,102,241,0.6) !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.15) !important;
    outline: none !important;
}

/* ── Slider ── */
div[data-testid="stSlider"] > div > div > div > div {
    background: linear-gradient(90deg, #6366f1, #f472b6) !important;
}
div[data-testid="stSlider"] [role="slider"] {
    background: #fff !important;
    border: 2px solid #6366f1 !important;
    box-shadow: 0 0 10px rgba(99,102,241,0.5) !important;
}

/* ── Predict Button ── */
div[data-testid="stButton"] > button {
    width: 100%;
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #f472b6 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 0.9rem 2rem !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.04em !important;
    cursor: pointer !important;
    transition: opacity 0.2s, transform 0.15s, box-shadow 0.2s !important;
    box-shadow: 0 4px 24px rgba(99,102,241,0.4) !important;
    margin-top: 0.4rem !important;
}
div[data-testid="stButton"] > button:hover {
    opacity: 0.9 !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px rgba(99,102,241,0.55) !important;
}
div[data-testid="stButton"] > button:active {
    transform: translateY(0px) !important;
}

/* ── Result Box ── */
.result-card {
    background: linear-gradient(135deg, rgba(99,102,241,0.12), rgba(244,114,182,0.10));
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 18px;
    padding: 1.8rem;
    text-align: center;
    animation: fadeSlideUp 0.5s cubic-bezier(0.22,1,0.36,1);
}
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0);    }
}
.result-label {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #7c7c9a;
    margin-bottom: 0.5rem;
}
.result-value {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.4rem, 6vw, 3.8rem);
    font-weight: 800;
    background: linear-gradient(135deg, #a5b4fc, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1;
    margin-bottom: 0.4rem;
}
.result-sub {
    font-size: 0.85rem;
    color: #7c7c9a;
}

/* ── Tier Pill ── */
.tier-pill {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 0.8rem;
}

/* ── Stats Row ── */
.stats-row {
    display: flex;
    gap: 1rem;
    margin-bottom: 1.4rem;
}
.stat-box {
    flex: 1;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 1rem;
    text-align: center;
}
.stat-num {
    font-family: 'Syne', sans-serif;
    font-size: 1.5rem;
    font-weight: 800;
    color: #a5b4fc;
}
.stat-desc {
    font-size: 0.72rem;
    color: #55556a;
    margin-top: 2px;
    font-weight: 500;
}

/* ── Range Table ── */
.range-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
}
.range-table th {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #55556a;
    padding: 0.5rem 0.8rem;
    text-align: left;
    border-bottom: 1px solid rgba(255,255,255,0.07);
}
.range-table td {
    padding: 0.55rem 0.8rem;
    color: #b0b0c8;
    border-bottom: 1px solid rgba(255,255,255,0.04);
}
.range-table tr:last-child td { border-bottom: none; }
.dot {
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    margin-right: 6px;
    vertical-align: middle;
}

/* ── Divider ── */
hr.custom {
    border: none;
    border-top: 1px solid rgba(255,255,255,0.07);
    margin: 1.4rem 0;
}
</style>
""", unsafe_allow_html=True)

# ─── Load Model ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("regression_model.joblib")

model = load_model()

# ─── Hero ────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-badge">✦ ML-Powered Prediction</div>', unsafe_allow_html=True)
st.markdown('<h1 class="hero-title">CGPA → Package<br>Predictor</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-sub">Enter your academic CGPA and get an instant prediction of your expected placement package, powered by a trained regression model.</p>', unsafe_allow_html=True)

# ─── Stats Row ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="stats-row">
    <div class="stat-box">
        <div class="stat-num">10.0</div>
        <div class="stat-desc">Max CGPA Scale</div>
    </div>
    <div class="stat-box">
        <div class="stat-num">LPA</div>
        <div class="stat-desc">Output in ₹ LPA</div>
    </div>
    <div class="stat-box">
        <div class="stat-num">ML</div>
        <div class="stat-desc">Regression Model</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Input Card ──────────────────────────────────────────────────────────────
st.markdown('<div class="card">', unsafe_allow_html=True)

st.markdown('<div class="input-label">Your CGPA</div>', unsafe_allow_html=True)

cgpa = st.number_input(
    label="CGPA",
    min_value=0.0,
    max_value=10.0,
    value=7.5,
    step=0.1,
    format="%.1f",
    label_visibility="collapsed",
)

st.slider(
    "CGPA Slider",
    min_value=0.0,
    max_value=10.0,
    value=cgpa,
    step=0.1,
    format="%.1f",
    label_visibility="collapsed",
    key="cgpa_slider",
    disabled=True,
)

# Tier badge logic
def get_tier(c):
    if c >= 9.0:   return ("🏆 Exceptional", "#10b981", "rgba(16,185,129,0.15)")
    elif c >= 8.0: return ("⭐ Outstanding", "#6366f1", "rgba(99,102,241,0.15)")
    elif c >= 7.0: return ("✅ Good Standing", "#f59e0b", "rgba(245,158,11,0.15)")
    elif c >= 6.0: return ("📘 Average", "#64748b", "rgba(100,116,139,0.15)")
    else:          return ("⚠️ Needs Improvement", "#ef4444", "rgba(239,68,68,0.15)")

tier_label, tier_color, tier_bg = get_tier(cgpa)
st.markdown(
    f'<div style="text-align:center;margin: 0.6rem 0 1rem 0;">'
    f'<span class="tier-pill" style="background:{tier_bg};color:{tier_color};border:1px solid {tier_color}33;">'
    f'{tier_label}</span></div>',
    unsafe_allow_html=True
)

predict_clicked = st.button("⚡ Predict My Package", use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)

# ─── Prediction ──────────────────────────────────────────────────────────────
if predict_clicked:
    with st.spinner("Running prediction..."):
        input_data = np.array([[cgpa]])
        prediction = model.predict(input_data)
        predicted_package = float(prediction[0][0]) if np.ndim(prediction[0]) > 0 else float(prediction[0])

    st.markdown(f"""
    <div class="result-card">
        <div class="result-label">Predicted Package</div>
        <div class="result-value">₹ {predicted_package:.2f}</div>
        <div class="result-sub">Lakhs Per Annum (LPA) &nbsp;·&nbsp; Based on CGPA {cgpa:.1f}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr class='custom'>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("📈 CGPA Input", f"{cgpa:.1f} / 10.0")
    with col2:
        st.metric("💼 Package", f"₹ {predicted_package:.2f} LPA")

# ─── Reference Table ─────────────────────────────────────────────────────────
with st.expander("📊 CGPA to Package Benchmarks"):
    st.markdown("""
    <table class="range-table">
        <tr>
            <th>CGPA Range</th>
            <th>Tier</th>
            <th>Typical Package</th>
        </tr>
        <tr>
            <td><span class="dot" style="background:#10b981"></span>9.0 – 10.0</td>
            <td>Exceptional</td>
            <td>20 – 40+ LPA</td>
        </tr>
        <tr>
            <td><span class="dot" style="background:#6366f1"></span>8.0 – 8.9</td>
            <td>Outstanding</td>
            <td>12 – 22 LPA</td>
        </tr>
        <tr>
            <td><span class="dot" style="background:#f59e0b"></span>7.0 – 7.9</td>
            <td>Good Standing</td>
            <td>6 – 14 LPA</td>
        </tr>
        <tr>
            <td><span class="dot" style="background:#64748b"></span>6.0 – 6.9</td>
            <td>Average</td>
            <td>3 – 7 LPA</td>
        </tr>
        <tr>
            <td><span class="dot" style="background:#ef4444"></span>Below 6.0</td>
            <td>Needs Improvement</td>
            <td>2 – 4 LPA</td>
        </tr>
    </table>
    <p style="font-size:0.72rem;color:#55556a;margin-top:1rem;">
    ⚠️ Values are indicative benchmarks. Actual packages depend on domain, college, skills, and interview performance.
    </p>
    """, unsafe_allow_html=True)

# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;margin-top:2.5rem;padding-top:1.2rem;
            border-top:1px solid rgba(255,255,255,0.06);">
    <span style="font-size:0.75rem;color:#383850;font-weight:500;">
        Built with Streamlit · ML Regression Model · 2024
    </span>
</div>
""", unsafe_allow_html=True)
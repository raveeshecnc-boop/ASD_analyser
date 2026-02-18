# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import numpy as np
import sqlite3

# Page configuration
st.set_page_config(
    page_title="ASD Patient Care Dashboard",
    page_icon=":brain:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2c3e50;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .info-box {
        padding: 1.5rem;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'user_type' not in st.session_state:
    st.session_state.user_type = None
if 'username' not in st.session_state:
    st.session_state.username = None
if 'alert_active' not in st.session_state:
    st.session_state.alert_active = False
if 'last_seen_note_id' not in st.session_state:
    st.session_state.last_seen_note_id = 0
if 'last_seen_log_id' not in st.session_state:
    st.session_state.last_seen_log_id = 0

# Simple local storage for clinical notes
def get_db():
    return sqlite3.connect("asd_dashboard.db", check_same_thread=False)

def create_tables():
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS clinical_notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            author TEXT,
            note TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            active INTEGER,
            updated_at TEXT,
            sender TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS daily_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            author TEXT,
            temperature REAL,
            mood TEXT,
            behaviors TEXT,
            note TEXT,
            read_by_doctor INTEGER DEFAULT 0
        )
    """)
    cur.execute("""
        INSERT OR IGNORE INTO alerts (id, active, updated_at, sender)
        VALUES (1, 0, '', '')
    """)
    conn.commit()
    conn.close()

def add_clinical_note(note, author):
    conn = get_db()
    conn.execute(
        "INSERT INTO clinical_notes (created_at, author, note) VALUES (?, ?, ?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M"), author, note)
    )
    conn.commit()
    conn.close()

def load_clinical_notes(limit=10):
    conn = get_db()
    df = pd.read_sql(
        "SELECT * FROM clinical_notes ORDER BY id DESC LIMIT ?",
        conn,
        params=(limit,)
    )
    conn.close()
    return df

def add_daily_log(author, temperature, mood, behaviors, note):
    conn = get_db()
    conn.execute(
        "INSERT INTO daily_logs (created_at, author, temperature, mood, behaviors, note, read_by_doctor) "
        "VALUES (?, ?, ?, ?, ?, ?, 0)",
        (
            datetime.now().strftime("%Y-%m-%d %H:%M"),
            author,
            float(temperature),
            mood,
            ", ".join(behaviors) if behaviors else "",
            note
        )
    )
    conn.commit()
    conn.close()

def load_daily_logs(limit=10):
    conn = get_db()
    df = pd.read_sql(
        "SELECT * FROM daily_logs ORDER BY id DESC LIMIT ?",
        conn,
        params=(limit,)
    )
    conn.close()
    return df

def get_alert_status():
    conn = get_db()
    row = conn.execute(
        "SELECT active, updated_at, sender FROM alerts WHERE id = 1"
    ).fetchone()
    conn.close()
    if not row:
        return (0, "", "")
    return row

def set_alert_status(active, sender):
    conn = get_db()
    conn.execute(
        "UPDATE alerts SET active = ?, updated_at = ?, sender = ? WHERE id = 1",
        (1 if active else 0, datetime.now().strftime("%Y-%m-%d %H:%M"), sender)
    )
    conn.commit()
    conn.close()

create_tables()

# Model parameters (from paper formulas; adjust if needed)
MODEL_PARAMS = {
    "mu_T": 22.0,
    "A": 4.0,
    "P": 30.0,
    "sigma_d": 1.2,
    "T_opt": 22.0,
    "h_eps": 0.6,
    "a_eps": 0.6,
    "f_eps": 0.5,
    "s_eps": 0.4,
    "beta0": -0.6,
    "beta1": 0.22,
    "beta2": 0.18,
    "comfort_delta": 2.0,
    "risk_w1": 0.6,
    "risk_w2": 0.3,
    "risk_w3": 0.1
}

def temperature_time_series(days, mu_T, A, P, sigma_d):
    # T_t = mu_T + A sin(2π t / P) + sigma_d ε_t
    t = np.arange(days)
    eps = np.random.randn(days)
    return mu_T + A * np.sin(2 * np.pi * t / P) + sigma_d * eps

def delta_T(T, T_opt):
    # ΔT = T - T_opt
    return T - T_opt

def happiness_score(delta):
    # H_t = 8 - 0.4|ΔT_t| - 0.02(ΔT_t)^2 + ε_H
    raw = 8 - 0.4 * np.abs(delta) - 0.02 * (delta ** 2) + np.random.randn(len(delta)) * MODEL_PARAMS["h_eps"]
    return np.clip(raw, 1, 10)

def anxiety_score(delta):
    # A_t = 3 + 0.35|ΔT_t| + 0.015(ΔT_t)^2 + ε_A
    raw = 3 + 0.35 * np.abs(delta) + 0.015 * (delta ** 2) + np.random.randn(len(delta)) * MODEL_PARAMS["a_eps"]
    return np.clip(raw, 1, 10)

def focus_score(delta):
    # F_t = 7 - 0.25|ΔT_t| + ε_F
    raw = 7 - 0.25 * np.abs(delta) + np.random.randn(len(delta)) * MODEL_PARAMS["f_eps"]
    return np.clip(raw, 1, 10)

def sadness_score(delta):
    # S_t = 2 + 0.28|ΔT_t| + ε_S
    raw = 2 + 0.28 * np.abs(delta) + np.random.randn(len(delta)) * MODEL_PARAMS["s_eps"]
    return np.clip(raw, 1, 10)

def incident_rate(delta, anxiety):
    # λ_t = exp(β0 + β1|ΔT_t| + β2 A_t)
    return np.exp(MODEL_PARAMS["beta0"] + MODEL_PARAMS["beta1"] * np.abs(delta) + MODEL_PARAMS["beta2"] * anxiety)

def behavior_incidents(delta, anxiety):
    # B_t ~ Poisson(λ_t)
    lam = incident_rate(delta, anxiety)
    return np.random.poisson(lam)

def pearson_corr(x, y):
    # r = Σ (xi - x̄)(yi - ȳ) / (sqrt(Σ(xi - x̄)^2) sqrt(Σ(yi - ȳ)^2))
    x = np.asarray(x)
    y = np.asarray(y)
    x_mean = x.mean()
    y_mean = y.mean()
    num = np.sum((x - x_mean) * (y - y_mean))
    den = np.sqrt(np.sum((x - x_mean) ** 2) * np.sum((y - y_mean) ** 2))
    return num / den if den != 0 else 0.0

def correlation_stats(x, y):
    r = pearson_corr(x, y)
    n = len(x)
    if n <= 2:
        return {"r": r, "t": 0.0, "z": 0.0, "se": 0.0, "r_ci": (0.0, 0.0)}

    if abs(r) < 1:
        t = r * np.sqrt(n - 2) / np.sqrt(1 - r ** 2)
        z = 0.5 * np.log((1 + r) / (1 - r))
    else:
        t = np.inf
        z = np.inf

    se = 1 / np.sqrt(n - 3) if n > 3 else np.inf
    z_low = z - 1.96 * se
    z_high = z + 1.96 * se
    r_low = np.tanh(z_low)
    r_high = np.tanh(z_high)
    return {"r": r, "t": t, "z": z, "se": se, "r_ci": (r_low, r_high)}

def risk_score(delta, anxiety, happiness, h_max=10):
    # RiskScore(T) = w1|ΔT| + w2 A(T) + w3(Hmax - H(T))
    return (
        MODEL_PARAMS["risk_w1"] * np.abs(delta)
        + MODEL_PARAMS["risk_w2"] * anxiety
        + MODEL_PARAMS["risk_w3"] * (h_max - happiness)
    )

# Sample data generation function
def generate_sample_data():
    """Generate sample temperature and emotional state data"""
    days = 30
    dates = pd.date_range(end=datetime.now(), periods=days, freq='D')

    temperature = temperature_time_series(
        days,
        MODEL_PARAMS["mu_T"],
        MODEL_PARAMS["A"],
        MODEL_PARAMS["P"],
        MODEL_PARAMS["sigma_d"]
    )
    delta = delta_T(temperature, MODEL_PARAMS["T_opt"])

    happiness = happiness_score(delta)
    sadness = sadness_score(delta)
    anxiety = anxiety_score(delta)
    focus = focus_score(delta)
    behavior = np.clip(behavior_incidents(delta, anxiety), 0, 10)

    df = pd.DataFrame({
        'date': dates,
        'temperature': temperature,
        'happiness_score': happiness,
        'sadness_score': sadness,
        'anxiety_score': anxiety,
        'focus_level': focus,
        'behavioral_issues': behavior
    })

    return df

# Login credentials (in production, use secure database)
USERS = {
    'doctor': {'password': 'doc123', 'type': 'doctor', 'name': 'Dr. Smith'},
    'parent': {'password': 'parent123', 'type': 'parent', 'name': 'Parent User'}
}


def login_page():
    """Display login page"""
    st.markdown('<p class="main-header">🧠 ASD Patient Care Dashboard</p>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("### Login")
        
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        
        if st.button("Login", use_container_width=True):
            if username in USERS and USERS[username]['password'] == password:
                # Automatically use the correct user type from the account
                st.session_state.logged_in = True
                st.session_state.user_type = USERS[username]['type']
                st.session_state.username = USERS[username]['name']
                st.rerun()
            else:
                st.error("Invalid username or password")
        
        st.markdown("---")
        st.info("**Demo Credentials:**\n\n"
                "Doctor - Username: `doctor`, Password: `doc123`\n\n"
                "Parent - Username: `parent`, Password: `parent123`")

def doctor_dashboard():
    """Dashboard for doctors"""
    header_col1, header_col2 = st.columns([6, 1])
    with header_col1:
        st.markdown('<p class="main-header">????????????? Doctor Dashboard</p>', unsafe_allow_html=True)
    with header_col2:
        logs_df = load_daily_logs(1)
        latest_log_id = int(logs_df["id"].iloc[0]) if not logs_df.empty else 0
        unread_logs = max(0, latest_log_id - st.session_state.last_seen_log_id)
        badge = (
            f"<span style='background:#27ae60;color:white;border-radius:10px;"
            f"padding:2px 6px;font-size:12px;margin-left:6px;'>{unread_logs}</span>"
            if unread_logs > 0 else ""
        )
        st.markdown(
            f"<div style='text-align:right;font-size:24px;line-height:1.2;'>????{badge}"
            f"<div style='font-size:12px;color:#486581;'>Parent Logs</div></div>",
            unsafe_allow_html=True
        )

    # Sidebar
    with st.sidebar:
        st.markdown(f"### Welcome, {st.session_state.username}")
        st.markdown("---")
        
        patient_name = st.selectbox(
            "Select Patient",
            ["Patient A - John Doe", "Patient B - Jane Smith", "Patient C - Alex Johnson"]
        )
        
        date_range = st.date_input(
            "Date Range",
            value=(datetime.now() - timedelta(days=30), datetime.now()),
            max_value=datetime.now()
        )
        
        if st.button("Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.user_type = None
            st.rerun()

        st.markdown("---")
        alert_clicked = st.button("🚨 Send Alert to Parent", use_container_width=True)
        stop_alert_clicked = st.button("🛑 Clear Alert", use_container_width=True)

    if alert_clicked:
        set_alert_status(True, st.session_state.username)
        st.success("Alert sent to parent.")
    if stop_alert_clicked:
        set_alert_status(False, st.session_state.username)
        st.info("Alert cleared.")
    
    # Generate sample data
    df = generate_sample_data()
    
    # Key Metrics
    st.markdown("### 📊 Current Status Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Current Temperature",
            f"{df['temperature'].iloc[-1]:.1f}°C",
            f"{df['temperature'].iloc[-1] - df['temperature'].iloc[-2]:.1f}°C"
        )
    
    with col2:
        st.metric(
            "Happiness Score",
            f"{df['happiness_score'].iloc[-1]:.1f}/10",
            f"{df['happiness_score'].iloc[-1] - df['happiness_score'].iloc[-2]:.1f}"
        )
    
    with col3:
        st.metric(
            "Sadness Score",
            f"{df['sadness_score'].iloc[-1]:.1f}/10",
            f"{df['sadness_score'].iloc[-1] - df['sadness_score'].iloc[-2]:.1f}"
        )
    
    with col4:
        st.metric(
            "Behavioral Issues",
            f"{df['behavioral_issues'].iloc[-1]}",
            f"{df['behavioral_issues'].iloc[-1] - df['behavioral_issues'].iloc[-2]}"
        )
    
    # Temperature vs Emotional State Analysis
    st.markdown("### 🌡️ Temperature Impact on Emotional State")
    
    tab1, tab2, tab3 = st.tabs(["📈 Trends", "🔍 Correlations", "🔮 Predictions"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            # Temperature and Happiness
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(
                x=df['date'], y=df['temperature'],
                name='Temperature (°C)',
                line=dict(color='red', width=2),
                yaxis='y'
            ))
            fig1.add_trace(go.Scatter(
                x=df['date'], y=df['happiness_score'],
                name='Happiness Score',
                line=dict(color='green', width=2),
                yaxis='y2'
            ))
            fig1.update_layout(
                title='Temperature vs Happiness Over Time',
                xaxis=dict(title='Date'),
                yaxis=dict(title='Temperature (°C)', side='left'),
                yaxis2=dict(title='Happiness Score', side='right', overlaying='y'),
                hovermode='x unified',
                height=400
            )
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            # Temperature and Sadness
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=df['date'], y=df['temperature'],
                name='Temperature (°C)',
                line=dict(color='red', width=2),
                yaxis='y'
            ))
            fig2.add_trace(go.Scatter(
                x=df['date'], y=df['sadness_score'],
                name='Sadness Score',
                line=dict(color='blue', width=2),
                yaxis='y2'
            ))
            fig2.update_layout(
                title='Temperature vs Sadness Over Time',
                xaxis=dict(title='Date'),
                yaxis=dict(title='Temperature (°C)', side='left'),
                yaxis2=dict(title='Sadness Score', side='right', overlaying='y'),
                hovermode='x unified',
                height=400
            )
            st.plotly_chart(fig2, use_container_width=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            fig_time = go.Figure()
            fig_time.add_trace(go.Scatter(
                x=df['date'], y=df['temperature'],
                name='Temperature (°C)',
                line=dict(color='#e74c3c', width=2),
                yaxis='y'
            ))
            fig_time.add_trace(go.Scatter(
                x=df['date'], y=df['happiness_score'],
                name='Happiness Score',
                line=dict(color='#2ecc71', width=2),
                yaxis='y2'
            ))
            fig_time.update_layout(
                title='Temperature vs Happiness Over Time',
                xaxis=dict(title='Date'),
                yaxis=dict(title='Temperature (°C)', side='left'),
                yaxis2=dict(title='Happiness Score', side='right', overlaying='y'),
                hovermode='x unified',
                height=320
            )
            st.plotly_chart(fig_time, use_container_width=True)

            # Correlation analysis
            fig3 = px.scatter(
                df, x='temperature', y='happiness_score',
                trendline='ols',
                title='Temperature vs Happiness Correlation',
                labels={'temperature': 'Temperature (°C)', 'happiness_score': 'Happiness Score'}
            )
            st.plotly_chart(fig3, use_container_width=True)

            stats = correlation_stats(df['temperature'], df['happiness_score'])
            st.info(
                f"**Correlation (r):** {stats['r']:.3f}  |  "
                f"**R²:** {stats['r']**2:.3f}  |  "
                f"**t:** {stats['t']:.2f}  |  "
                f"**95% CI:** [{stats['r_ci'][0]:.3f}, {stats['r_ci'][1]:.3f}]"
            )
        
        with col2:
            fig_time_b = go.Figure()
            fig_time_b.add_trace(go.Scatter(
                x=df['date'], y=df['temperature'],
                name='Temperature (°C)',
                line=dict(color='#e74c3c', width=2),
                yaxis='y'
            ))
            fig_time_b.add_trace(go.Scatter(
                x=df['date'], y=df['behavioral_issues'],
                name='Behavioral Issues',
                line=dict(color='#f39c12', width=2),
                yaxis='y2'
            ))
            fig_time_b.update_layout(
                title='Temperature vs Behavioral Issues Over Time',
                xaxis=dict(title='Date'),
                yaxis=dict(title='Temperature (°C)', side='left'),
                yaxis2=dict(title='Behavioral Issues', side='right', overlaying='y'),
                hovermode='x unified',
                height=320
            )
            st.plotly_chart(fig_time_b, use_container_width=True)

            # Behavioral issues vs temperature
            fig4 = px.scatter(
                df, x='temperature', y='behavioral_issues',
                trendline='ols',
                title='Temperature vs Behavioral Issues',
                labels={'temperature': 'Temperature (°C)', 'behavioral_issues': 'Behavioral Issues Count'}
            )
            st.plotly_chart(fig4, use_container_width=True)

            stats2 = correlation_stats(df['temperature'], df['behavioral_issues'])
            st.info(
                f"**Correlation (r):** {stats2['r']:.3f}  |  "
                f"**R²:** {stats2['r']**2:.3f}  |  "
                f"**t:** {stats2['t']:.2f}  |  "
                f"**95% CI:** [{stats2['r_ci'][0]:.3f}, {stats2['r_ci'][1]:.3f}]"
            )
    
    # Optimal temperature estimation from quadratic regression
    T_vals = df['temperature'].values
    H_vals = df['happiness_score'].values
    beta2, beta1, beta0 = np.polyfit(T_vals, H_vals, 2)
    if beta2 != 0:
        optimal_temp = -beta1 / (2 * beta2)
    else:
        optimal_temp = df.loc[df['happiness_score'].idxmax(), 'temperature']
    comfort_low = optimal_temp - MODEL_PARAMS["comfort_delta"]
    comfort_high = optimal_temp + MODEL_PARAMS["comfort_delta"]
    delta_vals = df['temperature'] - optimal_temp
    risk_vals = risk_score(delta_vals, df['anxiety_score'], df['happiness_score'])
    latest_risk = risk_vals.iloc[-1]
    if latest_risk <= 2:
        risk_label = "Low"
    elif latest_risk <= 4:
        risk_label = "Moderate"
    elif latest_risk <= 6:
        risk_label = "High"
    else:
        risk_label = "Critical"

    latest_delta = abs(delta_vals.iloc[-1])
    latest_anxiety = df['anxiety_score'].iloc[-1]
    lambda_latest = np.exp(
        MODEL_PARAMS["beta0"] + MODEL_PARAMS["beta1"] * latest_delta + MODEL_PARAMS["beta2"] * latest_anxiety
    )
    incident_prob = 1 - np.exp(-lambda_latest)

    # Cohen's d between optimal range and extreme temperatures
    optimal_mask = (df['temperature'] >= comfort_low) & (df['temperature'] <= comfort_high)
    extreme_mask = (df['temperature'] < 18) | (df['temperature'] > 28)
    if optimal_mask.sum() >= 2 and extreme_mask.sum() >= 2:
        opt_vals = df.loc[optimal_mask, 'happiness_score']
        ext_vals = df.loc[extreme_mask, 'happiness_score']
        s1 = opt_vals.std(ddof=1)
        s2 = ext_vals.std(ddof=1)
        n1 = len(opt_vals)
        n2 = len(ext_vals)
        s_pooled = np.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2))
        cohen_d = (opt_vals.mean() - ext_vals.mean()) / s_pooled if s_pooled != 0 else 0.0
    else:
        cohen_d = None

    with tab3:
        st.markdown("#### 🔮 Predictive Analysis")
        
        # Optimal temperature range
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("##### Temperature Recommendations")
            st.success(f"**Optimal Temperature:** {optimal_temp:.1f}?C")
            st.info(f"**Recommended Range:** {comfort_low:.1f}?C - {comfort_high:.1f}?C")
            st.info(f"**Current Risk Level:** {risk_label} (Score {latest_risk:.2f})")
            st.info(f"**P(Behavioral Incident > 0):** {incident_prob:.2%}")
            
            # Risk zones
            st.warning("**⚠️ Caution Zone:** Below 18°C or Above 28°C")
            st.error("**🚨 High Risk Zone:** Below 15°C or Above 30°C")
        
        with col2:
            # Temperature sensitivity analysis
            temp_ranges = ['<18°C', '18-22°C', '22-26°C', '>26°C']
            avg_happiness = [
                df[df['temperature'] < 18]['happiness_score'].mean() if len(df[df['temperature'] < 18]) > 0 else 0,
                df[(df['temperature'] >= 18) & (df['temperature'] < 22)]['happiness_score'].mean(),
                df[(df['temperature'] >= 22) & (df['temperature'] < 26)]['happiness_score'].mean(),
                df[df['temperature'] > 26]['happiness_score'].mean() if len(df[df['temperature'] > 26]) > 0 else 0
            ]
            
            fig5 = px.bar(
                x=temp_ranges, y=avg_happiness,
                title='Average Happiness by Temperature Range',
                labels={'x': 'Temperature Range', 'y': 'Average Happiness Score'},
                color=avg_happiness,
                color_continuous_scale='RdYlGn'
            )
            st.plotly_chart(fig5, use_container_width=True)
            
            if cohen_d is not None:
                st.info(f"**Cohen's d (Optimal vs Extreme):** {cohen_d:.2f}")
            else:
                st.info("**Cohen's d (Optimal vs Extreme):** Not enough data")
    
    # Clinical Notes Section
    st.markdown("### 📝 Clinical Observations & Recommendations")
    
    temp_mood_corr = abs(pearson_corr(df['temperature'], df['happiness_score']))
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🎯 Key Findings")
        st.markdown(f"""
        - **Temperature Sensitivity:** Patient shows {temp_mood_corr:.1%} correlation between temperature and mood
        - **Optimal Range:** Best emotional state at {optimal_temp:.1f}?C ({comfort_low:.1f}?C to {comfort_high:.1f}?C)
        - **Risk Factors:** Extreme temperatures (>28°C or <18°C) linked to increased behavioral issues
        - **Recent Trend:** {'Improving' if df['happiness_score'].iloc[-1] > df['happiness_score'].iloc[-7] else 'Declining'} emotional state over past week
        """)
    
    with col2:
        st.markdown("#### 💡 Recommendations")
        st.markdown("""
        - Maintain environmental temperature between 20-24°C
        - Monitor temperature changes during seasonal transitions
        - Implement cooling strategies during summer months
        - Use warming techniques during cold weather
        - Regular sensory breaks in temperature-controlled spaces
        - Document temperature-related behavioral changes
        """)
    
    # Add notes
    st.markdown("#### ✏️ Add Clinical Note")
    clinical_note = st.text_area("Enter observation or recommendation:")
    if st.button("Save Note"):
        if clinical_note.strip():
            add_clinical_note(clinical_note.strip(), st.session_state.username)
            st.success("Note saved successfully!")
            st.rerun()
        else:
            st.warning("Please enter a note before saving.")

    # Parent Daily Logs (notifications)
    st.markdown("### ðŸ“¬ Parent Daily Logs")
    logs = load_daily_logs(10)
    if logs.empty:
        st.info("No parent logs yet.")
    else:
        for _, row in logs.iterrows():
            behaviors = row["behaviors"] if row["behaviors"] else "None"
            st.markdown(
                f"**{row['created_at']} â€” {row['author']}**  \n"
                f"- Temperature: {row['temperature']:.1f}Â°C  \n"
                f"- Mood: {row['mood']}  \n"
                f"- Behaviors: {behaviors}  \n"
                f"- Note: {row['note'] if row['note'] else 'N/A'}"
            )
            st.markdown("---")

    if st.button("Mark Parent Logs as Read"):
        if not logs.empty:
            st.session_state.last_seen_log_id = int(logs["id"].iloc[0])
        else:
            st.session_state.last_seen_log_id = 0
        st.success("Parent log notifications cleared.")

def parent_dashboard():
    """Dashboard for parents"""
    header_col1, header_col2 = st.columns([6, 1])
    with header_col1:
        st.markdown('<p class="main-header">Parent Dashboard</p>', unsafe_allow_html=True)
        st.markdown('<p class="sub-header">Daily guidance, alerts, and wellness tracking</p>', unsafe_allow_html=True)
    with header_col2:
        notes_df = load_clinical_notes(1)
        latest_note_id = int(notes_df["id"].iloc[0]) if not notes_df.empty else 0
        unread_count = max(0, latest_note_id - st.session_state.last_seen_note_id)
        badge = f"<span style='background:#e74c3c;color:white;border-radius:10px;padding:2px 6px;font-size:12px;margin-left:6px;'>{unread_count}</span>" if unread_count > 0 else ""
        st.markdown(
            f"<div style='text-align:right;font-size:24px;line-height:1.2;'>🔔{badge}<div style='font-size:12px;color:#486581;'>Notes</div></div>",
            unsafe_allow_html=True
        )
    
    # Sidebar
    with st.sidebar:
        st.markdown(f"### Welcome, {st.session_state.username}")
        st.markdown("---")
        
        child_name = st.text_input("Child's Name", value="John Doe")
        
        if st.button("Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.user_type = None
            st.rerun()
        
        alert_clicked = st.button("🚨 Send Alert", use_container_width=True)
        stop_alert_clicked = st.button("🛑 Stop Alert", use_container_width=True)
    
    # Alert behavior: full-screen red blink + shared status
    if alert_clicked:
        set_alert_status(True, st.session_state.username)
    if stop_alert_clicked:
        set_alert_status(False, st.session_state.username)

    alert_active, alert_updated_at, alert_sender = get_alert_status()
    if alert_active:
        st.markdown(
            """
            <style>
            @keyframes alertFlash {
                0% { background-color: #ff0000; }
                50% { background-color: #ff4d4d; }
                100% { background-color: #ff0000; }
            }
            .alert-overlay {
                position: fixed;
                top: 0; left: 0;
                width: 100vw; height: 100vh;
                background-color: #ff0000;
                opacity: 0.85;
                z-index: 9999;
                animation: alertFlash 0.6s infinite;
            }
            </style>
            <div class="alert-overlay"></div>
            """,
            unsafe_allow_html=True
        )

        sender = alert_sender if alert_sender else "System"
        when = alert_updated_at if alert_updated_at else "now"
        st.success(f"Alert triggered by {sender} at {when}.")

    # Quick Status
    st.markdown("### 📊 Today's Overview")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("**Current Room Temp**\n\n### 22.5°C\n✅ Optimal Range")
    
    with col2:
        st.success("**Mood Status**\n\n### Happy\n😊 Positive Indicators")
    
    with col3:
        st.warning("**Today's Alerts**\n\n### 1\n⚠️ Needs Attention")
    
    # Precautions and Guidelines
    st.markdown("### 🛡️ Temperature Management Precautions")
    
    tab1, tab2, tab3, tab4 = st.tabs(["🏠 Home Environment", "🌡️ Temperature Guide", "⚠️ Warning Signs", "📋 Daily Checklist"])
    
    with tab1:
        st.markdown("#### Creating an Optimal Home Environment")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **🌡️ Temperature Control:**
            - Keep room temperature between 20-24°C
            - Use air conditioning during hot weather
            - Ensure proper heating in winter
            - Avoid sudden temperature changes
            - Use fans for air circulation
            
            **💡 Lighting & Comfort:**
            - Natural light exposure during day
            - Dimmable lights for evenings
            - Blackout curtains for sleep
            - Comfortable, breathable bedding
            """)
        
        with col2:
            st.markdown("""
            **🪟 Room Setup:**
            - Minimize drafts near windows
            - Use thermometer in child's room
            - Keep humidity at 40-60%
            - Ensure good ventilation
            - Create quiet, calm spaces
            
            **👕 Clothing Tips:**
            - Layer clothing for adjustability
            - Use breathable, natural fabrics
            - Have temperature-appropriate options ready
            - Check comfort level regularly
            """)
    
    with tab2:
        st.markdown("#### Temperature Guidelines by Season")
        
        # Temperature guide
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **☀️ Summer (Hot Weather):**
            - **Target:** 22-24°C indoors
            - Use air conditioning or fans
            - Light, loose-fitting clothes
            - Frequent hydration breaks
            - Limit outdoor activities during peak heat
            - Cool baths or showers
            - Frozen treats for cooling
            
            **🍂 Spring/Fall (Moderate):**
            - **Target:** 20-23°C indoors
            - Layer clothing for flexibility
            - Monitor weather changes
            - Be prepared for temperature swings
            """)
        
        with col2:
            st.markdown("""
            **❄️ Winter (Cold Weather):**
            - **Target:** 20-22°C indoors
            - Proper heating systems
            - Warm layers but avoid overheating
            - Humidifier to prevent dry air
            - Warm beverages
            - Indoor physical activities
            
            **🌙 Nighttime:**
            - **Target:** 18-20°C for sleep
            - Appropriate sleepwear
            - Comfortable bedding
            - Consistent sleep environment
            """)
        
        # Visual temperature guide
        st.markdown("---")
        st.markdown("#### 🎯 Temperature Comfort Zones")
        
        temp_guide = pd.DataFrame({
            'Zone': ['Too Cold', 'Cool', 'Optimal', 'Warm', 'Too Hot'],
            'Temperature': ['<18°C', '18-20°C', '20-24°C', '24-26°C', '>26°C'],
            'Impact': ['Increased anxiety', 'May need warming', 'Best emotional state', 'May cause discomfort', 'Risk of behavioral issues'],
            'Color': ['#3498db', '#95a5a6', '#2ecc71', '#f39c12', '#e74c3c']
        })
        
        fig = go.Figure(data=[go.Table(
            header=dict(values=['Zone', 'Temperature Range', 'Expected Impact'],
                       fill_color='#1f77b4',
                       font=dict(color='white', size=14),
                       align='left'),
            cells=dict(values=[temp_guide['Zone'], temp_guide['Temperature'], temp_guide['Impact']],
                      fill_color=[temp_guide['Color']],
                      font=dict(color='white', size=12),
                      align='left',
                      height=30))
        ])
        fig.update_layout(height=250)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.markdown("#### ⚠️ Warning Signs to Watch For")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.error("**🚨 Temperature-Related Distress:**")
            st.markdown("""
            - Excessive sweating or shivering
            - Red or very pale skin
            - Increased irritability or agitation
            - Withdrawal or hiding
            - Repetitive behaviors intensifying
            - Sleep disruptions
            - Changes in appetite
            - Increased meltdowns
            - Self-soothing behaviors increase
            - Difficulty focusing
            """)
        
        with col2:
            st.warning("**📞 When to Seek Help:**")
            st.markdown("""
            - Persistent behavioral changes (>3 days)
            - Severe distress or aggression
            - Complete withdrawal from activities
            - Physical symptoms (headache, nausea)
            - Self-harmful behaviors
            - Inability to regulate despite interventions
            - Extreme anxiety or panic
            - Changes in eating/sleeping patterns
            - Concerning new behaviors
            - Parent instinct says something is wrong
            
            **Emergency:** Call doctor immediately or seek emergency care
            """)
    
    with tab4:
        st.markdown("#### 📋 Daily Temperature Management Checklist")
        
        st.markdown("**Morning Routine:**")
        morning_checks = {
            "Check room temperature": False,
            "Assess child's comfort level": False,
            "Plan clothing for day": False,
            "Check weather forecast": False,
            "Prepare temperature adjustments": False
        }
        
        for check in morning_checks:
            st.checkbox(check, key=f"morning_{check}")
        
        st.markdown("**Throughout the Day:**")
        day_checks = {
            "Monitor temperature every 2-3 hours": False,
            "Observe mood and behavior": False,
            "Adjust clothing as needed": False,
            "Provide hydration": False,
            "Maintain activity comfort": False,
            "Check for signs of discomfort": False
        }
        
        for check in day_checks:
            st.checkbox(check, key=f"day_{check}")
        
        st.markdown("**Evening Routine:**")
        evening_checks = {
            "Prepare sleep environment": False,
            "Set appropriate nighttime temperature": False,
            "Log today's observations": False,
            "Plan for tomorrow": False
        }
        
        for check in evening_checks:
            st.checkbox(check, key=f"evening_{check}")

    # Weekly Trends + Routine Tracker + Toolkit
    st.markdown("### Weekly Trends & Monitoring")
    trend_df = generate_sample_data().tail(7).copy()

    col1, col2 = st.columns(2)
    with col1:
        fig_mood = px.line(
            trend_df,
            x="date",
            y=["happiness_score", "anxiety_score", "sadness_score"],
            title="Mood & Anxiety (Last 7 Days)",
            labels={"value": "Score", "date": "Date", "variable": "Metric"},
            markers=True
        )
        fig_mood.update_layout(height=320, legend_title_text="")
        st.plotly_chart(fig_mood, use_container_width=True)

    with col2:
        fig_focus = px.bar(
            trend_df,
            x="date",
            y=["focus_level", "behavioral_issues"],
            title="Focus & Behavior Incidents (Last 7 Days)",
            labels={"value": "Count / Score", "date": "Date", "variable": "Metric"},
            barmode="group"
        )
        fig_focus.update_layout(height=320, legend_title_text="")
        st.plotly_chart(fig_focus, use_container_width=True)

    st.markdown("### Routine Tracker")
    routine_items = {
        "Morning meds": False,
        "Therapy exercises": False,
        "Outdoor activity": False,
        "Hydration check": False,
        "Meal routine followed": False,
        "Screen-time limit": False,
        "Evening wind-down": False,
        "Sleep on time": False
    }

    routine_cols = st.columns(2)
    routine_progress = 0
    for i, item in enumerate(routine_items):
        col = routine_cols[i % 2]
        with col:
            checked = st.checkbox(item, key=f"routine_{item}")
            routine_progress += 1 if checked else 0

    progress_ratio = routine_progress / len(routine_items)
    st.progress(progress_ratio)
    st.info(f"Routine completion: {routine_progress}/{len(routine_items)}")

    st.markdown("### Calm-Down Toolkit")
    toolkit_cols = st.columns(3)
    with toolkit_cols[0]:
        st.success("""**Quick Reset (5-5-5)**
- 5 deep breaths
- 5 slow stretches
- 5 sips of water""")
    with toolkit_cols[1]:
        st.info("""**Sensory Break**
- Dim the lights
- Noise-reducing headphones
- Favorite calming object""")
    with toolkit_cols[2]:
        st.warning("""**When Escalating**
- Move to a quiet space
- Use a visual schedule
- Short, clear phrases""")
    
    # Quick Tips Section
    st.markdown("### 💡 Quick Tips & Resources")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("""
        **🎯 Pro Tips**
        - Keep a temperature journal
        - Use smart thermostats
        - Create a comfort kit
        - Have backup cooling/heating
        - Communicate with school
        """)
    
    with col2:
        st.success("""
        **✅ Best Practices**
        - Consistent routines
        - Gradual adjustments
        - Visual schedules
        - Sensory-friendly clothing
        - Regular check-ins
        """)
    
    with col3:
        st.warning("""
        **📞 Emergency Contacts**
        - Primary Doctor: [Add]
        - Therapist: [Add]
        - School Nurse: [Add]
        - Support Hotline: [Add]
        - Emergency: 911
        """)
    
    # Log symptom
    st.markdown("### 📝 Daily Log")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        log_temp = st.number_input("Current Temperature (°C)", min_value=10.0, max_value=40.0, value=22.0, step=0.5)
    
    with col2:
        mood = st.selectbox("Child's Mood", ["Happy 😊", "Neutral 😐", "Sad 😢", "Anxious 😰", "Angry 😠"])
    
    with col3:
        behaviors = st.multiselect("Observed Behaviors", 
                                   ["Calm", "Playful", "Focused", "Irritable", "Withdrawn", "Hyperactive"])
    
    notes = st.text_area("Additional Notes:")
    
    if st.button("Save Daily Log", use_container_width=True):
        add_daily_log(
            author=st.session_state.username,
            temperature=log_temp,
            mood=mood,
            behaviors=behaviors,
            note=notes.strip()
        )
        st.success("??? Log saved successfully! Your doctor has been notified.")

    # Clinical notes from doctor
    st.markdown("### 🩺 Clinical Notes")
    notes = load_clinical_notes(10)
    if notes.empty:
        st.info("No clinical notes yet.")
    else:
        for _, row in notes.iterrows():
            st.markdown(f"**{row['created_at']} — {row['author']}**  \n{row['note']}")
            st.markdown("---")

    if st.button("Mark Notes as Read"):
        if not notes.empty:
            st.session_state.last_seen_note_id = int(notes["id"].iloc[0])
        else:
            st.session_state.last_seen_note_id = 0
        st.success("Notifications cleared.")

# Main app logic
def main():
    if not st.session_state.logged_in:
        login_page()
    else:
        if st.session_state.user_type == 'doctor':
            doctor_dashboard()
        elif st.session_state.user_type == 'parent':
            parent_dashboard()

if __name__ == "__main__":
    main()

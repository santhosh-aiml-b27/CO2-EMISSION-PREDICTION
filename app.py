
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Vehicle CO2 AI Dashboard",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
# THEME SELECTION
theme = st.sidebar.selectbox(
    "🎨 Appearance",
    ["Dark Mode", "Light Mode"]
)

is_dark = theme == "Dark Mode"

# ---------------- CUSTOM CSS ----------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {{
    --bg: {"#080e1d" if is_dark else "#f2f6fc"};
    --sidebar: {"#0c1429" if is_dark else "#ffffff"};
    --panel: {"#111d35" if is_dark else "#ffffff"};
    --text: {"#edf5ff" if is_dark else "#172b4d"};
    --muted: {"#9aafd0" if is_dark else "#64748b"};
    --border: {"rgba(65,140,255,0.25)" if is_dark else "#dce6f2"};
    --input-bg: {"#17243e" if is_dark else "#ffffff"};
    --input-text: {"#55baff" if is_dark else "#0872d9"};
    --accent: #168cff;
    --accent2: #7956ee;
}}

* {{
    font-family: 'Inter', sans-serif;
}}

.stApp {{
    background:
        radial-gradient(ellipse at 10% 10%, {"rgba(0,120,255,0.14)" if is_dark else "rgba(30,130,255,0.08)"}, transparent 38%),
        radial-gradient(ellipse at 90% 85%, {"rgba(125,50,255,0.13)" if is_dark else "rgba(130,80,255,0.07)"}, transparent 38%),
        var(--bg);
    color: var(--text);
}}

[data-testid="stHeader"] {{
    background: transparent;
}}

.block-container {{
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}}

[data-testid="stSidebar"] {{
    background: var(--sidebar);
    border-right: 1px solid var(--border);
}}

[data-testid="stSidebar"] * {{
    color: var(--text);
}}

h1, h2, h3, h4 {{
    color: var(--text) !important;
    font-weight: 700 !important;
}}

p, label, .stCaption {{
    color: var(--muted);
}}

.metric-card {{
    background: linear-gradient(140deg, var(--panel), {"#101a31" if is_dark else "#edf5ff"});
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 22px;
    min-height: 125px;
    box-shadow: 0 8px 28px {"rgba(0,90,255,0.10)" if is_dark else "rgba(30,70,120,0.07)"};
    transition: all 0.3s ease;
}}

.metric-card:hover {{
    transform: translateY(-5px);
    border-color: var(--accent);
    box-shadow: 0 0 24px rgba(0,130,255,0.18);
}}

.metric-title {{
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1px;
}}

.metric-value {{
    color: {"#55c7ff" if is_dark else "#0878df"};
    font-size: 27px;
    font-weight: 800;
    margin-top: 12px;
}}

.metric-icon {{
    font-size: 23px;
    float: right;
}}

.panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 15px;
}}

.hero {{
    background: linear-gradient(110deg,
        {"rgba(10,75,150,0.55), rgba(80,35,150,0.35)" if is_dark else "rgba(190,225,255,0.9), rgba(230,215,255,0.9)"});
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 28px;
    margin-bottom: 25px;
}}

.hero-title {{
    font-size: 29px;
    font-weight: 800;
    color: var(--text);
}}

.hero-subtitle {{
    color: var(--muted);
    font-size: 14px;
    margin-top: 8px;
}}

.stButton button,
.stFormSubmitButton button {{
    background: linear-gradient(100deg, #087cff, #7956ee);
    color: white !important;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    transition: 0.3s;
}}

.stButton button:hover,
.stFormSubmitButton button:hover {{
    box-shadow: 0 0 22px rgba(0,140,255,0.4);
    transform: translateY(-2px);
}}

[data-testid="stMetric"] {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 15px;
}}

[data-testid="stMetricValue"] {{
    color: var(--accent);
}}

[data-testid="stMetricLabel"] {{
    color: var(--muted) !important;
}}

div[data-testid="stForm"] {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 22px;
}}

[data-baseweb="select"] > div {{
    background-color: var(--input-bg) !important;
    border-color: var(--border) !important;
}}

[data-baseweb="select"] [class*="singleValue"] {{
    color: var(--input-text) !important;
    font-weight: 600 !important;
}}

[data-baseweb="select"] input {{
    color: var(--input-text) !important;
}}

[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {{
    background: var(--input-bg) !important;
    color: var(--input-text) !important;
    border-color: var(--border) !important;
    font-weight: 600 !important;
}}

[data-testid="stDataFrame"] {{
    border: 1px solid var(--border);
    border-radius: 12px;
}}

hr {{
    border-color: var(--border);
}}

</style>
""", unsafe_allow_html=True)




# ---------------- LOAD MODELS AND DATA ----------------

@st.cache_resource
def load_models():
    rf = joblib.load(BASE_DIR / "model_files" / "random_forest.pkl")
    lr = joblib.load(BASE_DIR / "model_files" / "linear_regression.pkl")
    return rf, lr


@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "model_files" / "vehicle_data.csv")


try:
    rf_model, lr_model = load_models()
    df = load_data()

except Exception as error:
    st.error(f"Loading Error: {error}")
    st.stop()


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("# 🚗 Vehicle AI")
    st.caption("CO₂ EMISSION INTELLIGENCE")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "CO₂ Prediction",
            "Dataset Explorer"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### 🤖 AI SYSTEM")
    st.markdown("**Random Forest**")
    st.caption("Primary prediction model")
    st.markdown("**Linear Regression**")
    st.caption("Comparison prediction model")

    st.divider()
    st.caption("Vehicle CO₂ Prediction System")
    st.caption("Machine Learning Project")


# ---------------- COMMON CHART SETTINGS ----------------

chart_config = {
    "template": "plotly_dark" if is_dark else "plotly_white",
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {
        "color": "#c9d8f0" if is_dark else "#263b59"
    },
    "margin": dict(l=20, r=20, t=45, b=20)
}


# ======================================================
# DASHBOARD PAGE
# ======================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <div class="hero-title">🚗 Vehicle CO₂ Intelligence</div>
        <div class="hero-subtitle">
            AI-powered vehicle carbon emission analysis and prediction platform.
        </div>
    </div>
    """, unsafe_allow_html=True)

    total_vehicles = len(df)
    avg_co2 = df["CO2 Emissions(g/km)"].mean()
    min_co2 = df["CO2 Emissions(g/km)"].min()
    max_co2 = df["CO2 Emissions(g/km)"].max()

    # METRIC CARDS

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        (c1, "TOTAL VEHICLES", f"{total_vehicles:,}", "🚘"),
        (c2, "AVERAGE CO₂", f"{avg_co2:.1f} g/km", "🌍"),
        (c3, "LOWEST EMISSION", f"{min_co2:.0f} g/km", "🌱"),
        (c4, "HIGHEST EMISSION", f"{max_co2:.0f} g/km", "⚡")
    ]

    for col, title, value, icon in metrics:
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">{icon}</div>
                <div class="metric-title">{title}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")
    st.subheader("📊 Emission Analytics")

    left, right = st.columns(2)

    # CO2 BY FUEL TYPE

    with left:
        fuel_data = (
            df.groupby("Fuel Type")["CO2 Emissions(g/km)"]
            .mean()
            .reset_index()
            .sort_values("CO2 Emissions(g/km)", ascending=False)
        )

        fig1 = px.bar(
            fuel_data,
            x="Fuel Type",
            y="CO2 Emissions(g/km)",
            title="Average CO₂ by Fuel Type",
            color="CO2 Emissions(g/km)",
            color_continuous_scale=["#087cff", "#9a50ff"]
        )

        fig1.update_layout(**chart_config)
        st.plotly_chart(fig1, use_container_width=True)

    # CO2 BY VEHICLE CLASS

    with right:
        class_data = (
            df.groupby("Vehicle Class")["CO2 Emissions(g/km)"]
            .mean()
            .reset_index()
            .sort_values("CO2 Emissions(g/km)", ascending=False)
        )

        fig2 = px.bar(
            class_data,
            x="Vehicle Class",
            y="CO2 Emissions(g/km)",
            title="Average CO₂ by Vehicle Class",
            color="CO2 Emissions(g/km)",
            color_continuous_scale=["#00b8ff", "#853dff"]
        )

        fig2.update_layout(**chart_config)
        fig2.update_xaxes(tickangle=-35)
        st.plotly_chart(fig2, use_container_width=True)

    # DISTRIBUTION

    st.subheader("📈 CO₂ Emission Distribution")

    fig3 = px.histogram(
        df,
        x="CO2 Emissions(g/km)",
        nbins=35,
        title="Vehicle CO₂ Emission Distribution",
        color_discrete_sequence=["#398fff"]
    )

    fig3.update_layout(**chart_config)
    st.plotly_chart(fig3, use_container_width=True)

    st.divider()

    st.subheader("🧠 Machine Learning Models")

    m1, m2 = st.columns(2)

    with m1:
        st.markdown("""
        <div class="panel">
            <h3>🌲 Random Forest</h3>
            <h2 style="color:#50c8ff;">99.57% R²</h2>
            <p>MAE: 2.1684 g/km</p>
            <p>RMSE: 3.9345 g/km</p>
            <p>Primary prediction model</p>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        st.markdown("""
        <div class="panel">
            <h3>📉 Linear Regression</h3>
            <h2 style="color:#a783ff;">99.12% R²</h2>
            <p>MAE: 3.5757 g/km</p>
            <p>RMSE: 5.6349 g/km</p>
            <p>Comparison prediction model</p>
        </div>
        """, unsafe_allow_html=True)


# ======================================================
# PREDICTION PAGE
# ======================================================

elif page == "CO₂ Prediction":

    st.markdown("""
    <div class="hero">
        <div class="hero-title">🤖 AI CO₂ Prediction</div>
        <div class="hero-subtitle">
            Enter vehicle specifications to estimate carbon emissions.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("🚘 Vehicle Specifications")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            make = st.selectbox(
                "Vehicle Make",
                sorted(df["Make"].dropna().unique())
            )

            model = st.selectbox(
                "Vehicle Model",
                sorted(df["Model"].dropna().unique())
            )

            vehicle_class = st.selectbox(
                "Vehicle Class",
                sorted(df["Vehicle Class"].dropna().unique())
            )

            engine_size = st.number_input(
                "Engine Size (L)",
                min_value=0.5,
                max_value=10.0,
                value=2.0,
                step=0.1
            )

            cylinders = st.selectbox(
                "Cylinders",
                sorted(df["Cylinders"].dropna().unique())
            )

        with col2:
            transmission = st.selectbox(
                "Transmission",
                sorted(df["Transmission"].dropna().unique())
            )

            fuel_type = st.selectbox(
                "Fuel Type",
                sorted(df["Fuel Type"].dropna().unique())
            )

            city = st.number_input(
                "City Consumption (L/100 km)",
                min_value=1.0,
                max_value=40.0,
                value=9.0
            )

            highway = st.number_input(
                "Highway Consumption (L/100 km)",
                min_value=1.0,
                max_value=30.0,
                value=7.0
            )

            combined = st.number_input(
                "Combined Consumption (L/100 km)",
                min_value=1.0,
                max_value=35.0,
                value=8.0
            )

            mpg = st.number_input(
                "Fuel Consumption (mpg)",
                min_value=1,
                max_value=150,
                value=30
            )

        submitted = st.form_submit_button(
            "⚡ PREDICT CO₂ EMISSION",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "Make": make,
            "Model": model,
            "Vehicle Class": vehicle_class,
            "Engine Size(L)": engine_size,
            "Cylinders": cylinders,
            "Transmission": transmission,
            "Fuel Type": fuel_type,
            "Fuel Consumption City (L/100 km)": city,
            "Fuel Consumption Hwy (L/100 km)": highway,
            "Fuel Consumption Comb (L/100 km)": combined,
            "Fuel Consumption Comb (mpg)": mpg
        }])

        try:
            rf_prediction = float(rf_model.predict(input_data)[0])
            lr_prediction = float(lr_model.predict(input_data)[0])

            st.divider()
            st.subheader("🎯 Prediction Results")

            r1, r2 = st.columns(2)

            with r1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">🌲 RANDOM FOREST</div>
                    <div class="metric-value">{rf_prediction:.2f}</div>
                    <p>Grams of CO₂ per kilometre (g/km)</p>
                </div>
                """, unsafe_allow_html=True)

            with r2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">📉 LINEAR REGRESSION</div>
                    <div class="metric-value">{lr_prediction:.2f}</div>
                    <p>Grams of CO₂ per kilometre (g/km)</p>
                </div>
                """, unsafe_allow_html=True)

            st.info(
                "Random Forest is the primary model based on its better "
                "test-set performance in this project."
            )

        except Exception as error:
            st.error(f"Prediction Error: {error}")


# ======================================================
# DATASET EXPLORER PAGE
# ======================================================

elif page == "Dataset Explorer":

    st.markdown("""
    <div class="hero">
        <div class="hero-title">📁 Dataset Explorer</div>
        <div class="hero-subtitle">
            Explore and analyze the vehicle emission dataset.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Dataset Information")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Total Columns", len(df.columns))
    c3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.divider()

    st.subheader("🔎 Search and Filter")

    search_make = st.selectbox(
        "Filter by Vehicle Make",
        ["All"] + sorted(df["Make"].dropna().unique().tolist())
    )

    filtered_df = df.copy()

    if search_make != "All":
        filtered_df = filtered_df[
            filtered_df["Make"] == search_make
        ]

    st.write(f"Showing {len(filtered_df):,} records")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        height=400
    )

    st.divider()

    st.subheader("📊 Dataset Statistics")

    st.dataframe(
        filtered_df.describe(include="all").T,
        use_container_width=True
    )

    csv_data = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Dataset CSV",
        data=csv_data,
        file_name="vehicle_co2_dataset.csv",
        mime="text/csv"
    )


# ---------------- FOOTER ----------------

st.divider()

st.markdown("""
<div style="text-align:center; color:#7186a8; padding:10px;">
    Vehicle CO₂ Emission Prediction | AI & Machine Learning Project
</div>
""", unsafe_allow_html=True)

import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Signal Studio | AI Data Scientist", layout="wide", page_icon="🪸", initial_sidebar_state="auto")

# Signal Studio visual system: editorial midnight canvas with coral + mint accents.
st.markdown("""
<style>
:root { --ink:#0b1020; --panel:#121a2d; --panel-2:#18233a; --line:#293650; --muted:#9daac0; --paper:#f3f5fa; --coral:#ff8067; --mint:#82e0c1; --lavender:#b8a8ff; }
.stApp { background: radial-gradient(ellipse at 78% 8%, #202747 0, #10172a 35%, #0b1020 74%); color:var(--paper); }
.block-container,[data-testid="stMainBlockContainer"] { max-width:1440px; padding-top:4rem !important; padding-bottom:4rem; }
[data-testid="stSidebar"] { background:#0d1322; border-right:1px solid var(--line); min-width:260px; max-width:300px; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:var(--muted); }

[data-testid="stSidebar"] { background:linear-gradient(180deg,#0b1120 0%,#0e1628 54%,#0b1120 100%); }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top:.55rem; }
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sidebar-brand) {
 position:sticky !important; top:0; z-index:40; margin:0 0 16px;
 background:linear-gradient(180deg,#0b1120 0%,rgba(11,17,32,.97) 78%,rgba(11,17,32,.88) 100%);
}
.sidebar-brand {
 position:relative; display:flex; align-items:center; gap:12px;
 min-height:76px; margin:-.15rem 0 0; padding:10px 8px;
 background:transparent; border-bottom:1px solid rgba(124,145,177,.16); backdrop-filter:blur(12px);
}
.sidebar-brand-mark { width:42px; height:42px; flex:0 0 42px; filter:drop-shadow(0 4px 10px rgba(255,128,103,.14)); }
.sidebar-brand-copy { min-width:0; }
.sidebar-brand-title { color:#f5f2ed; font-size:17px; line-height:1.15; font-weight:760; letter-spacing:-.02em; }
.sidebar-brand-tag { margin-top:5px; color:#9daac0; font-size:9px; letter-spacing:.2em; font-weight:650; }
.nav-group-label { color:#71819a; font-size:.63rem; font-weight:750; letter-spacing:.16em; text-transform:uppercase; margin:16px 0 5px 10px; }
[data-testid="stSidebar"] div[data-testid="stButton"] { margin:.1rem 0; }
[data-testid="stSidebar"] div[data-testid="stRadio"] { margin-bottom:2px; }
.hero-kicker { display:inline-block; margin:.55rem 0 .35rem; color:var(--mint); letter-spacing:.18em; text-transform:uppercase; font-size:.75rem; font-weight:700; }
p.hero-title { font-size:clamp(2.65rem,4.4vw,4.1rem) !important; line-height:1.04 !important; letter-spacing:-.055em !important; color:#f5f2ed !important; font-weight:800 !important; margin:.55rem 0 .85rem !important; }
p.hero-title span { color:var(--coral) !important; }
.hero-copy { color:#aeb9cc; font-size:1.08rem; line-height:1.75; max-width:44rem; }
.hero-art { min-height:315px; border:1px solid #35425d; border-radius:24px; overflow:hidden; background:linear-gradient(145deg,rgba(30,42,67,.94),rgba(15,22,39,.8)); padding:1.2rem; }
.hero-art-label { color:#aeb9cc; font-size:.78rem; letter-spacing:.12em; text-transform:uppercase; }
.stat-box,.feature-card,.workflow-step { background:linear-gradient(150deg,#172239,#121a2d); border:1px solid #293650; border-radius:16px; }
.stat-box { text-align:left; padding:1.2rem 1.35rem; }
.stat-num { color:var(--mint); font-size:2rem; font-weight:800; letter-spacing:-.04em; }
.stat-label { color:#9daac0; font-size:.84rem; margin-top:.2rem; }
.feature-card { padding:1.25rem; min-height:165px; transition:transform .2s,border-color .2s; }
.feature-card:hover { transform:translateY(-3px); border-color:#756786; }
.card-icon { font-size:1.8rem; margin-bottom:.75rem; }
.card-title { color:#f3f5fa; font-size:1.05rem; font-weight:700; margin-bottom:.4rem; }
.card-text { color:#9daac0; font-size:.9rem; line-height:1.55; }
.workflow-step { padding:1rem .75rem; text-align:center; color:#e6eaf2; font-size:.9rem; }
.workflow-step span { display:block; color:var(--coral); font-size:.7rem; letter-spacing:.12em; margin-bottom:.35rem; }
div.stButton > button[kind="primary"] { background:var(--coral); border-color:var(--coral); color:#151624; font-weight:750; border-radius:10px; }
div.stButton > button[kind="primary"]:hover { background:#ff9a84; border-color:#ff9a84; color:#151624; }
div.stButton > button { border-radius:10px; }
[data-testid="stSidebar"] div[data-testid="stButton"] { margin:.12rem 0; }
[data-testid="stSidebar"] div[data-testid="stButton"] > button {
 display:block !important; text-align:left !important;
 min-height:40px; padding:0 .75rem !important; border:1px solid transparent;
 border-radius:11px; color:#c2ccdc; transition:background .18s,border-color .18s,transform .18s,box-shadow .18s;
}
[data-testid="stSidebar"] div[data-testid="stButton"] > button div,
[data-testid="stSidebar"] div[data-testid="stButton"] > button p {
 width:100% !important; text-align:left !important; justify-content:flex-start !important;
 font-size:13px; margin:0 !important;
}
[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="secondary"] { background:transparent; }
[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="secondary"]:hover {
 background:#18233a; border-color:#34415b; color:#f3f5fa; transform:translateX(2px);
}
[data-testid="stSidebar"] div[data-testid="stButton"] > button:focus-visible {
 outline:2px solid var(--mint) !important; outline-offset:2px;
}
[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"] {
 background:linear-gradient(100deg,rgba(255,128,103,.22),rgba(255,128,103,.06));
 border-color:rgba(255,128,103,.38); color:#ffd1c7;
 box-shadow:inset 3px 0 #ff8067,0 5px 18px rgba(5,8,17,.16); font-weight:700;
}
[data-testid="stMetric"] { background:#151f33; border:1px solid #2c3953; border-radius:14px; padding:14px 16px; }
[data-testid="stMetricLabel"] { color:#aeb9cc !important; }
[data-testid="stMetricValue"] { color:#f4f2ed !important; }
h1,h2,h3 { letter-spacing:-.035em; color:#f5f2ed; }
[data-testid="stTabs"] button[aria-selected="true"] { color:#ff9b84; }
@media (max-width:900px) {
  .block-container,[data-testid="stMainBlockContainer"] {padding:3.1rem 1.25rem 3rem !important;}
  [data-testid="stHorizontalBlock"] {flex-direction:column !important; align-items:stretch !important; gap:1rem !important;}
  [data-testid="stHorizontalBlock"] {display:flex !important; flex-wrap:wrap !important;}
  [data-testid="stHorizontalBlock"] > [data-testid="column"] {
    width:100% !important; min-width:100% !important; max-width:100% !important;
    flex:0 0 100% !important; margin:0 !important; padding:0 !important;
  }
  [data-testid="stSidebar"] div[data-testid="stButton"] > button p {text-align:left !important;}
  p.hero-title {font-size:clamp(1.9rem,4.6vw,2.55rem) !important; line-height:1.08 !important;}
  .hero-kicker {font-size:.65rem; letter-spacing:.12em;}
  .hero-art {min-height:220px;}
}
@media (max-width:520px) {
  .block-container,[data-testid="stMainBlockContainer"] {padding:2.8rem 1rem 2.5rem !important;}
  p.hero-title {font-size:clamp(1.85rem,8vw,2.3rem) !important;}
  .hero-copy {font-size:1rem;}
  [data-testid="stHorizontalBlock"] > [data-testid="column"] {min-width:0 !important;}
}
</style>
""", unsafe_allow_html=True)

# Session State Initialization
session_keys = ["df", "clean_df", "model", "X_train", "X_test", "y_test", "y_pred", "target_col", "task_type", "features"]
for key in session_keys:
    if key not in st.session_state:
        st.session_state[key] = None


NAVIGATION_GROUPS = {
    "start": ("Start here", ["🏠  Home", "📂  Upload Dataset"]),
    "data": ("Data workspace", ["🧹  Data Cleaning", "⚙️  Feature Engineering", "📈  Exploratory Analysis", "📉  Interactive Charts"]),
    "models": ("Machine learning", ["🧠  Machine Learning", "⚖️  Model Comparison", "🎯  Predictions"]),
    "insights": ("Understand & export", ["🔍  Explainable AI", "💡  AI Insights", "📄  PDF Report", "⬇️  Download Results"]),
}


def _set_navigation_state(page: str) -> None:
    st.session_state.nav_choice = page


def _navigate_to(page: str) -> None:
    _set_navigation_state(page)


def _load_demo_dataset() -> None:
    rng = np.random.default_rng(24)
    rows = 360
    age = rng.integers(18, 71, rows)
    visits = np.clip(rng.poisson(5, rows) + 1, 1, 18)
    spend = np.round(np.clip(rng.gamma(3.2, 42, rows) + visits * 13 - age * .22, 8, 520), 2)
    tier = pd.cut(spend, bins=[0, 90, 190, 1000], labels=["Starter", "Core", "Plus"]).astype(str)
    demo = pd.DataFrame({
        "customer_age": age,
        "monthly_visits": visits,
        "monthly_spend": spend,
        "membership_tier": tier,
        "renewed": np.where((visits + spend / 45 + rng.normal(0, 2, rows)) > 8, "Yes", "No"),
    })
    st.session_state.df = demo
    st.session_state.clean_df = demo.copy()
    for key in ["model", "X_train", "X_test", "y_test", "y_pred", "target_col", "task_type", "features"]:
        st.session_state[key] = None
    _set_navigation_state("📈  Exploratory Analysis")


# Sidebar Navigation Header
st.sidebar.markdown("""
<div class="sidebar-brand">
  <svg class="sidebar-brand-mark" viewBox="0 0 48 48" role="img" aria-label="Signal Studio coral mark">
    <path d="M23 39V25M23 29L15 21M23 31L31 23M23 24L19 15M23 25L28 13M15 21L11 17M15 21L14 28M31 23L36 18M31 23L32 30M19 15L16 11M28 13L31 9" fill="none" stroke="#ff9a55" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M8 39H39M11 35L7 34M35 35L40 33M18 39L15 43M30 39L34 43" fill="none" stroke="#78c8f1" stroke-width="2.4" stroke-linecap="round"/>
    <circle cx="11" cy="28" r="2" fill="#b8a8ff"/><circle cx="36" cy="29" r="2" fill="#b8a8ff"/>
    <circle cx="19" cy="10" r="1.6" fill="#ff8067"/><circle cx="34" cy="12" r="1.5" fill="#78c8f1"/>
  </svg>
  <div class="sidebar-brand-copy">
    <div class="sidebar-brand-title">Signal Studio</div>
    <div class="sidebar-brand-tag">DATA · DECODED</div>
  </div>
</div>
""", unsafe_allow_html=True)

# Group destinations into an active, accessible sidebar workbench.
if "nav_choice" not in st.session_state:
    st.session_state.nav_choice = "🏠  Home"

for group_key, (group_label, pages) in NAVIGATION_GROUPS.items():
    st.sidebar.markdown(f"<div class='nav-group-label'>{group_label}</div>", unsafe_allow_html=True)
    for page_index, page in enumerate(pages):
        st.sidebar.button(
            page,
            key=f"nav_button_{group_key}_{page_index}",
            type="primary" if page == st.session_state.nav_choice else "secondary",
            on_click=_navigate_to,
            args=(page,),
            use_container_width=True,
        )

choice = st.session_state.nav_choice

# --- Sidebar Footer ---
st.sidebar.markdown("<br><hr style='border-color: #334155;'>", unsafe_allow_html=True)
st.sidebar.markdown("""
<div style='text-align: center;'>
    <p style='color: #94A3B8; font-size: 12px; margin-bottom: 5px;'>Built with</p>
    <p style='font-size: 12px;'>🐍 Python | ⚡ Streamlit<br>📊 Plotly | 🤖 Scikit-learn | 🧠 SHAP</p>
    <br>
    <p style='color: #94A3B8; font-size: 12px;'>A data workbench by<br><b style='color: #ff9b84; font-size: 14px;'>Sonu Kumar Suman</b></p>
</div>
""", unsafe_allow_html=True)

# ----------------- ROUTING -----------------

if choice == "🏠  Home":
    st.markdown("<span class='hero-kicker'>SIGNAL STUDIO &nbsp; / &nbsp; YOUR DATA WORKSPACE</span>", unsafe_allow_html=True)
    hero_copy, hero_art = st.columns([1.08, .92], gap="large")
    with hero_copy:
        st.markdown("<p class='hero-title'>Find the signal<br>inside your <span>data.</span></p>", unsafe_allow_html=True)
        st.markdown("<p class='hero-copy'>A calm, guided workspace to inspect data, discover patterns, train models and understand what they are telling you.</p>", unsafe_allow_html=True)
        action, sample = st.columns([1.05, 1])
        with action:
            st.button(
                "Start with a dataset  →",
                type="primary",
                on_click=_navigate_to,
                args=("📂  Upload Dataset",),
                use_container_width=True,
            )
        with sample:
            st.button(
                "✦  Explore the demo",
                on_click=_load_demo_dataset,
                use_container_width=True,
            )
        st.caption("No sign-up · Demo data is generated locally · CSV and Excel supported")
    with hero_art:
        st.markdown("""
<div class="hero-art">
  <div class="hero-art-label">A living picture of your data</div>
  <svg viewBox="0 0 620 300" role="img" aria-label="Illustration of data signals flowing into an insight chart" style="width:100%;height:auto;margin-top:10px">
    <defs>
      <linearGradient id="signalFill" x1="0" x2="1"><stop offset="0" stop-color="#ff8067"/><stop offset="1" stop-color="#b8a8ff"/></linearGradient>
      <linearGradient id="areaFill" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#82e0c1" stop-opacity=".32"/><stop offset="1" stop-color="#82e0c1" stop-opacity="0"/></linearGradient>
    </defs>
    <g stroke="#34415b" stroke-width="1"><path d="M58 60H568M58 110H568M58 160H568M58 210H568M58 260H568"/><path d="M110 38V260M210 38V260M310 38V260M410 38V260M510 38V260"/></g>
    <path d="M60 226 C115 209,124 151,174 177 S242 205,280 142 S345 166,385 116 S450 130,485 78 S535 91,568 48 L568 260 L60 260Z" fill="url(#areaFill)"/>
    <path d="M60 226 C115 209,124 151,174 177 S242 205,280 142 S345 166,385 116 S450 130,485 78 S535 91,568 48" fill="none" stroke="url(#signalFill)" stroke-width="5" stroke-linecap="round"/>
    <g fill="#ff8067" stroke="#172239" stroke-width="5"><circle cx="174" cy="177" r="8"/><circle cx="280" cy="142" r="8"/><circle cx="385" cy="116" r="8"/><circle cx="485" cy="78" r="8"/></g>
    <g font-family="sans-serif" font-size="12" fill="#9daac0"><text x="62" y="285">OBSERVE</text><text x="265" y="285">UNDERSTAND</text><text x="485" y="285">ACT</text></g>
    <rect x="378" y="31" width="170" height="30" rx="15" fill="#1f3045" stroke="#40536a"/><circle cx="396" cy="46" r="5" fill="#82e0c1"/><text x="409" y="50" fill="#dce5ee" font-size="12" font-family="sans-serif">Patterns, made visible</text>
  </svg>
</div>
""", unsafe_allow_html=True)

    st.markdown("")
    if st.session_state.clean_df is not None:
        active_df = st.session_state.clean_df
        st.markdown("#### Your workspace is ready")
        stats = st.columns(4)
        stats[0].metric("Rows", f"{len(active_df):,}")
        stats[1].metric("Columns", len(active_df.columns))
        stats[2].metric("Missing cells", f"{int(active_df.isna().sum().sum()):,}")
        stats[3].metric("Numeric fields", len(active_df.select_dtypes(include=np.number).columns))
        st.caption("Continue in the sidebar to explore patterns, prepare data, or train a model.")
    else:
        st.markdown("##### A complete workflow, without the clutter")
        stats = st.columns(4)
        for col, value, label in zip(stats, ["3", "3", "5", "3"], ["File types", "Model families", "Chart types", "Export formats"]):
            with col:
                st.markdown(f"<div class='stat-box'><div class='stat-num'>{value}</div><div class='stat-label'>{label}</div></div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### Built for the full journey")
        feature_cols = st.columns(4, gap="medium")
        features = [
            ("🧭", "Know your data", "Preview quality, missing values and distributions before choosing a direction."),
            ("🪄", "Explore visually", "Build interactive charts and spot relationships with a few controls."),
            ("🧪", "Model with context", "Compare practical model families and inspect holdout performance."),
            ("🔎", "Explain the result", "Use feature explanations and export a report you can share."),
        ]
        for col, (icon, title, description) in zip(feature_cols, features):
            with col:
                st.markdown(f"<div class='feature-card'><div class='card-icon'>{icon}</div><div class='card-title'>{title}</div><div class='card-text'>{description}</div></div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### From raw file to useful signal")
        workflow = st.columns(5, gap="small")
        steps = [("01", "Import"), ("02", "Understand"), ("03", "Prepare"), ("04", "Model"), ("05", "Explain")]
        for col, (number, label) in zip(workflow, steps):
            with col:
                st.markdown(f"<div class='workflow-step'><span>{number}</span>{label}</div>", unsafe_allow_html=True)
        st.caption("Demo data is synthetic and generated locally. Model outputs are analytical aids, not guarantees.")

elif choice == "📂  Upload Dataset":
    st.title("📂 Upload Dataset")
    uploaded_file = st.file_uploader("Upload your dataset (CSV or Excel)", type=['csv', 'xlsx', 'xls'])
    if uploaded_file:
        try:
            if uploaded_file.name.lower().endswith('.csv'):
                st.session_state.df = pd.read_csv(uploaded_file)
            else:
                st.session_state.df = pd.read_excel(uploaded_file)
            st.session_state.clean_df = st.session_state.df.copy()
            for key in ["model", "X_train", "X_test", "y_test", "y_pred", "target_col", "task_type", "features"]:
                st.session_state[key] = None
            st.success("Dataset successfully loaded!")
            st.dataframe(st.session_state.df.head())
            st.write(f"Shape of dataset: {st.session_state.df.shape}")
        except Exception as e:
            st.error(f"Error loading file: {e}")

elif choice == "🧹  Data Cleaning":
    st.title("🧹 Data Cleaning")
    if st.session_state.df is not None:
        df = st.session_state.clean_df
        st.write("### Current Dataset Summary")
        st.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
        
        st.write("### Missing Values")
        missing_data = df.isnull().sum()
        st.write(missing_data[missing_data > 0])
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Drop Missing Values"):
                st.session_state.clean_df = df.dropna()
                st.success("Missing values dropped.")
                st.rerun()
        with col2:
            if st.button("Fill Missing Values (Mean/Mode)"):
                for col in df.columns:
                    if df[col].dtype in ['int64', 'float64']:
                        df[col] = df[col].fillna(df[col].mean())
                    else:
                        if not df[col].mode().empty:
                            df[col] = df[col].fillna(df[col].mode()[0])
                st.session_state.clean_df = df
                st.success("Missing values filled.")
                st.rerun()
                
        if st.button("Drop Duplicates"):
            st.session_state.clean_df = df.drop_duplicates()
            st.success("Duplicates dropped.")
            st.rerun()
            
        st.write("### Cleaned Data Preview")
        st.dataframe(st.session_state.clean_df.head())
    else:
        st.warning("Please upload a dataset first.")

elif choice == "⚙️  Feature Engineering":
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    st.title("⚙️ Feature Engineering")
    if st.session_state.clean_df is not None:
        df = st.session_state.clean_df.copy()
        
        st.write("### Label Encoding")
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        if len(cat_cols) > 0:
            cols_to_encode = st.multiselect("Select columns to encode", cat_cols)
            if st.button("Encode Selected Columns"):
                if cols_to_encode:
                    le = LabelEncoder()
                    for col in cols_to_encode:
                        df[col] = le.fit_transform(df[col].astype(str))
                    st.session_state.clean_df = df
                    st.success("Columns encoded successfully!")
                    st.dataframe(df.head())
                else:
                    st.warning("Please select at least one column to encode.")
        else:
            st.info("No categorical columns available to encode.")
            
        st.write("### Feature Scaling")
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        cols_to_scale = st.multiselect("Select numerical columns to scale (StandardScaler)", num_cols)
        if st.button("Scale Selected Columns"):
            if cols_to_scale:
                scaler = StandardScaler()
                df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
                st.session_state.clean_df = df
                st.success("Columns scaled successfully!")
                st.dataframe(df.head())
            else:
                st.warning("Please select at least one column to scale.")
    else:
        st.warning("Please upload a dataset first.")

elif choice == "📈  Exploratory Analysis":
    st.title("📊 Exploratory Data Analysis (EDA)")
    if st.session_state.clean_df is not None:
        df = st.session_state.clean_df
        st.write("### Descriptive Statistics")
        st.dataframe(df.describe())
        
        st.write("### Data Types")
        st.dataframe(df.dtypes.astype(str))
        
        st.write("### Value Counts for Categorical Columns")
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        if len(cat_cols) > 0:
            selected_col = st.selectbox("Select Column", cat_cols)
            st.write(df[selected_col].value_counts())
    else:
        st.warning("Please clean or upload a dataset first.")

elif choice == "📉  Interactive Charts":
    import plotly.express as px
    st.title("📉 Interactive Charts")
    if st.session_state.clean_df is not None:
        df = st.session_state.clean_df
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        chart_type = st.selectbox("Select Chart Type", ["Scatter Plot", "Bar Chart", "Histogram", "Box Plot", "Correlation Heatmap"])
        
        if chart_type == "Scatter Plot":
            x_axis = st.selectbox("X-Axis", num_cols)
            y_axis = st.selectbox("Y-Axis", num_cols)
            color_col = st.selectbox("Color (Optional)", ["None"] + cat_cols)
            if st.button("Generate Chart"):
                if color_col == "None":
                    fig = px.scatter(df, x=x_axis, y=y_axis)
                else:
                    fig = px.scatter(df, x=x_axis, y=y_axis, color=color_col)
                st.plotly_chart(fig)
                
        elif chart_type == "Bar Chart":
            x_axis = st.selectbox("X-Axis (Categorical)", cat_cols)
            y_axis = st.selectbox("Y-Axis (Numeric)", num_cols)
            if st.button("Generate Chart"):
                fig = px.bar(df, x=x_axis, y=y_axis)
                st.plotly_chart(fig)
                
        elif chart_type == "Histogram":
            x_axis = st.selectbox("Column", num_cols)
            if st.button("Generate Chart"):
                fig = px.histogram(df, x=x_axis)
                st.plotly_chart(fig)
                
        elif chart_type == "Box Plot":
            y_axis = st.selectbox("Column (Numeric)", num_cols)
            x_axis = st.selectbox("Group By (Optional)", ["None"] + cat_cols)
            if st.button("Generate Chart"):
                if x_axis == "None":
                    fig = px.box(df, y=y_axis)
                else:
                    fig = px.box(df, x=x_axis, y=y_axis)
                st.plotly_chart(fig)
                
        elif chart_type == "Correlation Heatmap":
            if st.button("Generate Chart"):
                corr = df[num_cols].corr()
                fig = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale='RdBu_r')
                st.plotly_chart(fig)
    else:
        st.warning("Please upload a dataset first.")

elif choice == "🧠  Machine Learning":
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import mean_squared_error, accuracy_score, classification_report, r2_score
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    from sklearn.linear_model import LinearRegression, LogisticRegression
    import xgboost as xgb
    st.title("🧠 Machine Learning")
    if st.session_state.clean_df is not None:
        df = st.session_state.clean_df
        
        target_col = st.selectbox("Select Target Variable", df.columns)
        features = df.drop(columns=[target_col]).columns.tolist()
        selected_features = st.multiselect("Select Features", features, default=features)
        
        task_type = st.radio("Select Task Type", ["Regression", "Classification"])
        
        test_size = st.slider("Test Size Ratio", 0.1, 0.5, 0.2)
        
        model_choice = st.selectbox("Select Algorithm", ["Random Forest", "XGBoost", "Linear/Logistic Regression"])
        
        if not selected_features:
            st.error("Please select at least one feature.")
        else:
            X = df[selected_features]
            y = df[target_col]
            
            has_missing = X.isnull().sum().sum() > 0 or y.isnull().sum() > 0
            has_categorical = not X.select_dtypes(include=['object', 'category']).empty
            
            if has_missing:
                st.warning("⚠️ Your dataset contains missing values. Click 'Auto Clean' to fill them using recommended methods.")
                if st.button("Auto Clean Data"):
                    for col in df.columns:
                        if df[col].dtype in ['int64', 'float64']:
                            df[col] = df[col].fillna(df[col].median())
                        else:
                            if not df[col].mode().empty:
                                df[col] = df[col].fillna(df[col].mode()[0])
                    st.session_state.clean_df = df
                    st.rerun()
                    
            if has_categorical and not has_missing:
                st.warning("⚠️ Your dataset contains categorical (text) features. Machine learning models require numbers. Click 'Auto Encode' to fix this.")
                if st.button("Auto Encode Features"):
                    le = LabelEncoder()
                    cat_cols = df.select_dtypes(include=['object', 'category']).columns
                    for col in cat_cols:
                        df[col] = le.fit_transform(df[col].astype(str))
                    st.session_state.clean_df = df
                    st.rerun()

            if not has_missing and not has_categorical:
                if st.button("Train Model"):
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
                    
                    st.session_state.target_col = target_col
                    st.session_state.task_type = task_type
                    st.session_state.X_train = X_train
                    st.session_state.X_test = X_test
                    st.session_state.y_test = y_test
                    st.session_state.features = selected_features
                    
                    with st.spinner("Training model..."):
                        if task_type == "Regression":
                            if model_choice == "Random Forest":
                                model = RandomForestRegressor(random_state=42)
                            elif model_choice == "XGBoost":
                                model = xgb.XGBRegressor(random_state=42)
                            else:
                                model = LinearRegression()
                        else:
                            if model_choice == "Random Forest":
                                model = RandomForestClassifier(random_state=42)
                            elif model_choice == "XGBoost":
                                model = xgb.XGBClassifier(random_state=42)
                            else:
                                model = LogisticRegression(max_iter=1000)
                        
                        model.fit(X_train, y_train)
                        st.session_state.model = model
                        
                        y_pred = model.predict(X_test)
                        st.session_state.y_pred = y_pred
                        
                        st.success("Model trained successfully!")
                        st.write("### Model Performance")
                        
                        if task_type == "Regression":
                            mse = mean_squared_error(y_test, y_pred)
                            r2 = r2_score(y_test, y_pred)
                            st.write(f"**Mean Squared Error:** {mse:.4f}")
                            st.write(f"**R2 Score:** {r2:.4f}")
                        else:
                            acc = accuracy_score(y_test, y_pred)
                            st.write(f"**Accuracy:** {acc:.4f}")
                            st.text("Classification Report:")
                            st.text(classification_report(y_test, y_pred))
    else:
        st.warning("Please upload a dataset first.")

elif choice == "⚖️  Model Comparison":
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error, accuracy_score, r2_score
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    from sklearn.linear_model import LinearRegression, LogisticRegression
    import xgboost as xgb
    import plotly.express as px
    st.title("⚖️ Model Comparison")
    if st.session_state.clean_df is not None and st.session_state.target_col is not None:
        df = st.session_state.clean_df
        target_col = st.session_state.target_col
        task_type = st.session_state.task_type
        
        X = df[st.session_state.features]
        y = df[target_col]
        
        has_missing = X.isnull().sum().sum() > 0 or y.isnull().sum() > 0
        has_categorical = not X.select_dtypes(include=['object', 'category']).empty
        
        if has_missing:
            st.error("⚠️ Dataset has missing values. Please go to the 'Machine Learning' section and auto-clean it.")
        elif has_categorical:
            st.error("⚠️ Dataset has categorical values. Please go to the 'Machine Learning' section and auto-encode it.")
        else:
            if st.button("Run Model Comparison"):
                with st.spinner("Comparing models..."):
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                    
                    results = []
                    
                    if task_type == "Regression":
                        models = {
                            "Linear Regression": LinearRegression(),
                            "Random Forest": RandomForestRegressor(random_state=42),
                            "XGBoost": xgb.XGBRegressor(random_state=42)
                        }
                        for name, m in models.items():
                            m.fit(X_train, y_train)
                            preds = m.predict(X_test)
                            results.append({"Model": name, "R2 Score": r2_score(y_test, preds), "MSE": mean_squared_error(y_test, preds)})
                    else:
                        models = {
                            "Logistic Regression": LogisticRegression(max_iter=1000),
                            "Random Forest": RandomForestClassifier(random_state=42),
                            "XGBoost": xgb.XGBClassifier(random_state=42)
                        }
                        for name, m in models.items():
                            m.fit(X_train, y_train)
                            preds = m.predict(X_test)
                            results.append({"Model": name, "Accuracy": accuracy_score(y_test, preds)})
                    
                    res_df = pd.DataFrame(results)
                    st.dataframe(res_df)
                    
                    if task_type == "Regression":
                        fig = px.bar(res_df, x="Model", y="R2 Score", title="Model R2 Score Comparison")
                    else:
                        fig = px.bar(res_df, x="Model", y="Accuracy", title="Model Accuracy Comparison")
                    st.plotly_chart(fig)
    else:
        st.warning("Please train a model first in the Machine Learning module.")

elif choice == "🎯  Predictions":
    st.title("🎯 Predictions")
    if st.session_state.model is not None:
        st.write("Enter values for features to get a prediction:")
        
        input_data = {}
        for col in st.session_state.features:
            input_data[col] = st.number_input(f"Enter {col}", value=0.0)
            
        if st.button("Predict"):
            input_df = pd.DataFrame([input_data])
            pred = st.session_state.model.predict(input_df)
            st.success(f"### Predicted Value: {pred[0]}")
    else:
        st.warning("Please train a model first in the Machine Learning module.")

elif choice == "🔍  Explainable AI":
    import shap
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    import xgboost as xgb
    st.title("🔍 Explainable AI (SHAP)")
    if st.session_state.model is not None:
        if st.button("Generate SHAP Explanations"):
            with st.spinner("Calculating SHAP values (this may take a moment)..."):
                try:
                    model = st.session_state.model
                    X_train = st.session_state.X_train.sample(min(100, len(st.session_state.X_train)))
                    X_test_sample = st.session_state.X_test.sample(min(20, len(st.session_state.X_test)))
                    
                    if isinstance(model, (RandomForestRegressor, RandomForestClassifier, xgb.XGBRegressor, xgb.XGBClassifier)):
                        explainer = shap.TreeExplainer(model)
                        shap_values = explainer.shap_values(X_test_sample)
                        
                        st.write("### SHAP Summary Plot")
                        import matplotlib.pyplot as plt
                        fig, ax = plt.subplots()
                        if isinstance(shap_values, list): # For classification
                            shap.summary_plot(shap_values[1], X_test_sample, show=False)
                        elif len(np.shape(shap_values)) == 3: # For classification in newer shap version
                            shap.summary_plot(shap_values[:, :, 1], X_test_sample, show=False)
                        else:
                            shap.summary_plot(shap_values, X_test_sample, show=False)
                        st.pyplot(fig)
                    else:
                        explainer = shap.KernelExplainer(model.predict, X_train)
                        shap_values = explainer.shap_values(X_test_sample)
                        
                        st.write("### SHAP Summary Plot")
                        import matplotlib.pyplot as plt
                        fig, ax = plt.subplots()
                        shap.summary_plot(shap_values, X_test_sample, show=False)
                        st.pyplot(fig)
                except Exception as e:
                    st.error(f"Error generating SHAP explanation for this model type: {e}")
    else:
        st.warning("Please train a model first.")

elif choice == "💡  AI Insights":
    st.title("💡 AI Insight Generator")
    st.write("Auto-generates summary insights based on your EDA and ML results.")
    
    if st.session_state.clean_df is not None:
        df = st.session_state.clean_df
        insights = []
        insights.append(f"- Dataset has **{df.shape[0]}** rows and **{df.shape[1]}** columns.")
        
        num_cols = df.select_dtypes(include=np.number).columns
        if len(num_cols) > 1:
            corr_mat = df[num_cols].corr()
            corr_mat_unstacked = corr_mat.unstack()
            corr_mat_unstacked = corr_mat_unstacked[corr_mat_unstacked != 1.0]
            if len(corr_mat_unstacked) > 0:
                max_corr_idx = corr_mat_unstacked.idxmax()
                max_corr = corr_mat_unstacked.max()
                insights.append(f"- High correlation ({max_corr:.2f}) observed between **{max_corr_idx[0]}** and **{max_corr_idx[1]}**.")
                
        if st.session_state.model is not None:
            insights.append(f"- A **{st.session_state.task_type}** model was trained to predict **{st.session_state.target_col}**.")
            
            if hasattr(st.session_state.model, 'feature_importances_'):
                importances = st.session_state.model.feature_importances_
                top_feature = st.session_state.features[np.argmax(importances)]
                insights.append(f"- The most important feature for prediction is **{top_feature}**.")
        
        st.markdown("### 📊 Automated Insights")
        for ins in insights:
            st.markdown(ins)
    else:
        st.warning("Please upload a dataset first.")

elif choice == "📄  PDF Report":
    from fpdf import FPDF
    from sklearn.metrics import r2_score, accuracy_score
    st.title("📄 PDF Report Generation")
    st.write("Generate a simple PDF report summarizing the project.")
    
    if st.session_state.clean_df is not None and st.session_state.model is not None:
        if st.button("Generate PDF Report"):
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", size=15, style='B')
            pdf.cell(200, 10, txt="AI Data Scientist Project Report", ln=1, align='C')
            
            pdf.set_font("Arial", size=12)
            pdf.ln(10)
            
            pdf.cell(200, 10, txt=f"Dataset Shape: {st.session_state.clean_df.shape}", ln=1)
            pdf.cell(200, 10, txt=f"Target Variable: {st.session_state.target_col}", ln=1)
            pdf.cell(200, 10, txt=f"Task Type: {st.session_state.task_type}", ln=1)
            
            if st.session_state.task_type == "Regression":
                r2 = r2_score(st.session_state.y_test, st.session_state.y_pred)
                pdf.cell(200, 10, txt=f"Model Performance (R2 Score): {r2:.4f}", ln=1)
            else:
                acc = accuracy_score(st.session_state.y_test, st.session_state.y_pred)
                pdf.cell(200, 10, txt=f"Model Performance (Accuracy): {acc:.4f}", ln=1)
                
            pdf_output = bytes(pdf.output())
            st.download_button(label="Download PDF Report", data=pdf_output, file_name="Data_Science_Report.pdf", mime="application/pdf")
            st.success("PDF Report is ready for download!")
    else:
        st.warning("Please complete data processing and model training first.")

elif choice == "⬇️  Download Results":
    st.title("⬇️ Download Results")
    
    if st.session_state.clean_df is not None:
        csv = st.session_state.clean_df.to_csv(index=False)
        st.download_button("Download Cleaned Dataset (CSV)", data=csv, file_name="cleaned_dataset.csv", mime="text/csv")
        
    if st.session_state.y_pred is not None:
        res_df = st.session_state.X_test.copy()
        res_df['Actual'] = st.session_state.y_test
        res_df['Predicted'] = st.session_state.y_pred
        
        csv_pred = res_df.to_csv(index=False)
        st.download_button("Download Predictions on Test Set", data=csv_pred, file_name="test_predictions.csv", mime="text/csv")
        
    if st.session_state.model is not None:
        st.write("To save the trained model, you can serialize it using `pickle`.")
        model_bytes = pickle.dumps(st.session_state.model)
        st.download_button("Download Trained Model (.pkl)", data=model_bytes, file_name="trained_model.pkl", mime="application/octet-stream")

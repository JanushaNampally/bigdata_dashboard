import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import io
import base64
import time
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from ydata_profiling import ProfileReport
from streamlit.components.v1 import html

# Register Unicode font
pdfmetrics.registerFont(UnicodeCIDFont('HeiseiKakuGo-W5'))

# -------------------------------------------------------
# APP CONFIG
# -------------------------------------------------------
st.set_page_config(page_title="Big Data Analytics Dashboard", layout="wide")

# -------------------------------------------------------
# AUTHENTICATION
# -------------------------------------------------------
USER_CREDENTIALS = {"DataNotDrama": "IMakeBigDataCry"}

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("🔐 Login to Big Data Dashboard")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if username in USER_CREDENTIALS and USER_CREDENTIALS[username] == password:
            st.session_state.authenticated = True
            st.success("✅ Login successful!")
            st.rerun()
        else:
            st.error("❌ Invalid username or password")
    st.stop()

# -------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------
st.sidebar.title("🎛️ Dashboard Controls")

theme = st.sidebar.radio("Choose Theme", ["Light Mode", "Dark Mode"])
if theme == "Dark Mode":
    st.markdown("""
        <style>
            .stApp, .main {
                background-color: #0d1117 !important;
                color: #ffffff !important;
            }
            section[data-testid="stSidebar"] {
                background-color: #161b22 !important;
                color: white !important;
            }
        </style>
    """, unsafe_allow_html=True)

page = st.sidebar.radio("Navigate", ["🏠 Overview", "📈 Visualization", "🤖 ML Insights", "📘 Profiling"])
st.sidebar.markdown("---")
if st.sidebar.button("🚪 Logout"):
    st.session_state.authenticated = False
    st.rerun()

# -------------------------------------------------------
# HEADER
# -------------------------------------------------------
st.markdown("<h1 style='text-align:center;'>📊 Big Data Analytics Dashboard</h1>", unsafe_allow_html=True)
st.caption("Analyze, visualize, and explore massive datasets — powered by Streamlit, Plotly, and AI insights.")

# -------------------------------------------------------
# DATASET HANDLING
# -------------------------------------------------------
uploaded_file = st.file_uploader("📂 Upload your CSV file", type=["csv"])

@st.cache_data
def generate_big_data(rows=50000):
    np.random.seed(42)
    countries = ["USA", "India", "Germany", "China", "Brazil", "UK", "Canada", "France", "Australia", "Japan"]
    products = ["Laptop", "Phone", "Tablet", "Headphones", "Camera", "Smartwatch"]
    years = list(range(2015, 2025))
    regions = ["North America", "Asia", "Europe", "South America"]

    data = {
        "TransactionID": range(1, rows + 1),
        "Country": np.random.choice(countries, rows),
        "Region": np.random.choice(regions, rows),
        "Product": np.random.choice(products, rows),
        "Year": np.random.choice(years, rows),
        "UnitsSold": np.random.randint(1, 1000, rows),
        "UnitPrice": np.random.uniform(50, 1500, rows).round(2)
    }
    df = pd.DataFrame(data)
    df["TotalRevenue"] = (df["UnitsSold"] * df["UnitPrice"]).round(2)
    df["Profit"] = (df["TotalRevenue"] * np.random.uniform(0.05, 0.3, rows)).round(2)
    df["Date"] = pd.date_range(start="2020-01-01", periods=len(df), freq="H")
    return df

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("✅ Custom dataset loaded successfully!")
else:
    st.info("⚙️ No file uploaded — generating synthetic dataset (~50,000 rows)...")
    df = generate_big_data(50000)
    st.success("✅ Synthetic dataset generated successfully!")

# -------------------------------------------------------
# UNIVERSAL AI SUMMARY
# -------------------------------------------------------
def generate_ai_summary(df):
    summary = f"The dataset has **{df.shape[0]} rows** and **{df.shape[1]} columns**. "
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    if numeric_cols:
        max_col = df[numeric_cols].mean().idxmax()
        summary += f"Highest mean value: **{max_col}** ({df[max_col].mean():.2f}). "
    if categorical_cols:
        for col in categorical_cols[:2]:
            summary += f"Top {col}: {', '.join(df[col].astype(str).value_counts().head(3).index)}. "
    date_col = next((c for c in df.columns if 'date' in c.lower() or 'time' in c.lower()), None)
    if date_col:
        summary += f"Detected date/time column **{date_col}**, good for trend analysis. "
    summary += "✅ Ready for visualization and ML insights."
    return summary

# -------------------------------------------------------
# KPI CARDS
# -------------------------------------------------------
st.subheader("📈 Key Performance Indicators")
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
col1, col2, col3 = st.columns(3)
col1.metric("🧾 Total Records", f"{len(df):,}")
col2.metric("📦 Numeric Columns", str(len(numeric_cols)))
col3.metric("📈 Mean Value", f"{df[numeric_cols].mean().mean():.2f}" if numeric_cols else "N/A")

# -------------------------------------------------------
# PAGE 1 — OVERVIEW
# -------------------------------------------------------
if page == "🏠 Overview":
    st.markdown("### 🔍 Data Preview")
    st.dataframe(df.head(), use_container_width=True)
    st.markdown("### 🧮 Summary Statistics")
    st.dataframe(df.describe())
    st.markdown("### 🧠 AI Insight Summary")
    st.info(generate_ai_summary(df))

# -------------------------------------------------------
# PAGE 2 — VISUALIZATION
# -------------------------------------------------------
elif page == "📈 Visualization":
    st.subheader("📊 Data Visualization")
    all_cols = df.columns.tolist()
    x_axis = st.selectbox("X-axis", all_cols, index=0)
    y_axis = st.selectbox("Y-axis", all_cols, index=1 if len(all_cols) > 1 else 0)
    chart_type = st.radio("Chart Type", ["Bar", "Line", "Scatter"])
    if chart_type == "Bar":
        fig = px.bar(df, x=x_axis, y=y_axis)
    elif chart_type == "Line":
        fig = px.line(df, x=x_axis, y=y_axis)
    else:
        fig = px.scatter(df, x=x_axis, y=y_axis)
    st.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------------
# PAGE 3 — ML INSIGHTS
# -------------------------------------------------------
elif page == "🤖 ML Insights":
    st.subheader("🤖 Machine Learning Insights")
    num_cols = df.select_dtypes(include=[np.number]).columns
    if len(num_cols) < 2:
        st.warning("⚠️ Not enough numeric columns for model training.")
    else:
        target = st.selectbox("Select Target Column", num_cols)
        features = [c for c in num_cols if c != target]
        X, y = df[features], df[target]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        model = RandomForestRegressor()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        st.success(f"✅ Model trained successfully! R² Score: {r2_score(y_test, preds):.2f}")

# -------------------------------------------------------
# PAGE 4 — PROFILING
# -------------------------------------------------------
elif page == "📘 Profiling":
    st.subheader("📘 Generate Profiling Reports")

    # HTML Report
    if st.button("🧾 Generate HTML Report"):
        with st.spinner("Generating HTML report..."):
            profile = ProfileReport(df, explorative=True)
            profile.to_file("report.html")
            with open("report.html", "r", encoding="utf-8") as f:
                html(f.read(), height=600)
            with open("report.html", "rb") as f:
                st.download_button("⬇️ Download HTML Report", f, "report.html")

    # PDF Report
    if st.button("📄 Generate PDF Summary Report"):
        with st.spinner("Creating PDF report..."):
            pdf_file = "BigData_Report.pdf"
            doc = SimpleDocTemplate(pdf_file, pagesize=A4)
            styles = getSampleStyleSheet()
            elements = [
                Paragraph("📊 Big Data Analytics Report", styles["Title"]),
                Spacer(1, 20),
                Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"]),
                Spacer(1, 10),
                Paragraph(generate_ai_summary(df), styles["Normal"])
            ]
            doc.build(elements)
            with open(pdf_file, "rb") as f:
                st.download_button("📥 Download PDF Report", f, file_name=pdf_file)

# -------------------------------------------------------
# DOWNLOAD DATA
# -------------------------------------------------------
st.markdown("---")
csv = df.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download Dataset as CSV", csv, "dataset.csv", "text/csv")

st.caption("Built with ❤️ using Streamlit, Plotly, Pandas & YData Profiling | © 2025 BigData Vision 🚀")

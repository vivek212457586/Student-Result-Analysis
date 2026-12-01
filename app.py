import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(
    page_title="Student Result Analysis",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Professional styling ----------
st.markdown("""
<style>
    .main {background-color: #f5f7fb;}
    [data-testid="stSidebar"] {background: #12213a;}
    [data-testid="stSidebar"] * {color: #ffffff !important;}
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: white; padding: 18px 18px 14px 18px;
        border-radius: 14px; border: 1px solid #e8edf5;
        box-shadow: 0 3px 12px rgba(20,40,80,.05);
    }
    .hero {
        background: linear-gradient(110deg,#142b4a,#2764a5);
        padding: 25px 28px; border-radius: 18px; color: white;
        margin-bottom: 20px;
    }
    .hero h1 {color:white; margin:0; font-size: 30px;}
    .hero p {color:#e5efff; margin:7px 0 0 0;}
    .section-title {font-size:21px; font-weight:700; color:#183153; margin:12px 0;}
    .small-note {color:#64748b; font-size:13px;}
</style>
""", unsafe_allow_html=True)

# ---------- Sample data ----------
@st.cache_data
def make_sample_data():
    rng = np.random.default_rng(12)
    n = 100
    study = rng.uniform(1, 8, n)
    attendance = rng.uniform(55, 100, n)
    base = 20 + study * 6.2 + attendance * 0.22 + rng.normal(0, 7, n)
    avg = np.clip(base, 0, 100)
    math = np.clip(avg + rng.normal(0, 7, n), 0, 100)
    science = np.clip(avg + rng.normal(0, 6, n), 0, 100)
    english = np.clip(avg + rng.normal(0, 8, n), 0, 100)
    names = [f"Student {i:03d}" for i in range(1, n + 1)]
    df = pd.DataFrame({
        "student_id": [f"STU{i:03d}" for i in range(1, n + 1)],
        "name": names,
        "study_hours": np.round(study, 1),
        "attendance": np.round(attendance, 1),
        "math": np.round(math, 1),
        "science": np.round(science, 1),
        "english": np.round(english, 1)
    })
    return df

def prepare_data(raw):
    df = raw.copy()
    required = ["name", "study_hours", "attendance", "math", "science", "english"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("CSV mein ye columns missing hain: " + ", ".join(missing))
    for col in ["study_hours", "attendance", "math", "science", "english"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=required).copy()
    for col in ["attendance", "math", "science", "english"]:
        df[col] = df[col].clip(0, 100)
    df["study_hours"] = df["study_hours"].clip(0, 24)
    df["average"] = df[["math", "science", "english"]].mean(axis=1).round(1)
    df["result"] = np.where(df["average"] >= 40, "Pass", "Fail")
    if "student_id" not in df.columns:
        df.insert(0, "student_id", [f"STU{i:03d}" for i in range(1, len(df) + 1)])
    return df

# ---------- Sidebar ----------
st.sidebar.title("🎓 Student Analytics")
st.sidebar.caption("Academic Performance Dashboard")
uploaded = st.sidebar.file_uploader("Upload student CSV", type=["csv"])
st.sidebar.markdown("---")
st.sidebar.markdown("**Dashboard menu**")
st.sidebar.write("📊 Overview")
st.sidebar.write("👨‍🎓 Student Records")
st.sidebar.write("🤖 ML Prediction")
st.sidebar.markdown("---")
st.sidebar.caption("Demo project • Python + Machine Learning")

# ---------- Load data ----------
if uploaded is not None:
    try:
        raw_df = pd.read_csv(uploaded)
        df = prepare_data(raw_df)
        st.sidebar.success(f"{len(df)} records loaded")
    except Exception as e:
        st.error(f"CSV file read nahi hui: {e}")
        st.stop()
else:
    df = prepare_data(make_sample_data())
    st.sidebar.info("Sample dataset active")

if df.empty:
    st.warning("Valid student records nahi mile. CSV check karke dobara upload karein.")
    st.stop()

# ---------- Header ----------
st.markdown("""
<div class="hero">
  <h1>Student Result Analysis Dashboard</h1>
  <p>Student performance ko analyze karein, results compare karein aur ML se marks estimate karein.</p>
</div>
""", unsafe_allow_html=True)

# ---------- Filters ----------
f1, f2 = st.columns([1, 1])
with f1:
    result_filter = st.selectbox("Filter by result", ["All", "Pass", "Fail"])
with f2:
    min_attendance = st.slider("Minimum attendance (%)", 0, 100, 0)

filtered = df.copy()
if result_filter != "All":
    filtered = filtered[filtered["result"] == result_filter]
filtered = filtered[filtered["attendance"] >= min_attendance]

if filtered.empty:
    st.warning("Selected filters ke liye koi student record nahi mila.")
    st.stop()

# ---------- KPI cards ----------
total = len(filtered)
avg_marks = filtered["average"].mean()
highest = filtered["average"].max()
pass_count = (filtered["result"] == "Pass").sum()
pass_rate = pass_count / total * 100

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Students", f"{total}")
k2.metric("Average Marks", f"{avg_marks:.1f}/100")
k3.metric("Highest Average", f"{highest:.1f}/100")
k4.metric("Pass Percentage", f"{pass_rate:.1f}%")

st.markdown('<div class="section-title">Performance Overview</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)

with c1:
    subject_avg = filtered[["math", "science", "english"]].mean().reset_index()
    subject_avg.columns = ["Subject", "Average Marks"]
    fig = px.bar(subject_avg, x="Subject", y="Average Marks",
                 color="Subject", text_auto=".1f",
                 title="Average Marks by Subject",
                 template="plotly_white", range_y=[0, 100])
    fig.update_layout(showlegend=False, margin=dict(l=10,r=10,t=55,b=10))
    st.plotly_chart(fig, use_container_width=True)

with c2:
    result_counts = filtered["result"].value_counts().rename_axis("Result").reset_index(name="Students")
    fig = px.pie(result_counts, names="Result", values="Students",
                 title="Pass vs Fail Distribution", hole=.55,
                 color="Result", color_discrete_map={"Pass":"#16a36a","Fail":"#e05a67"})
    fig.update_layout(margin=dict(l=10,r=10,t=55,b=10))
    st.plotly_chart(fig, use_container_width=True)

c3, c4 = st.columns(2)
with c3:
    fig = px.histogram(filtered, x="average", nbins=12,
                       title="Student Average Marks Distribution",
                       labels={"average":"Average Marks"},
                       template="plotly_white")
    fig.update_layout(margin=dict(l=10,r=10,t=55,b=10))
    st.plotly_chart(fig, use_container_width=True)
with c4:
    fig = px.scatter(filtered, x="study_hours", y="average",
                     color="result", hover_name="name",
                     title="Study Hours vs Average Marks",
                     labels={"study_hours":"Daily Study Hours","average":"Average Marks"},
                     template="plotly_white",
                     color_discrete_map={"Pass":"#16a36a","Fail":"#e05a67"})
    fig.update_layout(margin=dict(l=10,r=10,t=55,b=10))
    st.plotly_chart(fig, use_container_width=True)

# ---------- Student records ----------
st.markdown('<div class="section-title">Student Records</div>', unsafe_allow_html=True)
search = st.text_input("Search student by name or ID")
records = filtered.copy()
if search:
    records = records[
        records["name"].astype(str).str.contains(search, case=False, na=False) |
        records["student_id"].astype(str).str.contains(search, case=False, na=False)
    ]
display_cols = ["student_id", "name", "study_hours", "attendance", "math", "science", "english", "average", "result"]
st.dataframe(records[display_cols].sort_values("average", ascending=False),
             use_container_width=True, hide_index=True)
csv_data = records[display_cols].to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download displayed results", csv_data,
                   "student_analysis_results.csv", "text/csv")

# ---------- Machine Learning ----------
st.markdown('<div class="section-title">Machine Learning: Marks Prediction</div>', unsafe_allow_html=True)
st.write("Model study hours aur attendance ke pattern se student ke expected average marks estimate karta hai.")

if len(df) < 5:
    st.info("ML model train karne ke liye kam se kam 5 valid student records upload karein.")
else:
    X = df[["study_hours", "attendance"]]
    y = df["average"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions) if len(y_test) > 1 else 0

    m1, m2 = st.columns(2)
    m1.metric("Model Mean Absolute Error", f"{mae:.1f} marks")
    m2.metric("Model R² Score", f"{r2:.2f}")

    p1, p2 = st.columns(2)
    with p1:
        study_input = st.slider("Daily study hours", 0.0, 12.0, 4.0, 0.5)
    with p2:
        attendance_input = st.slider("Expected attendance (%)", 0, 100, 80, 1)

    predicted = float(model.predict(pd.DataFrame({
        "study_hours": [study_input],
        "attendance": [attendance_input]
    }))[0])
    predicted = float(np.clip(predicted, 0, 100))
    st.success(f"Estimated average marks: **{predicted:.1f} / 100**")
    st.caption("Prediction ek estimate hai. Real marks teaching quality, exam difficulty aur kai doosre factors par bhi depend karte hain.")

# ---------- Footer ----------
st.markdown("---")
st.markdown(
    "<p class='small-note'>Student Result Analysis Dashboard | Built with Python, Streamlit, Pandas, Plotly & Scikit-learn</p>",
    unsafe_allow_html=True
)

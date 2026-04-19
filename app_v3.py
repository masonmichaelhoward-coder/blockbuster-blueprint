import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import time

# --- Load Models ---
@st.cache_resource
def load_assets():
    roi_model = joblib.load('xgb_roi_model.joblib')
    rating_model = joblib.load('xgb_rating_model.joblib')
    scaler = joblib.load('minmax_scaler.joblib')
    return roi_model, rating_model, scaler

xgb_roi_model, xgb_rating_model, scaler = load_assets()

# UPDATED: All 19 genres expected by the XGBoost model
GENRE_LIST = [
    'Action', 'Adventure', 'Animation', 'Comedy', 'Crime', 'Documentary', 
    'Drama', 'Family', 'Fantasy', 'History', 'Horror', 'Music', 'Mystery', 
    'Romance', 'Science Fiction', 'TV Movie', 'Thriller', 'War', 'Western'
]

# --- UI Layout ---
st.title("The Blockbuster Blueprint")
st.subheader("AI Studio Executive - Movie Pitch Simulator")

st.sidebar.header("🎬 Pre-Production Parameters")
budget = st.sidebar.number_input("Proposed Budget ($)", min_value=1000000, max_value=500000000, value=50000000)
runtime = st.sidebar.slider("Target Runtime (Minutes)", min_value=60, max_value=240, value=120)
release_month = st.sidebar.selectbox("Target Release Month", range(1, 13), format_func=lambda x: pd.to_datetime(f"2026-{x}-01").strftime('%B'))
popularity_score = st.sidebar.slider("Cast Popularity Score", min_value=0.0, max_value=200.0, value=50.0)
selected_genres = st.sidebar.multiselect("Select Genres (Up to 3)", GENRE_LIST, default=['Action'])

# --- Prediction Engine ---
if st.button("🚀 Analyze Pitch"):
    progress_text = "AI Executive evaluating market trends..."
    my_bar = st.progress(0, text=progress_text)
    for percent_complete in range(100):
        time.sleep(0.01)
        my_bar.progress(percent_complete + 1, text=progress_text)
    time.sleep(0.5)
    my_bar.empty()

    # Data formatting
    input_dict = {'budget': budget, 'runtime': runtime, 'popularity_score': popularity_score, 'release_month': release_month}
    for genre in GENRE_LIST:
        input_dict[genre] = 1 if genre in selected_genres else 0

    input_df = pd.DataFrame([input_dict])
    input_df[['budget', 'popularity_score']] = scaler.transform(input_df[['budget', 'popularity_score']])
    core_features = ['budget', 'runtime', 'popularity_score', 'release_month']

    # This now perfectly matches the 23 columns the model trained on
    input_df = input_df[core_features + GENRE_LIST]

    # Predictions
    pred_roi = xgb_roi_model.predict(input_df)[0]
    pred_rating = xgb_rating_model.predict(input_df)[0]
    pred_revenue = budget * (1 + (pred_roi / 100))

    # Results Display
    st.success("Analysis Complete!")
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted ROI", f"{pred_roi:.2f}%")
    col2.metric("Audience Rating", f"{pred_rating:.1f}/10")
    col3.metric("Projected Revenue", f"${pred_revenue:,.0f}")

    fig = go.Figure(go.Waterfall(
        measure=["relative", "relative", "total"],
        x=["Budget", "Profit/Loss", "Total Revenue"],
        y=[-budget, (pred_revenue - budget), pred_revenue],
        text=[f"-${budget:,.0f}", f"${(pred_revenue - budget):,.0f}", f"${pred_revenue:,.0f}"],
        textposition="outside"
    ))
    st.plotly_chart(fig, use_container_width=True)

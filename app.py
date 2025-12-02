
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import shap

# Load model
with open("rf_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load model columns (one-hot encoded)
with open("model_columns.json", "r") as f:
    model_columns = json.load(f)

# Load original feature list
with open("feature_columns.json", "r") as f:
    feature_columns = json.load(f)

st.set_page_config(page_title="Netflix Churn Prediction", page_icon="📺", layout="wide")
st.title("📺 Netflix Customer Churn Prediction")

# ----------------------
# User Inputs
# ----------------------
st.subheader("Customer Information")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 10, 80, 25)
    gender = st.selectbox("Gender", ["Male", "Female", "Other"])
    country = st.selectbox("Country", ["USA", "UK", "Canada", "Germany", "India", "Brazil"])

with col2:
    subscription_type = st.selectbox("Subscription Type", ["Basic", "Standard", "Premium"])
    favorite_genre = st.selectbox("Favorite Genre", 
                                  ["Action", "Comedy", "Documentary", "Drama", "Horror", "Romance", "Sci-Fi"])
    device_type = st.selectbox("Device Type", ["Mobile", "Tablet", "Laptop", "Smart TV"])

hours_per_week = st.slider("Hours Watched Per Week", 0, 60, 10)
monthly_spend = st.slider("Monthly Spend ($)", 5, 50, 15)
movies_watched = st.slider("Movies Watched", 0, 500, 50)
support_tickets = st.slider("Support Tickets", 0, 20, 1)
plan_changes = st.slider("Plan Changes", 0, 10, 1)
last_login_days = st.slider("Days Since Last Login", 0, 30, 5)

# ----------------------
# Convert Input → DataFrame
# ----------------------
data = {
    "age": age,
    "monthly_spend": monthly_spend,
    "hours_per_week": hours_per_week,
    "movies_watched": movies_watched,
    "support_tickets": support_tickets,
    "plan_changes": plan_changes,
    "last_login_days": last_login_days,
    "gender": gender,
    "country": country,
    "subscription_type": subscription_type,
    "favorite_genre": favorite_genre,
    "device_type": device_type
}

df_input = pd.DataFrame([data])

# One-hot encoding (same as training)
df_input = pd.get_dummies(df_input)

# Align columns to model
df_input = df_input.reindex(columns=model_columns, fill_value=0)

# ----------------------
# Prediction
# ----------------------
if st.button("Predict"):
    pred = model.predict(df_input)[0]
    prob = model.predict_proba(df_input)[0][1]

    st.subheader("Prediction")
    if pred == 1:
        st.error(f"❌ Customer Likely to CHURN (Probability: {prob:.2f})")
    else:
        st.success(f"✅ Customer Likely to STAY (Probability: {prob:.2f})")



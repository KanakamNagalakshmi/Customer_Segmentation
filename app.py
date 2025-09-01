# -*- coding: utf-8 -*-
"""
Created on Mon Aug 18 18:32:52 2025

@author: user
"""
import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt

# Load model and scaler
kmeans = joblib.load("kmeans.pkl")
scaler = joblib.load("scaler.pkl")

# Load training data (scaled)
X_scaled = np.load("X_scaled.npy")

# --- Streamlit inputs ---
st.title("Customer Segmentation with KMeans")

age = st.number_input("Enter Age:", min_value=18, max_value=100, value=40)
income = st.number_input("Enter Income:", min_value=1000, max_value=200000, value=60000)
spending = st.number_input("Enter Total_Spending:", min_value=0, max_value=100000, value=5000)
web_purchases = st.number_input("Enter NumWebPurchases:", min_value=0, max_value=50, value=8)
deals_purchases = st.number_input("Enter NumDealsPurchases:", min_value=0, max_value=50, value=3)
store_purchases = st.number_input("Enter NumStorePurchases:", min_value=0, max_value=50, value=5)

if st.button("Predict Cluster"):
    new_customer = np.array([[age, income, spending, web_purchases, deals_purchases, store_purchases]])
    new_customer_scaled = scaler.transform(new_customer)

    cluster = kmeans.predict(new_customer_scaled)[0]

    st.success(f"✅ This customer belongs to **Cluster {cluster}**")

    # --- Visualization ---
    fig, ax = plt.subplots()
    scatter = ax.scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans.labels_, cmap="viridis", alpha=0.5)
    ax.scatter(new_customer_scaled[0, 0], new_customer_scaled[0, 1], c="red", s=200, marker="X", label="New Customer")
    ax.set_title("Customer Segmentation (first 2 PCA features)")
    ax.legend()
    st.pyplot(fig)

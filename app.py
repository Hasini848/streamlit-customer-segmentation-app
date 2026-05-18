import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import plotly.express as px

# -------------------- TITLE --------------------
st.title("Product Grouping Segmentation (Budget vs Premium)")

st.markdown("### Customer Segmentation using K-Means Clustering")
st.markdown("Segments customers into Budget and Premium based on purchasing behavior.")

# -------------------- LOAD DATA --------------------
df = pd.read_csv("data.csv", encoding='latin1')

# -------------------- FEATURE ENGINEERING --------------------
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

X = df.groupby('CustomerID').agg({
    'TotalPrice': 'sum',
    'Quantity': 'sum'
}).reset_index()

# -------------------- CLEANING --------------------
X_clean = X[['TotalPrice', 'Quantity']].copy()
X_clean = X_clean.replace([np.inf, -np.inf], np.nan)
X_clean = X_clean.fillna(0)
X_clean = X_clean[(X_clean['TotalPrice'] >= 0) & (X_clean['Quantity'] >= 0)]

# -------------------- PREPROCESSING --------------------
X_log = np.log1p(X_clean)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_log)

# -------------------- MODEL --------------------
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
X_clean = X_clean.reset_index(drop=True)
X_clean['Cluster'] = kmeans.fit_predict(X_scaled)

# -------------------- LABELS --------------------
cluster_mean = X_clean.groupby('Cluster')['TotalPrice'].mean()
X_clean['Segment'] = X_clean['Cluster'].map(
    {cluster_mean.idxmin(): 'Budget', cluster_mean.idxmax(): 'Premium'}
)

# -------------------- DATA PREVIEW --------------------
st.subheader("Customer Data Preview")
st.write(X_clean.head())

# -------------------- METRICS --------------------
st.subheader("Key Metrics")

st.metric("Total Customers", len(X_clean))
st.metric("Budget Customers", len(X_clean[X_clean['Segment']=='Budget']))
st.metric("Premium Customers", len(X_clean[X_clean['Segment']=='Premium']))

# -------------------- FILTER --------------------
st.subheader("Filter Customers")

option = st.selectbox("Select Segment", ["All", "Budget", "Premium"])

if option != "All":
    filtered = X_clean[X_clean['Segment'] == option]
else:
    filtered = X_clean

st.write(filtered)

# -------------------- GRAPH --------------------
st.subheader("Customer Segmentation Graph")

fig = px.scatter(
    X_clean,
    x="Quantity",
    y="TotalPrice",
    color="Segment",
    title="Budget vs Premium Customers"
)

st.plotly_chart(fig)

# -------------------- SUCCESS --------------------
st.success("Segmentation Completed Successfully!")

# -------------------- USER INPUT PREDICTION --------------------
st.subheader("Predict Customer Segment")

quantity = st.number_input("Enter Quantity", min_value=0)
total_price = st.number_input("Enter Total Price", min_value=0.0)

if st.button("Predict Segment"):
    input_data = pd.DataFrame([[total_price, quantity]],
                              columns=["TotalPrice", "Quantity"])

    input_log = np.log1p(input_data)
    input_scaled = scaler.transform(input_log)

    cluster = kmeans.predict(input_scaled)[0]

    segment = "Budget" if cluster == cluster_mean.idxmin() else "Premium"

    st.success(f"Predicted Segment: {segment}")
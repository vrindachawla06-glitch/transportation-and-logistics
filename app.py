import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns
import re

st.title("🚕 Ride-Sharing Demand & Surge Pricing Analytics")

# -----------------------------
# 1. Generate Synthetic Dataset
# -----------------------------
def generate_data():
    np.random.seed(42)
    zones = ["Zone_A", "Zone_B", "Zone_C", "Zone_D", "Zone_E"]

    data = {
        "Trip_ID": range(1, 1001),
        "Zone": np.random.choice(zones, 1000),
        "Date": pd.date_range(start="2024-01-01", periods=1000, freq="H"),
        "Fare": np.random.normal(300, 80, 1000),
        "Surge_Multiplier": np.random.uniform(1, 3, 1000),
        "Trip_Distance_km": np.random.uniform(1, 15, 1000),
        "Driver_Availability": np.random.randint(1, 50, 1000),
        "Promo_Code": np.random.choice(["PROMO10-A", "PROMO20-B", "PROMO30-C"], 1000)
    }

    df = pd.DataFrame(data)
    df["Fare"] = df["Fare"].abs()
    return df


# -----------------------------
# Upload or Generate
# -----------------------------
uploaded_file = st.file_uploader("Upload Ride Dataset (CSV)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    df = generate_data()

st.subheader("Dataset Preview")
st.dataframe(df.head())

# -----------------------------
# Data Cleaning
# -----------------------------
st.subheader("Data Cleaning")

st.write("Missing Values:")
st.write(df.isnull().sum())

df.fillna(df.mean(numeric_only=True), inplace=True)
df.drop_duplicates(inplace=True)

st.write("Duplicates Removed. Current Shape:", df.shape)

# -----------------------------
# Data Transformation
# -----------------------------
st.subheader("Data Transformation")

df["Date"] = pd.to_datetime(df["Date"])
df["Hour"] = df["Date"].dt.hour
df["Day"] = df["Date"].dt.day_name()
df["Is_Weekend"] = df["Day"].isin(["Saturday", "Sunday"])

# -----------------------------
# Feature Engineering
# -----------------------------
st.subheader("Feature Engineering")

df["Demand"] = 1  # each row = 1 ride
df["Revenue"] = df["Fare"] * df["Surge_Multiplier"]

# -----------------------------
# Regex Extraction
# -----------------------------
st.subheader("Regex Extraction")

df["Promo_Number"] = df["Promo_Code"].str.extract(r'(\d+)')
st.write("Most Frequent Promo Number:")
st.write(df["Promo_Number"].value_counts().idxmax())

# -----------------------------
# Normalization
# -----------------------------
st.subheader("Normalization")

scaler = MinMaxScaler()
df["Normalized_Fare"] = scaler.fit_transform(df[["Fare"]])

st.write("Fare normalized between 0 and 1.")

# -----------------------------
# Business Question 1
# -----------------------------
st.subheader("1️⃣ Zones with Highest Surge")

zone_surge = df.groupby("Zone")["Surge_Multiplier"].mean().sort_values(ascending=False)
st.write(zone_surge)

fig1, ax1 = plt.subplots()
zone_surge.plot(kind="bar", ax=ax1)
st.pyplot(fig1)

# -----------------------------
# Business Question 2
# -----------------------------
st.subheader("2️⃣ Weekend vs Weekday Fare (T-Test)")

weekend = df[df["Is_Weekend"] == True]["Fare"]
weekday = df[df["Is_Weekend"] == False]["Fare"]

t_stat, p_value = stats.ttest_ind(weekend, weekday)

st.write("P-value:", p_value)

if p_value < 0.05:
    st.success("Weekend fares are significantly different.")
else:
    st.info("No significant difference in fares.")

# -----------------------------
# Business Question 3
# -----------------------------
st.subheader("3️⃣ Driver Availability Impact")

correlation = df["Driver_Availability"].corr(df["Surge_Multiplier"])
st.write("Correlation:", correlation)

fig2, ax2 = plt.subplots()
ax2.scatter(df["Driver_Availability"], df["Surge_Multiplier"])
ax2.set_xlabel("Driver Availability")
ax2.set_ylabel("Surge Multiplier")
st.pyplot(fig2)

# -----------------------------
# Business Question 4
# -----------------------------
st.subheader("4️⃣ Highest Demand Time Period")

hourly_demand = df.groupby("Hour")["Demand"].sum()
st.write(hourly_demand.sort_values(ascending=False).head())

fig3, ax3 = plt.subplots()
hourly_demand.plot(ax=ax3)
st.pyplot(fig3)

# -----------------------------
# Business Question 5
# -----------------------------
st.subheader("5️⃣ Zones Needing Better Driver Allocation")

overall_surge = df["Surge_Multiplier"].mean()
overall_driver = df["Driver_Availability"].mean()

zone_summary = df.groupby("Zone").agg({
    "Surge_Multiplier": "mean",
    "Driver_Availability": "mean"
})

problem_zones = zone_summary[
    (zone_summary["Surge_Multiplier"] > overall_surge) &
    (zone_summary["Driver_Availability"] < overall_driver)
]

st.write(problem_zones)

st.subheader("Final Business Insights")

st.markdown("""
- Zones at the top surge list experience frequent high pricing.
- If driver availability is negatively correlated with surge, allocation must improve.
- Peak demand hours indicate when more drivers are needed.
- Zones with high surge & low drivers require immediate intervention.
""")

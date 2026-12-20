
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "artifacts" / "best_model.joblib"
st.set_page_config(page_title="SuperKart Sales Predictor", page_icon="📈", layout="centered")
st.title("SuperKart Product-Store Sales Predictor")
st.write("Estimate sales for a product-store combination using the trained regression model.")

if not MODEL_PATH.exists():
    st.error("The trained model is missing. Run the training pipeline and include artifacts/best_model.joblib in the repository.")
    st.stop()

model = joblib.load(MODEL_PATH)
with st.form("sales_inputs"):
    st.subheader("Product details")
    col1, col2 = st.columns(2)
    with col1:
        weight = st.number_input("Product weight", min_value=0.0, value=12.0, step=0.1)
        area = st.number_input("Allocated display area", min_value=0.0, value=0.05, step=0.01, format="%.3f")
        mrp = st.number_input("Product MRP", min_value=0.0, value=150.0, step=1.0)
        sugar = st.selectbox("Sugar content", ["Low Sugar", "Regular", "No Sugar", "reg"])
        ptype = st.selectbox("Product type", [
            "Snack Foods", "Fruits and Vegetables", "Household", "Frozen Foods",
            "Dairy", "Canned", "Meat", "Baking Goods", "Health and Hygiene",
            "Soft Drinks", "Hard Drinks", "Breads", "Breakfast", "Seafood",
            "Starchy Foods", "Others"
        ])
    with col2:
        year = st.number_input("Store establishment year", min_value=1900, max_value=2100, value=2005, step=1)
        size = st.selectbox("Store size", ["Small", "Medium", "High"])
        city = st.selectbox("City tier", ["Tier 1", "Tier 2", "Tier 3"])
        store_type = st.selectbox("Store type", [
            "Departmental Store", "Supermarket Type1", "Supermarket Type2", "Food Mart"
        ])
    go = st.form_submit_button("Predict sales")

if go:
    row = pd.DataFrame([{
        "Product_Weight": weight,
        "Product_Sugar_Content": sugar,
        "Product_Allocated_Area": area,
        "Product_Type": ptype,
        "Product_MRP": mrp,
        "Store_Establishment_Year": year,
        "Store_Size": size,
        "Store_Location_City_Type": city,
        "Store_Type": store_type
    }])
    estimate = float(model.predict(row)[0])
    st.metric("Predicted product-store sales", f"{estimate:,.2f}")
    st.caption("This estimates sales for one product-store record; it is not a time-based weekly/monthly forecast.")

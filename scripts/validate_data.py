
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA_PATH = BASE / "data" / "SuperKart.csv"
EXPECTED = [
    "Product_Id", "Product_Weight", "Product_Sugar_Content",
    "Product_Allocated_Area", "Product_Type", "Product_MRP",
    "Store_Id", "Store_Establishment_Year", "Store_Size",
    "Store_Location_City_Type", "Store_Type", "Product_Store_Sales_Total"
]
sales = pd.read_csv(DATA_PATH)
missing = sorted(set(EXPECTED) - set(sales.columns))
if missing:
    raise SystemExit(f"Validation failed. Missing columns: {missing}")
print("Data validation passed.")
print(f"Rows: {len(sales):,} | Columns: {sales.shape[1]}")
print("Missing values:", int(sales.isna().sum().sum()))
print("Target summary:")
print(sales["Product_Store_Sales_Total"].describe().round(2))

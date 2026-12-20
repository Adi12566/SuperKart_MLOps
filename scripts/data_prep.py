
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

def prepare_data(data_path, output_dir):
    data_path = Path(data_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sales = pd.read_csv(data_path)
    required = {
        "Product_Id", "Product_Weight", "Product_Sugar_Content",
        "Product_Allocated_Area", "Product_Type", "Product_MRP",
        "Store_Id", "Store_Establishment_Year", "Store_Size",
        "Store_Location_City_Type", "Store_Type",
        "Product_Store_Sales_Total"
    }
    missing = sorted(required - set(sales.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    sales = sales.drop_duplicates().copy()
    sales = sales.dropna(subset=["Product_Store_Sales_Total"])
    sales = sales.drop(columns=["Product_Id", "Store_Id"])

    feat = sales.drop(columns=["Product_Store_Sales_Total"])
    targ = sales["Product_Store_Sales_Total"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        feat, targ, test_size=0.2, random_state=42
    )

    pd.concat([X_tr, y_tr.rename("Product_Store_Sales_Total")], axis=1).to_csv(
        output_dir / "train.csv", index=False
    )
    pd.concat([X_te, y_te.rename("Product_Store_Sales_Total")], axis=1).to_csv(
        output_dir / "test.csv", index=False
    )
    return sales, X_tr, X_te, y_tr, y_te

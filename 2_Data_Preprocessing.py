import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from utils.data_loader import engineer_features, get_active_data

st.set_page_config(page_title="Data Preprocessing | VG Sales", page_icon="⚙️", layout="wide")

st.title("⚙️ Data Preprocessing & Feature Engineering")
st.caption("Transform skewed sales distributions, engineer domain features, scale numerical columns, and encode categoricals.")

df, version_label = get_active_data()
if df is None:
    st.warning("Please upload `vgsales.csv` or `vgsales.csv.zip` in the sidebar.")
    st.stop()

st.info(f"Operating on the **{version_label}** dataset ({len(df):,} rows).")

# --- 1. Feature Engineering ---
st.header("1. Engineered Features")
feat_df = engineer_features(df)

f1, f2, f3 = st.columns(3)
with f1:
    st.markdown("**`Release_Decade`**\nGroups release years into `1980s`–`2020s` for macro-era comparisons.")
    st.dataframe(feat_df["Release_Decade"].value_counts().rename_axis("Decade").reset_index(name="Count"), use_container_width=True, hide_index=True)

with f2:
    st.markdown("**`Platform_Type`**\nCategorizes 31 platforms into `Console`, `Handheld`, and `PC`.")
    st.dataframe(feat_df["Platform_Type"].value_counts().rename_axis("Type").reset_index(name="Count"), use_container_width=True, hide_index=True)

with f3:
    st.markdown("**`Sales_Tier`**\nBuckets games into `Niche`, `Mid`, `Hit`, and `Blockbuster (>=10M)`.")
    st.dataframe(feat_df["Sales_Tier"].value_counts().rename_axis("Tier").reset_index(name="Count"), use_container_width=True, hide_index=True)

# --- 2. Skewness & Log Transformation ---
st.header("2. Skewness & Log Transformation (`log1p`)")
st.markdown(
    f"Raw `Global_Sales` is heavily right-skewed (**skewness = `{feat_df['Global_Sales'].skew():.2f}`**). "
    f"Applying `np.log1p(Global_Sales)` reduces skewness to **`{feat_df['Log_Global_Sales'].skew():.2f}`**, "
    "making it far more suitable for regression or clustering."
)

col_l, col_r = st.columns(2)
with col_l:
    fig_raw = px.histogram(
        feat_df[feat_df["Global_Sales"] <= 10],
        x="Global_Sales",
        nbins=50,
        title="Raw Global_Sales (Zoomed <= 10M)",
        color_discrete_sequence=["#636EFA"],
    )
    st.plotly_chart(fig_raw, use_container_width=True)

with col_r:
    fig_log = px.histogram(
        feat_df,
        x="Log_Global_Sales",
        nbins=50,
        title="Log-Transformed: log1p(Global_Sales)",
        color_discrete_sequence=["#00CC96"],
    )
    st.plotly_chart(fig_log, use_container_width=True)

# --- 3. Numerical Scaling ---
st.header("3. Numerical Scaling")
sales_cols = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"]
scaler_choice = st.selectbox(
    "Select Scaling Method",
    ["StandardScaler (Z-score)", "MinMaxScaler [0, 1]", "RobustScaler (Median & IQR)"],
)

scaled_df = feat_df[sales_cols].copy()
if scaler_choice.startswith("Standard"):
    scaled_df = (scaled_df - scaled_df.mean()) / scaled_df.std(ddof=0)
elif scaler_choice.startswith("MinMax"):
    scaled_df = (scaled_df - scaled_df.min()) / (scaled_df.max() - scaled_df.min())
else:
    q25 = scaled_df.quantile(0.25)
    q75 = scaled_df.quantile(0.75)
    iqr = (q75 - q25).replace(0, 1)
    scaled_df = (scaled_df - scaled_df.median()) / iqr

scaled_df = scaled_df.round(4)
st.dataframe(scaled_df.head(15), use_container_width=True, hide_index=True)

# --- 4. Categorical Encoding ---
st.header("4. Categorical Encoding Preview")
enc_col = st.radio("Column to Encode", ["Genre", "Platform_Type"], horizontal=True)
encoded_preview = pd.get_dummies(feat_df[[enc_col]], prefix=enc_col, dtype=int)
st.caption(f"Generated {encoded_preview.shape[1]} binary indicator columns for `{enc_col}`.")
st.dataframe(pd.concat([feat_df[["Name", enc_col]], encoded_preview], axis=1).head(10), use_container_width=True, hide_index=True)

# --- 5. Export ---
st.header("5. Export Preprocessed Dataset")
export_df = pd.concat([feat_df, scaled_df.add_suffix("_Scaled")], axis=1)
st.download_button(
    label="Download Preprocessed Dataset (CSV)",
    data=export_df.to_csv(index=False).encode("utf-8"),
    file_name="vgsales_preprocessed.csv",
    mime="text/csv",
)

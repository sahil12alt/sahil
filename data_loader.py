import io
import os
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent

DEFAULT_PATHS = [
    APP_DIR / "vgsales.csv",
    APP_DIR / "vgsales.csv.zip",
    APP_DIR / "data" / "vgsales.csv",
    APP_DIR / "data" / "vgsales.csv.zip",
    Path("vgsales.csv"),
    Path("vgsales.csv.zip"),
]


def _read_from_bytes(file_bytes: bytes, filename: str) -> pd.DataFrame:
    if filename.lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(file_bytes), "r") as zf:
            csv_files = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_files:
                raise ValueError("No CSV file found inside the uploaded ZIP archive.")
            with zf.open(csv_files[0]) as f:
                return pd.read_csv(f)
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def load_local_dataset(path: str) -> pd.DataFrame:
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path, "r") as zf:
            csv_files = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_files:
                raise ValueError("No CSV file found inside the ZIP archive.")
            with zf.open(csv_files[0]) as f:
                return pd.read_csv(f)
    return pd.read_csv(path)


def get_raw_data() -> pd.DataFrame | None:
    """Auto-load bundled vgsales.csv from app directory; allow optional override."""
    # 1. Auto-load bundled dataset if not already in session_state
    if "raw_df" not in st.session_state:
        for candidate in DEFAULT_PATHS:
            if candidate.exists():
                df = load_local_dataset(str(candidate))
                st.session_state["raw_df"] = df
                st.session_state["dataset_source"] = candidate.name
                break

    # 2. Sidebar status + optional override
    st.sidebar.header("Dataset")
    if "raw_df" in st.session_state:
        src = st.session_state.get("dataset_source", "vgsales.csv")
        st.sidebar.success(f"Auto-loaded `{src}` ({len(st.session_state['raw_df']):,} rows)")

    with st.sidebar.expander("Upload Custom Dataset (Optional)", expanded="raw_df" not in st.session_state):
        uploaded = st.file_uploader(
            "Replace with another vgsales CSV/ZIP",
            type=["csv", "zip"],
            help="Optional: upload a different file to override the bundled dataset.",
        )
        if uploaded is not None:
            df = _read_from_bytes(uploaded.getvalue(), uploaded.name)
            st.session_state["raw_df"] = df
            st.session_state["dataset_source"] = uploaded.name
            st.success(f"Loaded `{uploaded.name}` ({len(df):,} rows)")

    return st.session_state.get("raw_df")


def apply_cleaning_pipeline(
    df: pd.DataFrame,
    year_strategy: str = "Drop missing Year",
    publisher_strategy: str = "Fill missing with 'Unknown'",
    drop_post_2016: bool = True,
    dedup_name_platform: str = "Keep highest Global_Sales",
) -> pd.DataFrame:
    """Apply configurable cleaning steps and return cleaned DataFrame."""
    cleaned = df.copy()

    # 1. Publisher handling
    if publisher_strategy == "Drop missing Publisher":
        cleaned = cleaned.dropna(subset=["Publisher"])
    elif publisher_strategy == "Drop missing and 'Unknown'":
        cleaned = cleaned.dropna(subset=["Publisher"])
        cleaned = cleaned[cleaned["Publisher"] != "Unknown"]
    elif publisher_strategy == "Fill missing with 'Unknown'":
        cleaned["Publisher"] = cleaned["Publisher"].fillna("Unknown")

    # 2. Year handling
    if year_strategy == "Drop missing Year":
        cleaned = cleaned.dropna(subset=["Year"])
    elif year_strategy == "Impute median Year":
        cleaned["Year"] = cleaned["Year"].fillna(cleaned["Year"].median())
    elif year_strategy == "Impute median by Platform":
        cleaned["Year"] = cleaned["Year"].fillna(
            cleaned.groupby("Platform")["Year"].transform("median")
        )
        cleaned["Year"] = cleaned["Year"].fillna(cleaned["Year"].median())

    if drop_post_2016:
        cleaned = cleaned[cleaned["Year"].isna() | (cleaned["Year"] <= 2016)]

    # Convert Year to nullable integer when possible
    if cleaned["Year"].isna().any():
        cleaned["Year"] = cleaned["Year"].astype("Int64")
    else:
        cleaned["Year"] = cleaned["Year"].astype(int)

    # 3. Duplicate (Name, Platform) handling
    if dedup_name_platform == "Keep highest Global_Sales":
        cleaned = cleaned.sort_values("Global_Sales", ascending=False).drop_duplicates(
            subset=["Name", "Platform"], keep="first"
        )
    elif dedup_name_platform == "Keep earliest Year":
        cleaned = cleaned.sort_values("Year", ascending=True).drop_duplicates(
            subset=["Name", "Platform"], keep="first"
        )

    cleaned = cleaned.sort_values("Rank").reset_index(drop=True)
    return cleaned


def get_active_data() -> tuple[pd.DataFrame | None, str]:
    """Return active DataFrame (Cleaned if available and toggled, else Raw)."""
    raw_df = get_raw_data()
    if raw_df is None:
        return None, "None"

    has_cleaned = "cleaned_df" in st.session_state
    if has_cleaned:
        mode = st.sidebar.radio(
            "Active Dataset Version",
            ["Cleaned", "Raw"],
            index=0,
            help="Switch between the raw dataset and the cleaned dataset configured on the Data Cleaning page.",
        )
        if mode == "Cleaned":
            return st.session_state["cleaned_df"], "Cleaned"
    return raw_df, "Raw"


PLATFORM_TYPES = {
    "Console": [
        "PS", "PS2", "PS3", "PS4", "NES", "SNES", "N64", "GC", "Wii", "WiiU",
        "XB", "X360", "XOne", "2600", "GEN", "SAT", "DC", "SCD", "NG", "TG16",
        "3DO", "PCFX",
    ],
    "Handheld": ["GB", "GBA", "GBC", "DS", "3DS", "PSP", "PSV", "WS", "GG"],
    "PC": ["PC"],
}


def map_platform_type(platform: str) -> str:
    for ptype, platforms in PLATFORM_TYPES.items():
        if platform in platforms:
            return ptype
    return "Other"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features for preprocessing and analysis."""
    feat = df.copy()
    if "Year" in feat.columns:
        yr = pd.to_numeric(feat["Year"], errors="coerce")
        feat["Release_Decade"] = np.where(
            yr.notna(), ((yr // 10) * 10).astype("Int64").astype(str) + "s", "Unknown"
        )
    feat["Platform_Type"] = feat["Platform"].map(map_platform_type)

    gs = feat["Global_Sales"].replace(0, np.nan)
    feat["NA_Share"] = (feat["NA_Sales"] / gs).fillna(0).round(4)
    feat["EU_Share"] = (feat["EU_Sales"] / gs).fillna(0).round(4)
    feat["JP_Share"] = (feat["JP_Sales"] / gs).fillna(0).round(4)
    feat["Other_Share"] = (feat["Other_Sales"] / gs).fillna(0).round(4)

    feat["Sales_Tier"] = pd.cut(
        feat["Global_Sales"],
        bins=[-0.01, 0.1, 1.0, 10.0, float("inf")],
        labels=["Niche (<0.1M)", "Mid (0.1M-1M)", "Hit (1M-10M)", "Blockbuster (>=10M)"],
    )
    feat["Log_Global_Sales"] = np.log1p(feat["Global_Sales"])
    return feat

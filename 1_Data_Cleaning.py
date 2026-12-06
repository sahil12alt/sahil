import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import plotly.express as px
import streamlit as st
from utils.data_loader import apply_cleaning_pipeline, get_raw_data

st.set_page_config(page_title="Data Cleaning | VG Sales", page_icon="🧹", layout="wide")

st.title("🧹 Data Cleaning & Quality Audit")
st.caption("Diagnose missing values, anomalies, rank gaps, and duplicate records, then apply a reproducible cleaning pipeline.")

raw_df = get_raw_data()
if raw_df is None:
    st.warning("Please upload `vgsales.csv` or `vgsales.csv.zip` in the sidebar.")
    st.stop()

# --- 1. Data Quality Audit ---
st.header("1. Data Quality Audit (Raw Dataset)")

year_missing = int(raw_df["Year"].isna().sum())
pub_missing = int(raw_df["Publisher"].isna().sum())
pub_unknown = int((raw_df["Publisher"] == "Unknown").sum())
exact_dupes = int(raw_df.duplicated().sum())
name_plat_dupes = int(raw_df.duplicated(subset=["Name", "Platform"]).sum())
post_2016 = raw_df[raw_df["Year"] > 2016]

rank_min, rank_max = int(raw_df["Rank"].min()), int(raw_df["Rank"].max())
missing_ranks = sorted(list(set(range(rank_min, rank_max + 1)) - set(raw_df["Rank"])))

sum_regions = raw_df["NA_Sales"] + raw_df["EU_Sales"] + raw_df["JP_Sales"] + raw_df["Other_Sales"]
sales_diff = (raw_df["Global_Sales"] - sum_regions).abs()
rounding_issues = int((sales_diff > 0.015).sum())

a1, a2, a3, a4, a5 = st.columns(5)
a1.metric("Missing `Year`", f"{year_missing:,}", f"{year_missing / len(raw_df) * 100:.2f}%")
a2.metric("Missing `Publisher`", f"{pub_missing:,}", f"+{pub_unknown} 'Unknown'")
a3.metric("Post-2016 Outliers", f"{len(post_2016)}", "Max Year: 2020")
a4.metric("Duplicate `(Name, Platform)`", f"{name_plat_dupes}", f"{exact_dupes} exact dupes")
a5.metric("Missing Rank IDs", f"{len(missing_ranks)}", f"IDs: {missing_ranks}")

with st.expander("Inspect Flagged Anomalies & Duplicate Pairs", expanded=False):
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Missing Values", "Post-2016 Outliers", "Duplicate (Name, Platform)", "Sales Rounding Diffs"]
    )
    with tab1:
        null_df = pd.DataFrame(
            {
                "Column": raw_df.columns,
                "Missing Count": raw_df.isna().sum().values,
                "Missing %": (raw_df.isna().mean().values * 100).round(2),
            }
        )
        fig_null = px.bar(
            null_df[null_df["Missing Count"] > 0],
            x="Column",
            y="Missing Count",
            text="Missing Count",
            title="Columns with Missing Values",
            color_discrete_sequence=["#EF553B"],
        )
        st.plotly_chart(fig_null, use_container_width=True)
        st.dataframe(raw_df[raw_df["Year"].isna() | raw_df["Publisher"].isna()].head(100), use_container_width=True, hide_index=True)

    with tab2:
        st.markdown(
            "The dataset's primary coverage ends in **2016**. Entries in **2017** (3 titles) and **2020** "
            "(`Imagine: Makeup Artist` on DS) are incomplete/anomalous records."
        )
        st.dataframe(post_2016, use_container_width=True, hide_index=True)

    with tab3:
        dup_rows = raw_df[raw_df.duplicated(subset=["Name", "Platform"], keep=False)].sort_values(["Name", "Platform"])
        st.dataframe(dup_rows, use_container_width=True, hide_index=True)

    with tab4:
        st.markdown(f"**{rounding_issues}** rows have a `|Global_Sales - Sum(Regions)| > 0.015M` rounding discrepancy (max diff: `{sales_diff.max():.2f}M`).")
        diff_view = raw_df.assign(Sum_Regions=sum_regions.round(2), Diff=sales_diff.round(3))
        st.dataframe(diff_view.sort_values("Diff", ascending=False).head(20), use_container_width=True, hide_index=True)

# --- 2. Interactive Cleaning Pipeline ---
st.header("2. Configure & Apply Cleaning Pipeline")

c_col1, c_col2 = st.columns(2)
with c_col1:
    year_strategy = st.selectbox(
        "Missing `Year` Strategy",
        ["Drop missing Year", "Impute median by Platform", "Impute median Year", "Keep as NaN"],
        index=0,
    )
    pub_strategy = st.selectbox(
        "Missing `Publisher` Strategy",
        ["Fill missing with 'Unknown'", "Drop missing Publisher", "Drop missing and 'Unknown'", "Keep as NaN"],
        index=0,
    )

with c_col2:
    drop_post_2016 = st.checkbox("Remove post-2016 anomalous year records (2017 & 2020)", value=True)
    dedup_strategy = st.selectbox(
        "Duplicate `(Name, Platform)` Strategy",
        ["Keep highest Global_Sales", "Keep earliest Year", "Keep all rows"],
        index=0,
    )

cleaned_df = apply_cleaning_pipeline(
    raw_df,
    year_strategy=year_strategy,
    publisher_strategy=pub_strategy,
    drop_post_2016=drop_post_2016,
    dedup_name_platform=dedup_strategy,
)

st.session_state["cleaned_df"] = cleaned_df

# --- 3. Before vs After Comparison ---
st.header("3. Before vs. After Cleaning")
b1, b2, b3, b4 = st.columns(4)
b1.metric("Rows", f"{len(cleaned_df):,}", f"{len(cleaned_df) - len(raw_df):+,}")
b2.metric("Missing Cells", f"{int(cleaned_df.isna().sum().sum()):,}", f"{int(cleaned_df.isna().sum().sum()) - int(raw_df.isna().sum().sum()):+,}")
b3.metric("Global Sales Total", f"{cleaned_df['Global_Sales'].sum():,.2f}M", f"{cleaned_df['Global_Sales'].sum() - raw_df['Global_Sales'].sum():+,.2f}M")
b4.metric("Year Dtype", str(cleaned_df["Year"].dtype))

st.success("Cleaned dataset saved to session state! You can now switch between **Cleaned** and **Raw** in the sidebar across all pages.")

csv_bytes = cleaned_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Cleaned Dataset (CSV)",
    data=csv_bytes,
    file_name="vgsales_cleaned.csv",
    mime="text/csv",
)

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import get_active_data

st.set_page_config(
    page_title="Video Game Sales Analytics",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_homepage():
    df, version_label = get_active_data()

    st.title("🎮 Video Game Sales Analytics")
    st.caption(
        "End-to-end interactive exploration, data cleaning, preprocessing, and strategic insights "
        "for the VGChartz Video Game Sales dataset (`vgsales.csv`)."
    )

    if df is None:
        st.warning(
            "No dataset found. Please upload `vgsales.csv` or `vgsales.csv.zip` using the sidebar, "
            "or place it in the application root directory."
        )
        st.stop()

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Records", f"{len(df):,}", help=f"Active version: {version_label}")
    c2.metric("Unique Titles", f"{df['Name'].nunique():,}")
    c3.metric("Global Sales", f"{df['Global_Sales'].sum():,.2f}M")
    c4.metric("Platforms", f"{df['Platform'].nunique()}")
    c5.metric("Genres", f"{df['Genre'].nunique()}")
    c6.metric("Publishers", f"{df['Publisher'].nunique(dropna=True)}")

    st.markdown("### Dataset Overview")
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown(
            f"""
            This dataset tracks **global video game sales** (in millions of units) across **North America, Europe, Japan, and Other regions**.
            Currently viewing the **{version_label}** dataset (`{len(df):,}` rows × `{df.shape[1]}` columns).

            **Workflow across pages:**
            1. **Data Cleaning** — Inspect missing values (`Year`, `Publisher`), hidden `"Unknown"` publishers, missing rank numbers (`654`, `14200`), post-2016 year outliers (`2020`), and duplicate `(Name, Platform)` pairs.
            2. **Data Preprocessing** — Engineer `Release_Decade`, `Platform_Type`, regional shares, and `Sales_Tier`; apply `log1p` transforms and numerical scaling.
            3. **Complete EDA** — Filter and explore distributions, temporal trends, platform/genre heatmaps, regional correlations, and top sellers.
            4. **Key Insights** — Review executive findings on market eras, Nintendo's dominance, and regional taste divergence.
            """
        )

    with col_right:
        schema_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Type": [str(t) for t in df.dtypes],
                "Missing": [int(df[c].isna().sum()) for c in df.columns],
                "Unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
            }
        )
        st.dataframe(schema_df, use_container_width=True, hide_index=True, height=320)

    st.markdown("### Interactive Data Explorer")
    f1, f2, f3 = st.columns(3)
    with f1:
        search_name = st.text_input("Search by Game Name", placeholder="e.g., Mario, Grand Theft Auto")
    with f2:
        selected_platforms = st.multiselect(
            "Filter by Platform", options=sorted(df["Platform"].dropna().unique().tolist())
        )
    with f3:
        selected_genres = st.multiselect(
            "Filter by Genre", options=sorted(df["Genre"].dropna().unique().tolist())
        )

    filtered = df.copy()
    if search_name:
        filtered = filtered[filtered["Name"].str.contains(search_name, case=False, na=False)]
    if selected_platforms:
        filtered = filtered[filtered["Platform"].isin(selected_platforms)]
    if selected_genres:
        filtered = filtered[filtered["Genre"].isin(selected_genres)]

    st.caption(f"Showing **{len(filtered):,}** of **{len(df):,}** records")
    st.dataframe(filtered.head(500), use_container_width=True, hide_index=True)

    with st.expander("Statistical Summary (Numerical & Categorical)"):
        st.dataframe(df.describe(include="all").T, use_container_width=True)


pages = [
    st.Page(render_homepage, title="Homepage", icon="🎮", default=True),
    st.Page("1_Data_Cleaning.py", title="Data Cleaning", icon="🧹"),
    st.Page("2_Data_Preprocessing.py", title="Data Preprocessing", icon="⚙️"),
    st.Page("3_Complete_EDA.py", title="Complete EDA", icon="📊"),
    st.Page("4_Key_Insights.py", title="Key Insights", icon="💡"),
]
pg = st.navigation(pages)
pg.run()

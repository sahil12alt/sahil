import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from utils.data_loader import get_active_data

st.set_page_config(page_title="Complete EDA | VG Sales", page_icon="📊", layout="wide")

st.title("📊 Complete Exploratory Data Analysis (EDA)")
st.caption("Interactive multi-dimensional exploration of sales distributions, release eras, platforms, genres, publishers, and regional markets.")

df, version_label = get_active_data()
if df is None:
    st.warning("Please upload `vgsales.csv` or `vgsales.csv.zip` in the sidebar.")
    st.stop()

# Sidebar Filters
st.sidebar.markdown("---")
st.sidebar.subheader("EDA Filters")
valid_years = df["Year"].dropna().astype(int)
min_yr, max_yr = int(valid_years.min()), int(valid_years.max())
year_range = st.sidebar.slider("Release Year Range", min_yr, max_yr, (min_yr, max_yr))

all_genres = sorted(df["Genre"].dropna().unique().tolist())
sel_genres = st.sidebar.multiselect("Genres", all_genres, default=all_genres)

top_platforms = df["Platform"].value_counts().index.tolist()
sel_platforms = st.sidebar.multiselect("Platforms (leave empty for all)", top_platforms, default=[])

filtered = df.copy()
filtered = filtered[
    filtered["Year"].isna() | ((filtered["Year"] >= year_range[0]) & (filtered["Year"] <= year_range[1]))
]
if sel_genres:
    filtered = filtered[filtered["Genre"].isin(sel_genres)]
if sel_platforms:
    filtered = filtered[filtered["Platform"].isin(sel_platforms)]

st.info(f"Viewing **{len(filtered):,}** records from **{version_label}** dataset.")

if filtered.empty:
    st.warning("No records match the selected filters.")
    st.stop()

t1, t2, t3, t4, t5 = st.tabs(
    [
        "1. Distributions",
        "2. Temporal Trends",
        "3. Platforms & Genres",
        "4. Regions & Publishers",
        "5. Top Performers",
    ]
)

# --- TAB 1: Distributions ---
with t1:
    c1, c2 = st.columns(2)
    with c1:
        fig_hist = px.histogram(
            filtered,
            x=np.log1p(filtered["Global_Sales"]),
            nbins=50,
            labels={"x": "log1p(Global_Sales)"},
            title="Distribution of Global Sales (Log Scale)",
            color_discrete_sequence=["#636EFA"],
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with c2:
        fig_box = px.box(
            filtered[filtered["Global_Sales"] <= 5],
            x="Genre",
            y="Global_Sales",
            color="Genre",
            title="Global Sales Distribution by Genre (<= 5M)",
        )
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

# --- TAB 2: Temporal Trends ---
with t2:
    yr_df = filtered.dropna(subset=["Year"]).copy()
    yr_df["Year"] = yr_df["Year"].astype(int)
    annual = (
        yr_df.groupby("Year", as_index=False)
        .agg(
            Titles=("Name", "count"),
            Global_Sales=("Global_Sales", "sum"),
            NA_Sales=("NA_Sales", "sum"),
            EU_Sales=("EU_Sales", "sum"),
            JP_Sales=("JP_Sales", "sum"),
            Other_Sales=("Other_Sales", "sum"),
        )
        .sort_values("Year")
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_cnt = px.bar(
            annual,
            x="Year",
            y="Titles",
            title="Number of Game Releases per Year",
            color_discrete_sequence=["#00CC96"],
        )
        st.plotly_chart(fig_cnt, use_container_width=True)

    with c2:
        fig_area = px.area(
            annual,
            x="Year",
            y=["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"],
            title="Regional Sales Over Time (Millions)",
        )
        st.plotly_chart(fig_area, use_container_width=True)

# --- TAB 3: Platforms & Genres ---
with t3:
    c1, c2 = st.columns(2)
    with c1:
        plat_agg = (
            filtered.groupby("Platform", as_index=False)
            .agg(Global_Sales=("Global_Sales", "sum"), Titles=("Name", "count"))
            .sort_values("Global_Sales", ascending=False)
            .head(15)
        )
        fig_plat = px.bar(
            plat_agg,
            x="Global_Sales",
            y="Platform",
            orientation="h",
            color="Titles",
            title="Top 15 Platforms by Global Sales",
            category_orders={"Platform": plat_agg["Platform"].tolist()},
        )
        fig_plat.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_plat, use_container_width=True)

    with c2:
        genre_agg = (
            filtered.groupby("Genre", as_index=False)
            .agg(
                Global_Sales=("Global_Sales", "sum"),
                Mean_Sales=("Global_Sales", "mean"),
                Titles=("Name", "count"),
            )
            .sort_values("Global_Sales", ascending=False)
        )
        fig_gen = px.bar(
            genre_agg,
            x="Genre",
            y="Global_Sales",
            color="Mean_Sales",
            text="Titles",
            title="Global Sales by Genre (Color = Mean Sales/Title)",
        )
        st.plotly_chart(fig_gen, use_container_width=True)

    # Heatmap: Top 12 Platforms x Genre
    top12_p = filtered["Platform"].value_counts().head(12).index
    hm_data = (
        filtered[filtered["Platform"].isin(top12_p)]
        .pivot_table(index="Platform", columns="Genre", values="Global_Sales", aggfunc="sum", fill_value=0)
    )
    fig_hm = px.imshow(
        hm_data,
        text_auto=".0f",
        aspect="auto",
        color_continuous_scale="YlGnBu",
        title="Global Sales Heatmap: Top 12 Platforms × Genre (Millions)",
    )
    st.plotly_chart(fig_hm, use_container_width=True)

# --- TAB 4: Regions & Publishers ---
with t4:
    c1, c2 = st.columns(2)
    with c1:
        reg_totals = pd.DataFrame(
            {
                "Region": ["North America", "Europe", "Japan", "Other"],
                "Sales": [
                    filtered["NA_Sales"].sum(),
                    filtered["EU_Sales"].sum(),
                    filtered["JP_Sales"].sum(),
                    filtered["Other_Sales"].sum(),
                ],
            }
        )
        fig_pie = px.pie(
            reg_totals,
            names="Region",
            values="Sales",
            hole=0.45,
            title="Regional Market Share",
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        corr = filtered[["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"]].corr().round(3)
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Regional Sales Correlation Matrix",
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    pub_agg = (
        filtered.groupby("Publisher", as_index=False)
        .agg(
            Global_Sales=("Global_Sales", "sum"),
            Titles=("Name", "count"),
            Mean_Sales=("Global_Sales", "mean"),
        )
        .sort_values("Global_Sales", ascending=False)
        .head(15)
    )
    fig_pub = px.bar(
        pub_agg,
        x="Global_Sales",
        y="Publisher",
        orientation="h",
        color="Mean_Sales",
        title="Top 15 Publishers by Global Sales (Color = Mean Sales/Title)",
    )
    fig_pub.update_yaxes(autorange="reversed")
    st.plotly_chart(fig_pub, use_container_width=True)

# --- TAB 5: Top Performers ---
with t5:
    top_n = st.slider("Number of Top Games", 10, 50, 20)
    top_games = filtered.sort_values("Global_Sales", ascending=False).head(top_n)
    fig_top = px.bar(
        top_games,
        x="Global_Sales",
        y="Name",
        color="Platform",
        orientation="h",
        hover_data=["Year", "Genre", "Publisher"],
        title=f"Top {top_n} Best-Selling Games",
    )
    fig_top.update_yaxes(autorange="reversed")
    st.plotly_chart(fig_top, use_container_width=True)
    st.dataframe(
        top_games[["Rank", "Name", "Platform", "Year", "Genre", "Publisher", "NA_Sales", "EU_Sales", "JP_Sales", "Global_Sales"]],
        use_container_width=True,
        hide_index=True,
    )

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import plotly.express as px
import streamlit as st
from utils.data_loader import get_active_data

st.set_page_config(page_title="Key Insights | VG Sales", page_icon="💡", layout="wide")

st.title("💡 Key Insights & Strategic Takeaways")
st.caption("Data-driven conclusions synthesized from the Video Game Sales dataset.")

df, version_label = get_active_data()
if df is None:
    st.warning("Please upload `vgsales.csv` or `vgsales.csv.zip` in the sidebar.")
    st.stop()

# Compute live metrics
total_sales = df["Global_Sales"].sum()
na_pct = df["NA_Sales"].sum() / total_sales * 100
eu_pct = df["EU_Sales"].sum() / total_sales * 100
jp_pct = df["JP_Sales"].sum() / total_sales * 100

pub_stats = df.groupby("Publisher").agg(Total=("Global_Sales", "sum"), Mean=("Global_Sales", "mean"), Count=("Name", "count")).sort_values("Total", ascending=False)
top_pub = pub_stats.index[0]
top_pub_total = pub_stats.iloc[0]["Total"]
top_pub_mean = pub_stats.iloc[0]["Mean"]

genre_stats = df.groupby("Genre").agg(Total=("Global_Sales", "sum"), Mean=("Global_Sales", "mean"), Count=("Name", "count"))
top_genre_vol = genre_stats["Total"].idxmax()
top_genre_eff = genre_stats["Mean"].idxmax()

# Insight Cards
k1, k2, k3, k4 = st.columns(4)
k1.metric("Top Publisher", top_pub, f"{top_pub_total:,.2f}M ({top_pub_mean:.2f}M/game)")
k2.metric("Largest Market", "North America", f"{na_pct:.1f}% of global sales")
k3.metric("Top Volume Genre", top_genre_vol, f"{genre_stats.loc[top_genre_vol, 'Total']:,.2f}M")
k4.metric("Top Efficiency Genre", top_genre_eff, f"{genre_stats.loc[top_genre_eff, 'Mean']:.2f}M / title")

st.markdown("---")

# Insight 1
col1, col2 = st.columns([1.2, 1])
with col1:
    st.subheader("1. The Golden Era (2006–2011) & Console Cycle Peak")
    st.markdown(
        """
        - **Peak Revenue & Volume:** Industry physical sales surged between **2006 and 2011**, peaking in **2008** (`678.90M` units) for total sales and **2009** (`1,431` releases) for title count.
        - **Drivers:** The 7th generation (**Wii, DS, Xbox 360, PS3**) expanded gaming into casual and family demographics.
        - **Post-2011 Shift:** Physical retail tracking declines after 2011 due to the rise of digital distribution (Steam, PSN, Xbox Live) and mobile gaming, which are not captured in retail-focused datasets.
        """
    )
with col2:
    yr_df = df.dropna(subset=["Year"]).copy()
    yr_df["Year"] = yr_df["Year"].astype(int)
    yr_sales = yr_df.groupby("Year", as_index=False)["Global_Sales"].sum()
    fig_era = px.line(yr_sales, x="Year", y="Global_Sales", markers=True, title="Global Physical Sales Trajectory (1980–2020)")
    fig_era.add_vrect(x0=2006, x1=2011, fillcolor="green", opacity=0.12, line_width=0, annotation_text="2006–2011 Peak")
    st.plotly_chart(fig_era, use_container_width=True)

# Insight 2
col3, col4 = st.columns([1, 1.2])
with col3:
    reg_genre = df.groupby("Genre", as_index=False)[["NA_Sales", "EU_Sales", "JP_Sales"]].sum()
    reg_melt = reg_genre.melt(id_vars="Genre", var_name="Region", value_name="Sales")
    fig_reg = px.bar(
        reg_melt,
        x="Genre",
        y="Sales",
        color="Region",
        barmode="group",
        title="Regional Genre Preferences (NA vs. EU vs. JP)",
    )
    st.plotly_chart(fig_reg, use_container_width=True)

with col4:
    st.subheader("2. Regional Taste Divergence: West vs. Japan")
    st.markdown(
        f"""
        - **Western Alignment:** North America (`{na_pct:.1f}%`) and Europe (`{eu_pct:.1f}%`) move closely together (`r = 0.768`), heavily favoring **Action, Sports, and Shooters**.
        - **Japan's Distinct Market:** Japan (`{jp_pct:.1f}%`) has a much weaker correlation with NA (`r = 0.450`) and EU (`r = 0.436`).
        - **Role-Playing Dominance:** **Role-Playing** is the *only* genre where Japan (`352.31M`) outsells North America (`327.28M`) and Europe (`188.06M`), reflecting the enduring cultural strength of JRPGs and handhelds (DS, PSP, 3DS).
        """
    )

# Insight 3
st.subheader("3. Power-Law Market & Nintendo's Blockbuster Efficiency")
c5, c6 = st.columns(2)
with c5:
    st.markdown(
        f"""
        - **Winner-Take-Most Skew:** Mean global sales per title are **`{df['Global_Sales'].mean():.2f}M`**, more than **3×** the median of **`{df['Global_Sales'].median():.2f}M`**.
        - **Nintendo's Outlier Status:** Nintendo generates **`1,786.56M`** in global sales across just `703` titles—averaging **`2.54M` per game** (vs. `0.82M` for Electronic Arts and `0.75M` for Activision)—and owns **all 10** of the top 10 best-selling titles in the dataset.
        - **Volume vs. Efficiency:** `Action` leads total revenue (`1,751.18M`) through sheer volume (`3,316` titles), while `Platform` (`0.94M`/title) and `Shooter` (`0.79M`/title) deliver the highest per-title return.
        """
    )
with c6:
    top8_pub = pub_stats.head(8).reset_index()
    fig_eff = px.scatter(
        top8_pub,
        x="Count",
        y="Mean",
        size="Total",
        color="Publisher",
        text="Publisher",
        title="Top 8 Publishers: Title Volume vs. Mean Sales per Title",
        labels={"Count": "Number of Titles", "Mean": "Mean Global Sales / Title (M)"},
    )
    fig_eff.update_traces(textposition="top center")
    fig_eff.update_layout(showlegend=False)
    st.plotly_chart(fig_eff, use_container_width=True)

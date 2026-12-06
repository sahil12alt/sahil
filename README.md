# Video Game Sales Analytics — Streamlit Web App

An interactive multi-page Streamlit application for exploring, cleaning, preprocessing, and analyzing the **Video Game Sales (`vgsales.csv`)** dataset (16,598 titles across 31 platforms, 1980–2020).

## Pages
1. **Homepage (`app.py`)**: Dataset overview, KPIs, column dictionary, interactive data explorer, and dataset upload/selection.
2. **Data Cleaning (`pages/1_Data_Cleaning.py`)**: Audit of missing values, rank gaps, post-2016 year anomalies, duplicate `(Name, Platform)` pairs, and regional sum rounding checks with interactive cleaning controls and CSV export.
3. **Data Preprocessing (`pages/2_Data_Preprocessing.py`)**: Feature engineering (decades, platform types, regional shares, sales tiers), log transformation for right-skewed sales, scaling (`Standard`, `Min-Max`, `Robust`), and encoding previews with CSV export.
4. **Complete EDA (`pages/3_Complete_EDA.py`)**: Interactive multi-tab exploratory data analysis covering distributions, temporal trends, platform/genre heatmaps, regional correlations, and top performers.
5. **Key Insights (`pages/4_Key_Insights.py`)**: Strategic, data-backed takeaways on the 2006–2011 golden era, Nintendo's blockbuster dominance, regional divergence (Japan RPGs vs. Western Shooters/Action), and power-law sales dynamics.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Place `vgsales.csv` or `vgsales.csv.zip` in the project root directory (or upload it directly via the sidebar).

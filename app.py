import streamlit as st
import seaborn as sns
import pandas as pd
import plotly.express as px
from prophet import Prophet
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

def load_data():
    totals_by_country = pd.read_csv("totals_by_country_clean.csv")  # replace with your file path
    ipcc_2006 = pd.read_csv("ipcc_2006_clean.csv")  # replace with your file path
    return totals_by_country, ipcc_2006


totals_by_country, ipcc_2006 = load_data()

# Filter only African regions
african_regions = ['Eastern_Africa', 'Western_Africa', 'Southern_Africa', 'Northern_Africa']
totals_africa = totals_by_country[totals_by_country['Region'].isin(african_regions)].copy()
ipcc_africa = ipcc_2006[ipcc_2006['Region'].isin(african_regions)].copy()

totals_africa['Year'] = pd.to_numeric(totals_africa['Year'])
ipcc_africa['Year'] = pd.to_numeric(ipcc_africa['Year'])

# =========================
# Streamlit Sidebar
# =========================
st.sidebar.title("🌍 CO₂ Emissions Dashboard")
analysis_choice = st.sidebar.radio(
    "Choose Analysis",
    ["Regional Trends", "Top 10 Countries", "Top 5 Industries", "Prediction"]
)

year_selected = st.sidebar.slider("Select Year", int(totals_africa['Year'].min()), int(totals_africa['Year'].max()), 2020)
region_selected = st.sidebar.multiselect("Select Region(s)", african_regions, default=african_regions)


# =========================
# 1. Regional Trends
# =========================
if analysis_choice == "Regional Trends":
    st.title("📈 CO₂ Emission Trends by Region")
    data = totals_africa[totals_africa['Region'].isin(region_selected)]
    
    plt.figure(figsize=(10,6))
    sns.lineplot(data=data, x="Year", y="CO2", hue="Region", marker="o")
    plt.title("CO₂ Emissions Trend (1970–2023)")
    plt.ylabel("CO₂ Emissions (kt)")
    plt.xlabel("Year")
    st.pyplot(plt)

# =========================
# 2. Top 10 Emitting Countries
# =========================
elif analysis_choice == "Top 10 Countries":
    st.title(f"🌍 Top 10 Emitting Countries in {year_selected}")
    data = totals_africa[totals_africa['Year'] == year_selected]
    top10 = data.groupby("Name")["CO2"].sum().nlargest(10).reset_index()
    
    plt.figure(figsize=(8,6))
    sns.barplot(data=top10, x="CO2", y="Name", palette="Reds_r")
    plt.title(f"Top 10 CO₂ Emitting Countries ({year_selected})")
    plt.xlabel("CO₂ Emissions (kt)")
    plt.ylabel("Country")
    st.pyplot(plt)

    # =========================
# 3. Top 5 Industries per Region
# =========================
elif analysis_choice == "Top 5 Industries":
    st.title(f"🏭 Top 5 Industries in African Regions ({year_selected})")
    data = ipcc_africa[ipcc_africa['Year'] == year_selected]
    sector_grouped = data.groupby(['Region','Name'], as_index=False)['CO2'].sum()
    top_sectors_by_region = sector_grouped.groupby('Region').apply(lambda x: x.nlargest(5, 'CO2')).reset_index(drop=True)

    sns.set_theme(style="whitegrid")
    g = sns.catplot(
        data=top_sectors_by_region,
        x="CO2", y="Name", col="Region",
        kind="bar", col_wrap=2, sharex=False, height=5, aspect=1.2,
        palette="viridis"
    )
    for ax in g.axes.flat:
        for container in ax.containers:
            ax.bar_label(container, fmt="%.0f", fontsize=8, padding=2)

    g.set_titles("Top 5 Industries in {col_name}")
    g.set_axis_labels("CO₂ Emissions (kt)", "Industry")
    st.pyplot(g)

# =========================
# 4. Prediction
# =========================
elif analysis_choice == "Prediction":
    st.title("🔮 Prediction of Future CO₂ Emissions (Next 10 Years)")
    
    data = totals_africa.groupby(["Region","Year"], as_index=False)["CO2"].sum()
    future_years = np.arange(data["Year"].max()+1, data["Year"].max()+11).reshape(-1,1)

    plt.figure(figsize=(10,6))
    for region in region_selected:
        region_data = data[data["Region"] == region]
        X = region_data["Year"].values.reshape(-1,1)
        y = region_data["CO2"].values
        model = LinearRegression()
        model.fit(X,y)
        y_pred = model.predict(X)
        y_future = model.predict(future_years)

        # Plot historical
        plt.plot(region_data["Year"], y, marker="o", label=f"{region} (Actual)")
        # Plot regression line
        plt.plot(region_data["Year"], y_pred, linestyle="--", label=f"{region} (Fit)")
        # Plot future
        plt.plot(future_years, y_future, linestyle=":", label=f"{region} (Prediction)")
    
    plt.title("CO₂ Emission Predictions (Next 10 Years)")
    plt.xlabel("Year")
    plt.ylabel("CO₂ Emissions (kt)")
    plt.legend()
    st.pyplot(plt)
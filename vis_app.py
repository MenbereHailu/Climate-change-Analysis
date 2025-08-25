import streamlit as st
import pandas as pd
import plotly.express as px
from prophet import Prophet

# ===============================
# Page Config
# ===============================
st.set_page_config(
    page_title="🌍 Africa CO₂ Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===============================
# Load & Clean Data
# ===============================
total_df = pd.read_csv('totals_by_country_clean.csv')
sector_df = pd.read_csv('ipcc_2006_clean.csv')


# African regions
african_regions = [
    'Northern_Africa', 'Southern_Africa', 'Eastern_Africa', 
    'Western_Africa', 'Middle_Africa', 'Rest Africa'
]
total_africa = total_df[total_df['Region'].isin(african_regions)]
sector_africa = sector_df[sector_df['Region'].isin(african_regions)]

# ===============================
# Sidebar Filters
# ===============================
st.sidebar.title("⚙️ Filters")
year_filter = st.sidebar.selectbox(
    "📅 Select Year",
    options=sorted(total_africa['Year'].unique()),
    index=len(total_africa['Year'].unique())-1
)
region_filter = st.sidebar.selectbox(
    "🌍 Select Region",
    options=african_regions,
    index=0
)
country_filter = st.sidebar.selectbox(
    "🏳️ Select Country",
    options=sorted(total_africa['Name'].unique()),
    index=0
)

# ===============================
# Filtered DataFrames
# ===============================
total_filtered_region = total_africa[
    (total_africa['Region'] == region_filter) &
    (total_africa['Year'] <= year_filter)
]

total_filtered_country = total_africa[
    (total_africa['Name'] == country_filter) &
    (total_africa['Year'] <= year_filter)
]

sector_filtered_region = sector_africa[
    (sector_africa['Region'] == region_filter) &
    (sector_africa['Year'] <= year_filter)
]

sector_filtered_country = sector_africa[
    (sector_africa['Name'] == country_filter) &
    (sector_africa['Year'] <= year_filter)
]

# ===============================
# Project Description
# ===============================
with st.expander("📄 Project Overview & Description", expanded=True):
    st.markdown("""
    **Africa CO₂ Emissions Dashboard** provides interactive insights from 1970–2023.
    Use the sidebar filters to explore:
    - Historical CO₂ trends
    - CO₂ by Region
    - Country-Level Hotspots
    - Sector Analysis
    - Top Sectors
    - Forecasting
    """)
# ===============================
# Dashboard Layout - Single Column
# ===============================
st.title("🌍 Africa CO₂ Emissions Dashboard")
# Example: Collapsible sections for all charts
st.title("🌍 Africa CO₂ Emissions Dashboard")

with st.expander("📈 Historical Total CO₂ in Region", expanded=False):
    total_hist = total_filtered_region.groupby('Year')['CO2'].sum().reset_index()
    fig1 = px.line(total_hist, x='Year', y='CO2', title=f'Total CO₂ in {region_filter}')
    st.plotly_chart(fig1, use_container_width=True)

with st.expander("📊 CO₂ by Region in Selected Year", expanded=False):
    region_sum = total_africa[total_africa['Year']==year_filter].groupby('Region')['CO2'].sum().reset_index()
    fig2 = px.bar(region_sum, x='Region', y='CO2', title=f'CO₂ by Region in {year_filter}')
    st.plotly_chart(fig2, use_container_width=True)

with st.expander(f"🗺️ Country-Level CO₂ Hotspot - {country_filter} ({year_filter})", expanded=False):
    country_sum = total_filtered_country
    fig3 = px.choropleth(country_sum, locations='Code', color='CO2', hover_name='Name',
                         color_continuous_scale='Reds', title=f'{country_filter} CO₂ Emissions {year_filter}')
    st.plotly_chart(fig3, use_container_width=True)

with st.expander("🎬 Animated CO₂ Hotspots (1970–2023)", expanded=False):
    fig_anim = px.choropleth(total_filtered_region, locations='Code', color='CO2', hover_name='Name',
                             animation_frame='Year', color_continuous_scale='Reds', title='Animated CO₂ Map')
    st.plotly_chart(fig_anim, use_container_width=True)

with st.expander(f"🏭 Sector CO₂ Emissions in {region_filter}", expanded=False):
    sector_sum = sector_filtered_region.groupby(['Year','Industry'])['CO2'].sum().reset_index()
    fig4 = px.line(sector_sum, x='Year', y='CO2', color='Industry', title=f'Sector-wise CO₂ in {region_filter}')
    st.plotly_chart(fig4, use_container_width=True)

with st.expander(f"Top 10 CO₂ Emitting Sectors in {year_filter} - {country_filter}", expanded=False):
    top_sectors = sector_filtered_country.groupby('Industry')['CO2'].sum().reset_index().sort_values('CO2', ascending=False).head(10)
    fig5 = px.bar(top_sectors, x='CO2', y='Industry', orientation='h', title=f'Top Sectors')
    st.plotly_chart(fig5, use_container_width=True)

with st.expander("🔮 Forecast CO₂ for Country", expanded=False):
    country_data = total_filtered_country[['Year','CO2']].rename(columns={'Year':'ds','CO2':'y'})
    country_data['ds'] = pd.to_datetime(country_data['ds'], format='%Y')
    model = Prophet(yearly_seasonality=True)
    model.fit(country_data)
    future = model.make_future_dataframe(periods=10, freq='Y')
    forecast = model.predict(future)
    fig7 = px.line(forecast, x='ds', y='yhat', title=f'Forecast CO₂ - {country_filter} (Next 10 Years)')
    fig7.add_scatter(x=country_data['ds'], y=country_data['y'], mode='markers', name='Historical')
    st.plotly_chart(fig7, use_container_width=True)

import streamlit as st
import pandas as pd
import plotly.express as px
from prophet import Prophet

# ===============================
# Load & Clean Data
# ===============================
total_df = pd.read_csv('totals_by_country_clean.csv')  # Total CO2 by country
sector_df = pd.read_csv('ipcc_2006_clean.csv')         # Sector-level CO2



# Filter African regions
african_regions = [
    'Northern_Africa', 'Southern_Africa', 'Eastern_Africa', 
    'Western_Africa', 'Middle_Africa', 'Rest Africa'
]
total_africa = total_df[total_df['Region'].isin(african_regions)]
sector_africa = sector_df[sector_df['Region'].isin(african_regions)]

# ===============================
# Sidebar Filters
# ===============================
st.sidebar.title("Filters")
year_filter = st.sidebar.slider("Select Year", int(total_africa['Year'].min()), int(total_africa['Year'].max()), int(total_africa['Year'].max()))
region_filter = st.sidebar.multiselect("Select Region(s)", african_regions, default=african_regions)
countries_filter = st.sidebar.multiselect("Select Country(s)", total_africa['Name'].unique(), default=total_africa['Name'].unique())

# Filter data
total_filtered = total_africa[(total_africa['Year'] <= year_filter) & 
                              (total_africa['Region'].isin(region_filter)) & 
                              (total_africa['Name'].isin(countries_filter))]

sector_filtered = sector_africa[(sector_africa['Year'] <= year_filter) & 
                                (sector_africa['Region'].isin(region_filter)) & 
                                (sector_africa['Name'].isin(countries_filter))]

# ===============================
# 1. Historical Total CO2 in Africa
# ===============================
st.header("Historical Total CO₂ Emissions in Africa (1970–2023)")
total_historical = total_africa.groupby('Year')['CO2'].sum().reset_index()
fig1 = px.line(total_historical, x='Year', y='CO2', title='Total CO₂ Emissions in Africa Over Time')
st.plotly_chart(fig1)

# ===============================
# 2. CO2 Emissions by Region
# ===============================
st.header("CO₂ Emissions by Region")
region_sum = total_filtered.groupby('Region')['CO2'].sum().reset_index()
fig2 = px.bar(region_sum, x='Region', y='CO2', title=f'CO₂ Emissions by Region in {year_filter}')
st.plotly_chart(fig2)

# ===============================
# 3. Country-Level Hotspots for a Given Year
# ===============================
st.header(f"Country-Level CO₂ Hotspots in {year_filter}")
country_sum = total_africa[total_africa['Year']==year_filter].sort_values('CO2', ascending=False)
fig3 = px.choropleth(country_sum,
                     locations='Code',
                     color='CO2',
                     hover_name='Name',
                     color_continuous_scale='Reds',
                     title=f'Country-Level CO₂ Emissions in {year_filter}')
st.plotly_chart(fig3)

# ===============================
# 3b. Animated Map Over Years
# ===============================
st.header("Animated CO₂ Hotspots Over Time")
fig_anim = px.choropleth(total_africa,
                         locations='Code',
                         color='CO2',
                         hover_name='Name',
                         animation_frame='Year',
                         color_continuous_scale='Reds',
                         title='CO₂ Emissions in Africa (1970–2023)')
st.plotly_chart(fig_anim)

# ===============================
# 4. CO2 Emissions by Sector in Africa
# ===============================
st.header("CO₂ Emissions by Sector in Africa")
sector_year = sector_filtered.groupby(['Year','Industry'])['CO2'].sum().reset_index()
fig4 = px.line(sector_year, x='Year', y='CO2', color='Industry', title='Sector-wise CO₂ Emissions Over Time')
st.plotly_chart(fig4)

# ===============================
# 5. Top Sectors for CO2 Emissions in Selected Year
# ===============================
st.header(f"Top Sectors of CO₂ Emissions in {year_filter}")
top_sectors = sector_africa[sector_africa['Year']==year_filter].groupby('Industry')['CO2'].sum().reset_index()
top_sectors = top_sectors.sort_values('CO2', ascending=False).head(10)
fig5 = px.bar(top_sectors, x='CO2', y='Industry', orientation='h', title=f'Top 10 CO₂ Emitting Sectors in {year_filter}')
st.plotly_chart(fig5)

# ===============================
# 6. Top Sectors Dynamically per Country
# ===============================
st.header("Top CO₂ Emitting Sectors for Selected Country")
selected_country = st.selectbox('Select Country', countries_filter)
sector_country = sector_africa[(sector_africa['Name']==selected_country) & (sector_africa['Year']==year_filter)]
sector_country = sector_country.groupby('Industry')['CO2'].sum().reset_index().sort_values('CO2', ascending=False).head(10)
fig6 = px.bar(sector_country, x='CO2', y='Industry', orientation='h', title=f'Top Sectors in {selected_country} ({year_filter})')
st.plotly_chart(fig6)

# ===============================
# 7. Forecasting Future CO2 Trends for Selected Country
# ===============================
st.header("Forecast Future CO₂ Emissions for Selected Country")
forecast_country = st.selectbox('Select Country for Forecast', countries_filter, index=0)
country_data = total_africa[total_africa['Name']==forecast_country][['Year','CO2']].rename(columns={'Year':'ds','CO2':'y'})
country_data['ds'] = pd.to_datetime(country_data['ds'], format='%Y')

# Build Prophet Model
model = Prophet(yearly_seasonality=True)
model.fit(country_data)

future = model.make_future_dataframe(periods=10, freq='Y')
forecast = model.predict(future)

fig7 = px.line(forecast, x='ds', y='yhat', title=f'Forecasted CO₂ Emissions for {forecast_country} (Next 10 Years)')
fig7.add_scatter(x=country_data['ds'], y=country_data['y'], mode='markers', name='Historical')
st.plotly_chart(fig7)

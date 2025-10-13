import pandas as pd
import numpy as np

df = pd.read_csv(r'D:\SC_GRP\git_clone\data\raw\original_vs_normalized.csv') #("D:\SC_GRP\git_clone\data\original_vs_normalized.csv")
countries = df["REFERENCE_AREA"].unique()

df_gdp=pd.read_excel(r'D:\SC_GRP\git_clone\data\raw\wb_all_country_gdp_per_cap_ppp_raw.xls')
# print(df_gdp.columns)

# Pivot to long format
df_long = pd.melt(df_gdp,
                  id_vars=['Country Name', 'Country Code', 'Indicator Name', 'Indicator Code'],
                  var_name='Year',
                  value_name='GDP_PER_CAP')

# Convert Year to integer
df_long['Year'] = df_long['Year'].astype(int)

# If you want to drop the indicator columns (since all rows are GDP per capita)
df_long = df_long[['Country Name', 'Country Code', 'Year', 'GDP_PER_CAP']]

# print(df_long.head())

# Filter for the EU countries
df_long = df_long[df_long['Country Name'].isin(countries)]

# Reset index after filtering
df_long = df_long.reset_index(drop=True)

print(f"Filtered to {len(countries)} countries")
print(f"Resulting rows: {len(df_long)}")

# Save to CSV files
df_long.to_csv(r'D:\SC_GRP\git_clone/data/analysis/eu_gdp_per_cap_ppp.csv')
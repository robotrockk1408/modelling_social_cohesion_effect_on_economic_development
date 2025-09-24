import pandas as pd
from scipy.stats import zscore
import numpy as np
df = pd.read_csv("data/raw/oecd_eu_life_satisfaction.csv", dtype=str)  # read as string first to avoid silent coercion

df = df.rename(columns={'Domain': 'Domain full', "Time period":"Time period full", "Measure": "Measure full"})

# Normalize column names
df.columns = (df.columns.str.strip()
                        .str.upper()
                        .str.replace(r"\s+", "_", regex=True))

# print(df.iloc[:, :6].head())
# Parse numerics (respect European decimals & thousand seps if present)
num_cols = ["OBS_VALUE"]
df[num_cols] = (df[num_cols]
                .replace({",":""}, regex=True)  # drop thousands if needed
                .apply(pd.to_numeric, errors="coerce"))

# print(df["MEASURE_FULL"].nunique())

# # deduplicate and sort
df = (df.drop_duplicates(subset=["REF_AREA", "REFERENCE_AREA",
                                 "MEASURE", "MEASURE_FULL", "UNIT_MEASURE", "UNIT_OF_MEASURE",
                              "DOMAIN", "DOMAIN_FULL", "TIME_PERIOD", "OBS_STATUS"])
        .sort_values(["MEASURE","UNIT_MEASURE","REF_AREA","TIME_PERIOD"]))

# Check for breaks and outliers
df["POPDIF"] = df.groupby(["REF_AREA", "MEASURE_FULL", "UNIT_MEASURE", "TIME_PERIOD"])["OBS_VALUE"].pct_change()
outliers = df[abs(df["POPDIF"]) > 0.5]
print(outliers)

# Define the mapping only for Gender wage gap
unit_mapping = {
    'PT_WG_SAL_M_D': 'Same Decile',
    'PT_WG_SAL_M_MEDIAN': 'Median'
}

# Apply custom naming only to Gender wage gap rows
def create_measure_unit(row):
    if row['MEASURE_FULL'] == 'Gender wage gap':
        return f"Gender wage gap ({unit_mapping.get(row['UNIT_MEASURE'], row['UNIT_MEASURE'])})"
    else:
        return row['MEASURE_FULL']  # Keep original name for all other measures

df['MEASURE_FULL'] = df.apply(create_measure_unit, axis=1)
# Output clean CSV
df.to_csv("data/raw/clean_oecd.csv", index=False)

# Pivot MEASURE_FULL to columns
wide = df.pivot_table(index=["REF_AREA", "REFERENCE_AREA", "TIME_PERIOD"],
                      columns="MEASURE_FULL", values="OBS_VALUE").reset_index()

for value in df['MEASURE_FULL'].unique():
    print(value)

# CONTINUE FROM HERE

# Rebase values to the base year
# rebasing an index to 2015=100 for each COUNTRY/SUBJECT
# def rebase(g):
#     base = g.loc[g["DATE"].dt.year==2015, "VALUE"].mean()
#     g["VALUE_REBASED"] = g["VALUE"] / base * 100 if pd.notna(base) else pd.NA
#     return g
# df = df.groupby(["COUNTRY","SUBJECT"], group_keys=False).apply(rebase)
#
# #

# Normalization
columns_to_normalize = [
    'Homicides',
    'Feeling safe at night',
    'Not feeling safe at night',
    'Road deaths',
    'Life satisfaction',
    'Households and NPISHs net adjusted disposable income per capita',
    'Median net wealth',
    'Household disposable income below the relative income poverty line',
    'Difficulty making ends meet',
    'Employment rate',
    "Gender wage gap (Same Decile)",
    "Gender wage gap (Median)",
    'Long-term unemployment rate',
    'Youth not in employment, education or training',
    'Labour market insecurity',
    'Average annual gross earnings',
    'Full-time employees earning less than two-thirds of gross median earnings',
    'Job satisfaction',
    'Households living in overcrowded conditions',
    'Housing affordability',
    'Housing cost overburden',
    'Households with internet access at home',
    'Inability to keep home adequately warm',
    'Time off',
    'Long unpaid working hours',
    'Gender gap in working hours',
    'Satisfaction with time use',
    'Life expectancy at birth',
    'Perceived health as positive',
    'Perceived health as negative',
    'Deaths from suicide, alcohol, drugs',
    'Self-reported depression',
    'Students with low skills in reading, mathematics and science',
    'Adults with low numeracy skills',
    'Adults with low literacy skills',
    'Social support',
    'Lack of social support',
    'Time spent in social interactions',
    'Satisfaction with personal relationships',
    'Feeling lonely',
    'Having a say in government',
    'Not having a say in government',
    'Voter turnout',
    'Access to green space',
    'Exposed to air pollution'
]

# Check which columns exist in the dataframe
existing_columns = [col for col in columns_to_normalize if col in wide.columns]
missing_columns = [col for col in columns_to_normalize if col not in wide.columns]

print(f"Found {len(existing_columns)} columns to normalize")
if missing_columns:
    print(f"Missing columns: {missing_columns}")

for col in existing_columns:
    wide[f'{col}_zscore'] = zscore(wide[col], nan_policy='omit')

# Alternative: normalize all at once (creates new columns with _zscore suffix)
# df_normalized = df.copy()
# for col in existing_columns:
#     df_normalized[f'{col}_zscore'] = (df[col] - df[col].mean()) / df[col].std()

print("Normalization complete. New columns created with '_zscore' suffix.")
# OUTPUT CSV JUST IN CASE
# Get all original columns that are NOT the ones being normalized
id_cols = [col for col in wide.columns if col not in existing_columns and not col.endswith('_zscore')]
# Save original + normalized columns side by side for comparison
comparison_cols = id_cols + existing_columns + [f'{col}_zscore' for col in existing_columns]
wide[comparison_cols].to_csv("data/raw/original_vs_normalized.csv", index=False)

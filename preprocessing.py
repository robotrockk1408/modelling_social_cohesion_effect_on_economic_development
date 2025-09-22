import pandas as pd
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

# Example: pivot measures to columns, if that helps analysis
wide = df.pivot_table(index=["REF_AREA", "REFERENCE_AREA", "UNIT_MEASURE", "UNIT_OF_MEASURE",
                              "DOMAIN", "DOMAIN_FULL", "TIME_PERIOD"],
                      columns="MEASURE_FULL", values="OBS_VALUE").reset_index()

# print(wide.iloc[:, 30:35].head())

# CONTINUE FROM HERE

# Rebase values to the base year
# rebasing an index to 2015=100 for each COUNTRY/SUBJECT
# def rebase(g):
#     base = g.loc[g["DATE"].dt.year==2015, "VALUE"].mean()
#     g["VALUE_REBASED"] = g["VALUE"] / base * 100 if pd.notna(base) else pd.NA
#     return g
# df = df.groupby(["COUNTRY","SUBJECT"], group_keys=False).apply(rebase)
#
# # deduplicate and sort
# df = (df.drop_duplicates(subset=["LOCATION","DATE","SUBJECT","MEASURE","UNIT"])
#         .sort_values(["LOCATION","DATE","SUBJECT","MEASURE"]))
#
# handle missing values
# df["VALUE"] = df["VALUE"].astype("float64")
#
# Check for breaks and outliers
# df["POPDIF"] = df.groupby(["COUNTRY", "SUBJECT"])["VALUE"].pct_change()
#
# OUTPUT CSV JUST IN CASE
import pandas as pd
# Read cleaned data
df=pd.read_csv('data/raw/clean_oecd.csv', dtype=str)
# Step 1: Create a lookup table for measures and their units
measure_units_lookup = (df[['MEASURE_FULL', "MEASURE", 'UNIT_OF_MEASURE', 'UNIT_MEASURE', "DOMAIN", "DOMAIN_FULL"]]
                       .drop_duplicates()
                       .set_index('MEASURE_FULL'))

# Save the lookup table for reference
measure_units_lookup.to_csv('data/raw/measure_units_domain_lookup.csv')
import numpy as np
import pandas as pd

import os
from pprint import pprint
data_directory = '/home/dirk/Documents/GitHub/data'
os.chdir(data_directory)


# market_cap = pd.read_csv("marketcap20.csv")
# market_cap.rename(columns={"date": "DATE"}, inplace=True)
# market_cap["DATE"] = pd.to_datetime(market_cap["DATE"])
# market_cap["DATE"] = market_cap["DATE"] + pd.offsets.MonthEnd(0)
# print(market_cap.head())
# print(market_cap.tail())
# print(market_cap.dtypes)
company_data = pd.read_csv("GKX_20201231.csv")
company_data['DATE'] = pd.to_datetime(company_data['DATE'], format='%Y%m%d')
company_data["DATE"] = company_data["DATE"] + pd.offsets.MonthEnd(0)
company_data = company_data[company_data["DATE"] <= '2016-12-31']
print(company_data.head())
print(company_data.tail())
print(company_data.dtypes)
# merged_df = pd.merge(company_data, market_cap, on="DATE", how="left")
# filtered_df = merged_df[(merged_df['prc'] >= 5) & (merged_df['MCAP'] < merged_df['SHROUT'] * merged_df['prc'])]
company_data["MCAP"] = company_data["SHROUT"] * company_data["prc"]
sorted_comp_data = company_data.sort_values(by=["DATE", "MCAP"], ascending=[True, False])
top = sorted_comp_data.groupby("DATE").head(1000)
bottom = sorted_comp_data.groupby("DATE").tail(1000)
# print(filtered_df.head())
# print(filtered_df.columns.tolist())
# filtered_df.to_csv("GKX_large_caps.csv", index=False)
# filtered_df.drop(["prc", "SHROUT", "MCAP", "mve0"], axis=1, inplace=True)
# filtered_df.to_csv("GKX_large_caps_clean.csv", index=False)
# print(filtered_df.tail())

print(sorted_comp_data.head())
print(sorted_comp_data.columns.tolist())
print(list(sorted_comp_data.dtypes))
top.to_pickle("GKX_1000_large_caps.pkl")
bottom.to_pickle("GKX_1000_small_caps.pkl")

top.drop(["prc", "SHROUT", "MCAP", "mve0"], axis=1, inplace=True)
bottom.drop(["prc", "SHROUT", "MCAP", "mve0"], axis=1, inplace=True)

top.to_pickle("GKX_1000_large_caps_clean.pkl")
bottom.to_pickle("GKX_1000_small_caps_clean.pkl")

print(sorted_comp_data.tail())
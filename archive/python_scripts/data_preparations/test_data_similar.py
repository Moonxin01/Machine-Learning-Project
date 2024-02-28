import gc

import numpy as np
import pandas as pd

import os
from pprint import pprint

from tqdm import tqdm

data_directory = '/home/dirk/Documents/GitHub/data'
os.chdir(data_directory)


# company_data = pd.read_csv("GKX_20201231.csv")
# company_data2 = pd.read_csv("datashare.csv")
company_data = pd.read_pickle("first_data.pkl")
# company_data.reset_index(inplace=True)
# company_data.drop(columns="index", inplace=True)
# company_data = company_data[company_data["DATE"] <= 20161230]
# company_data.to_pickle("first_data.pkl")
company_data2 = pd.read_pickle("origional_data.pkl")

company_data.drop(columns=['SHROUT', 'RET', 'mve0', 'prc'],inplace=True)
company_data = company_data[sorted(company_data.columns)]
company_data2 = company_data2[sorted(company_data2.columns)]

print(company_data.head().to_string())
print(company_data2.head().to_string())
print(company_data.tail())
print(company_data2.tail())
print(company_data.columns.tolist())
print(company_data2.columns.tolist())
print(set(company_data.columns) - set(company_data2.columns))
print(set(company_data2.columns) - set(company_data.columns))
print(len(company_data))
print(len(company_data2))

df1 = company_data[["permno", "DATE"]]
df2 = company_data2[["permno", "DATE"]]


def dataframe_to_tuples_set(df):
    return {tuple(row) for _, row in tqdm(df.iterrows())}

# Convert rows to tuples and store them in sets
set1 = dataframe_to_tuples_set(df1)
set2 = dataframe_to_tuples_set(df2)

# Rows present in df1 but not in df2
only_in_df1 = set1 - set2

# Rows present in df2 but not in df1
only_in_df2 = set2 - set1
print(len(only_in_df1))
print(set(x[0] for x  in only_in_df1))
print(set(x[1] for x  in only_in_df1))

print(len(only_in_df2))
print(sorted(set(x[0] for x  in only_in_df2)))
print(sorted(set(x[1] for x  in only_in_df2)))

# print("Rows present in df1 but not in df2:")
# for row in only_in_df1:
#     print(row)
#
# print("\nRows present in df2 but not in df1:")
# for row in only_in_df2:
#     print(row)



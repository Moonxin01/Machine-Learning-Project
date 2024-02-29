import numpy as np
import pandas as pd

import os
from pprint import pprint
data_directory = '/home/dirk/Documents/GitHub/data'
os.chdir(data_directory)

company_data = pd.read_csv("CRSP_Data.csv")
df = company_data[company_data["EXCHCD"] == 1]
df = df[["PERMNO", "date", "SHROUT", "PRC"]]
df['MCAP'] = df['SHROUT'] * df['PRC']
grouped = df.groupby('date')
percentile_20 = grouped['MCAP'].quantile(0.20)
print(percentile_20)
percentile_20.to_csv("marketcap20.csv")
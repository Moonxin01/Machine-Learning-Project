import pandas as pd

import os
from pprint import pprint
data_directory = '/home/dirk/Documents/GitHub/data'
os.chdir(data_directory)
df = pd.read_csv("GKX_large_caps_clean.csv")
print(df['permno'].nunique())
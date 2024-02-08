import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os
import warnings
from tqdm import tqdm
import gc
warnings.filterwarnings('ignore')

data_directory = '/home/dirk/Documents/GitHub/data'
os.chdir(data_directory)


df = pd.read_csv("final.csv")
print(df.columns.tolist())
print(df.head())
print(df.tail())

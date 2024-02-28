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

df = pd.read_pickle("1000/train_big_1000.pkl")
# df = df.astype(float)
print(df.columns.tolist())
print(df.head().to_string())
print(df.tail())

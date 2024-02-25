from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import gc # garbage collection module to release memory usage in time
import time
import warnings

from tqdm import tqdm

data_directory = '/home/dirk/Documents/GitHub/data/replication'
os.chdir(data_directory)
warnings.filterwarnings('ignore')

def convert_csv_to_pkl(new_file_name:str, old_file_name:str=None, df:pd.DataFrame=None):
    if not df:
        df = pd.read_csv(old_file_name + ".csv")
        new_file_name += ".pkl"
        df.to_pickle(new_file_name)
    if df:
        df.to_pickle(new_file_name + ".pkl")


def select_daterange(start:int, end:int, df:pd.DataFrame):
    data_ch = df
    data_ch = data_ch[(data_ch['DATE'] >= start) & (data_ch['DATE'] <= end)].reset_index(drop=True)
    data_ch['DATE'] = pd.to_datetime(data_ch['DATE'], format='%Y%m%d') + pd.offsets.MonthEnd(0)
    return data_ch


def characteristics(df:pd.DataFrame) -> List:
    return list(set(df.columns).difference({'permno','DATE','SHROUT','mve0','sic2','RET','prc'}))





stdt, nddt = 19570101, 20161231
# stdt, nddt = 20010101, 20201231



# # convert_csv_to_pkl(new_file_name="GKX_20010101_20201231", old_file_name="GKX_20201231")
# # load firm characteristics data
# data_ch_pkl = pd.read_pickle("GKX_20010101_20201231.pkl")
# # characteristics = characteristics(data_ch_pkl)
# # print(data_ch_pkl.head())
# data_ch_pkl1 = pd.read_pickle("GKX_19570101_20161231.pkl")
# print(data_ch_pkl1.head())
#
# data_ch_pkl1 = select_daterange(start=stdt, end=nddt, df=data_ch_pkl1)
# characteristics = characteristics(data_ch_pkl1)
# print(data_ch_pkl1.head())

#dataset selection
# data_ch = pd.read_pickle("GKX_20010101_20201231.pkl")
# data_ch = pd.read_pickle("GKX_19570101_20161231.pkl")
data_ch =  pd.read_pickle("GKX_20201231.pkl")
# print(data_ch.head())
# print(data_ch.tail())
# data_ch.to_pickle("GKX_20201231.pkl")
data_ch = select_daterange(start=stdt, end=nddt, df=data_ch)
print("cut of data before 1957 and after 2016")
# data_ch_top = data_ch.sort_values('mvel1',ascending=False).groupby('DATE').head(1000).reset_index(drop=True)
data_ch_bot = data_ch.sort_values('mvel1',ascending=False).groupby('DATE').tail(1000).reset_index(drop=True)
print("split to top and bottom")
characteristics = characteristics(data_ch)
# for ch in tqdm(characteristics):
#      data_ch[ch] = data_ch.groupby('DATE')[ch].transform(lambda x: x.fillna(x.median()))
# for ch in tqdm(characteristics):
#      data_ch_top[ch] = data_ch_top.groupby('DATE')[ch].transform(lambda x: x.fillna(x.median()))
for ch in tqdm(characteristics):
     data_ch_bot[ch] = data_ch_bot.groupby('DATE')[ch].transform(lambda x: x.fillna(x.median()))
print("transformed missing values with median")
# for ch in tqdm(characteristics):
#     data_ch_top[ch] = data_ch_top[ch].fillna(0)
for ch in tqdm(characteristics):
    data_ch_bot[ch] = data_ch_bot[ch].fillna(0)
# print(data_ch.isnull().sum())
# print(data_ch.columns[data_ch.isnull().sum() != 0])
print("filled 0 values")
# get dummies for SIC code
def get_sic_dummies(data_ch):
    sic_dummies = pd.get_dummies(data_ch['sic2'].fillna(999).astype(int),prefix='sic').drop('sic_999',axis=1)
    data_ch_d = pd.concat([data_ch,sic_dummies],axis=1)
    data_ch_d.drop(['prc','SHROUT','mve0','sic2'],inplace=True,axis=1)
    return data_ch_d

# data_ch_full = get_sic_dummies(data_ch=data_ch)
# data_ch_top = get_sic_dummies(data_ch=data_ch_top)
data_ch_bot = get_sic_dummies(data_ch=data_ch_bot)

print("filled_sig_dummies")

data_ma = pd.read_csv('PredictorData2022.csv')
data_ma = data_ma[(data_ma['yyyymm']>=stdt//100)&(data_ma['yyyymm']<=nddt//100)].reset_index(drop=True)

# construct predictor
ma_predictors = ['dp_sp','ep_sp','bm_sp','ntis','tbl','tms','dfy','svar']
data_ma['Index'] = data_ma['Index'].str.replace(',','').astype('float64')
data_ma['dp_sp'] = data_ma['D12']/data_ma['Index']
data_ma['ep_sp'] = data_ma['E12']/data_ma['Index']
data_ma.rename({'b/m':'bm_sp'},axis=1,inplace=True)
data_ma['tms'] = data_ma['lty']-data_ma['tbl']
data_ma['dfy'] = data_ma['BAA']-data_ma['AAA']
data_ma = data_ma[['yyyymm']+ma_predictors]
data_ma['yyyymm'] = pd.to_datetime(data_ma['yyyymm'],format='%Y%m')+pd.offsets.MonthEnd(0)
# print(data_ma.head())
print("did marcro data")
from sklearn.preprocessing import MinMaxScaler

def interactions(data_ch, data_ma, characteristics, ma_predictors, minmax=True):
    # construct interactions between firm characteristics and macroeconomic predictors
    data = data_ch.copy()
    data_ma_long = pd.merge(data[['DATE']],data_ma,left_on='DATE',right_on='yyyymm',how='left')
    data = data.reset_index(drop=True)
    data_ma_long = data_ma_long.reset_index(drop=True)
    for fc in characteristics:
        for mp in ma_predictors:
            data[fc+'*'+mp] = data[fc]*data_ma_long[mp]

    features = list(set(data.columns).difference({'permno','DATE','RET'})) # a list storing all 920 features used
    if minmax:
        X = MinMaxScaler((-1,1)).fit_transform(data[features])
        X = pd.DataFrame(X, columns=features)
    else:
        X = data[features]
    y = data['RET']
    print(f"The shape of the data is: {data.shape}")
    return X, y


stdt_vld = np.datetime64('1975-01-31')
stdt_tst = np.datetime64('1987-01-31')
# stdt_vld = np.datetime64('2009-01-31')
# stdt_tst = np.datetime64('2015-01-31')

def trn_vld_tst(data):

    # training setstdt_vld = np.datetime64('2001-01-31')
    X_trn, y_trn = interactions(data[data['DATE']<stdt_vld],data_ma[data_ma['yyyymm']<stdt_vld],characteristics,ma_predictors)

    # validation set
    X_vld, y_vld = interactions(data[(data['DATE']<stdt_tst)&(data['DATE']>=stdt_vld)],data_ma[(data_ma['yyyymm']<stdt_tst)&(data_ma['yyyymm']>=stdt_vld)],characteristics,ma_predictors)

    # testing set
    X_tst, y_tst = interactions(data[data['DATE']>=stdt_tst],data_ma[data_ma['yyyymm']>=stdt_tst],characteristics,ma_predictors)
    return (
        X_trn,
        X_vld,
        X_tst,
        y_trn,
        y_vld,
        y_tst
    )
#
# X_trn, X_vld, X_tst, y_trn, y_vld, y_tst = trn_vld_tst(data_ch_top)
# X_trn.to_pickle("top/x_train.pkl")
# X_vld.to_pickle("top/x_validate.pkl")
# X_tst.to_pickle("top/x_test.pkl")
# y_trn.to_pickle("top/y_train.pkl")
# y_vld.to_pickle("top/y_validate.pkl")
# y_tst.to_pickle("top/y_test.pkl")

X_trn, X_vld, X_tst, y_trn, y_vld, y_tst = trn_vld_tst(data_ch_bot)
X_trn.to_pickle("bottom/x_train.pkl")
X_vld.to_pickle("bottom/x_validate.pkl")
X_tst.to_pickle("bottom/x_test.pkl")
y_trn.to_pickle("bottom/y_train.pkl")
y_vld.to_pickle("bottom/y_validate.pkl")
y_tst.to_pickle("bottom/y_test.pkl")


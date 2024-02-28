import pandas as pd
import numpy as np

import os
import warnings
from tqdm import tqdm

warnings.filterwarnings('ignore')

data_directory = '/home/dirk/Documents/GitHub/data'
os.chdir(data_directory)


big_df = pd.read_pickle("GKX_1000_large_caps_clean.pkl")
small_df = pd.read_pickle("GKX_1000_small_caps_clean.pkl")
df_market_predictors = pd.read_csv('PredictorData2022.csv')

characteristics = list(set(big_df.columns).difference({'permno', 'DATE', 'sic2', 'RET'}))

def fill_na(df: pd.DataFrame):
    for ch in tqdm(characteristics):
        df[ch] = df.groupby('DATE')[ch].transform(lambda x: x.fillna(x.median()))
    for ch in tqdm(characteristics):
        df[ch] = df[ch].fillna(0)
    return df


def get_sic_dummies(df: pd.DataFrame):
    sic_dummies = pd.get_dummies(df['sic2'].fillna(999).astype(int),prefix='sic').drop('sic_999',axis=1)
    print(len(sic_dummies.columns.tolist()))
    print(sic_dummies.columns.tolist())
    df = pd.concat([df,sic_dummies],axis=1)
    df.drop(['sic2'],inplace=True,axis=1)
    return df

big_df = get_sic_dummies(fill_na(big_df))
small_df = get_sic_dummies(fill_na(small_df))
print(big_df.head())
print(big_df.columns.tolist())
print(small_df.head())
print(small_df.columns.tolist())


big_df.to_pickle("GKX_1000_large_caps_clean_with_sicdummy.pkl")
small_df.to_pickle("GKX_1000_small_caps_clean_with_sicdummy.pkl")
# stdt = 195703
# nddt = 201612
# df_market_predictors = df_market_predictors[(df_market_predictors['yyyymm']>=stdt)&(df_market_predictors['yyyymm']<=nddt)].reset_index(drop=True)
# # construct predictor
# ma_predictors = ['dp_sp','ep_sp','bm_sp','ntis','tbl','tms','dfy','svar']
# df_market_predictors['Index'] = df_market_predictors['Index'].str.replace(',','').astype('float64')
# df_market_predictors['dp_sp'] = df_market_predictors['D12']/df_market_predictors['Index']
# df_market_predictors['ep_sp'] = df_market_predictors['E12']/df_market_predictors['Index']
# df_market_predictors.rename({'b/m':'bm_sp'},axis=1,inplace=True)
# df_market_predictors['tms'] = df_market_predictors['lty']-df_market_predictors['tbl']
# df_market_predictors['dfy'] = df_market_predictors['BAA']-df_market_predictors['AAA']
# df_market_predictors = df_market_predictors[['yyyymm']+ma_predictors]
# df_market_predictors['yyyymm'] = pd.to_datetime(df_market_predictors['yyyymm'],format='%Y%m')+pd.offsets.MonthEnd(0)
# print(df_market_predictors.head())
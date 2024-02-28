import datetime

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


big_df = pd.read_pickle("old/GKX_1000_large_caps_clean_with_sicdummy.pkl")
small_df = pd.read_pickle("old/GKX_1000_small_caps_clean_with_sicdummy.pkl")

big_df["DATE"] = pd.to_datetime(big_df["DATE"])
small_df["DATE"] = pd.to_datetime(small_df["DATE"])

df_market_predictors = pd.read_csv('PredictorData2022.csv')
characteristics = ['invest', 'pricedelay', 'lev', 'pchsale_pchrect', 'ear', 'pctacc', 'indmom', 'age', 'nincr', 'mom12m', 'chtx', 'rd_mve', 'rd_sale', 'maxret', 'mve_ia', 'cash', 'std_dolvol', 'pchcapx_ia', 'cfp', 'pchgm_pchsale', 'acc', 'salerec', 'std_turn', 'mvel1', 'roavol', 'beta', 'cfp_ia', 'ill', 'baspread', 'rsup', 'mom1m', 'convind', 'pchcurrat', 'aeavol', 'bm_ia', 'ms', 'tang', 'lgr', 'secured', 'zerotrade', 'realestate', 'rd', 'cashdebt', 'chcsho', 'cinvest', 'gma', 'grcapx', 'roaq', 'herf', 'bm', 'pchdepr', 'quick', 'chpmia', 'dy', 'operprof', 'pchsale_pchinvt', 'salecash', 'chinv', 'sin', 'betasq', 'mom6m', 'roeq', 'pchsaleinv', 'mom36m', 'divo', 'retvol', 'chatoia', 'pchsale_pchxsga', 'saleinv', 'chmom', 'tb', 'dolvol', 'egr', 'depr', 'securedind', 'turn', 'pchquick', 'stdcf', 'sp', 'ep', 'cashpr', 'orgcap', 'divi', 'grltnoa', 'stdacc', 'currat', 'absacc', 'roic', 'sgr', 'agr', 'ps', 'hire', 'idiovol', 'chempia']
macro_vars = ['dp_sp', 'ep_sp', 'bm_sp', 'ntis', 'tbl', 'tms', 'dfy', 'svar']


stdt = 195703
nddt = 201612
df_market_predictors['yyyymm'] = df_market_predictors['yyyymm'] - 100
df_market_predictors = df_market_predictors[(df_market_predictors['yyyymm']>=stdt)&(df_market_predictors['yyyymm']<=nddt)].reset_index(drop=True)
# construct predictor
ma_predictors = ['dp_sp','ep_sp','bm_sp','ntis','tbl','tms','dfy','svar']
df_market_predictors['Index'] = df_market_predictors['Index'].str.replace(',','').astype('float64')
df_market_predictors['dp_sp'] = df_market_predictors['D12']/df_market_predictors['Index']
df_market_predictors['ep_sp'] = df_market_predictors['E12']/df_market_predictors['Index']
df_market_predictors.rename({'b/m':'bm_sp'},axis=1,inplace=True)
df_market_predictors['tms'] = df_market_predictors['lty']-df_market_predictors['tbl']
df_market_predictors['dfy'] = df_market_predictors['BAA']-df_market_predictors['AAA']
df_market_predictors = df_market_predictors[['yyyymm']+ma_predictors]
df_market_predictors['yyyymm'] = pd.to_datetime(df_market_predictors['yyyymm'],format='%Y%m')+pd.offsets.MonthEnd(0)
df_market_predictors.rename({"yyyymm": "DATE"}, axis=1 ,inplace=True)
# print(df[['DATE','invest', 'pricedelay', 'lev', 'pchsale_pchrect', 'ear', 'pctacc', 'indmom', 'age', 'nincr', 'mom12m', 'chtx', 'rd_mve', 'rd_sale', 'maxret', 'mve_ia', 'cash', 'std_dolvol', 'pchcapx_ia', 'cfp', 'pchgm_pchsale', 'acc', 'salerec', 'std_turn', 'mvel1', 'roavol', 'beta', 'cfp_ia', 'ill', 'baspread', 'rsup', 'mom1m', 'convind', 'pchcurrat', 'aeavol', 'bm_ia', 'ms', 'tang', 'lgr', 'secured', 'zerotrade', 'realestate', 'rd', 'cashdebt', 'chcsho', 'cinvest', 'gma', 'grcapx', 'roaq', 'herf', 'bm', 'pchdepr', 'quick', 'chpmia', 'dy', 'operprof', 'pchsale_pchinvt', 'salecash', 'chinv', 'sin', 'betasq', 'mom6m', 'roeq', 'pchsaleinv', 'mom36m', 'divo', 'retvol', 'chatoia', 'pchsale_pchxsga', 'saleinv', 'chmom', 'tb', 'dolvol', 'egr', 'depr', 'securedind', 'turn', 'pchquick', 'stdcf', 'sp', 'ep', 'cashpr', 'orgcap', 'divi', 'grltnoa', 'stdacc', 'currat', 'absacc', 'roic', 'sgr', 'agr', 'ps', 'hire', 'idiovol', 'chempia']
# ].head())
# print(df[['DATE','invest', 'pricedelay', 'lev', 'pchsale_pchrect', 'ear', 'pctacc', 'indmom', 'age', 'nincr', 'mom12m', 'chtx', 'rd_mve', 'rd_sale', 'maxret', 'mve_ia', 'cash', 'std_dolvol', 'pchcapx_ia', 'cfp', 'pchgm_pchsale', 'acc', 'salerec', 'std_turn', 'mvel1', 'roavol', 'beta', 'cfp_ia', 'ill', 'baspread', 'rsup', 'mom1m', 'convind', 'pchcurrat', 'aeavol', 'bm_ia', 'ms', 'tang', 'lgr', 'secured', 'zerotrade', 'realestate', 'rd', 'cashdebt', 'chcsho', 'cinvest', 'gma', 'grcapx', 'roaq', 'herf', 'bm', 'pchdepr', 'quick', 'chpmia', 'dy', 'operprof', 'pchsale_pchinvt', 'salecash', 'chinv', 'sin', 'betasq', 'mom6m', 'roeq', 'pchsaleinv', 'mom36m', 'divo', 'retvol', 'chatoia', 'pchsale_pchxsga', 'saleinv', 'chmom', 'tb', 'dolvol', 'egr', 'depr', 'securedind', 'turn', 'pchquick', 'stdcf', 'sp', 'ep', 'cashpr', 'orgcap', 'divi', 'grltnoa', 'stdacc', 'currat', 'absacc', 'roic', 'sgr', 'agr', 'ps', 'hire', 'idiovol', 'chempia']
# ].tail())
# print(df_market_predictors.head())
# print(df_market_predictors.tail())

big_merged_df = pd.merge(big_df, df_market_predictors, on='DATE', how='left')
small_merged_df = pd.merge(small_df, df_market_predictors, on='DATE', how="left")
del small_df
del big_df
del df_market_predictors
gc.collect()
for comp_char in tqdm(characteristics):
    for macro_var in macro_vars:
        small_merged_df[f'{comp_char}_{macro_var}'] = small_merged_df[comp_char] * small_merged_df[macro_var]

for comp_char in tqdm(characteristics):
    for macro_var in macro_vars:
        big_merged_df[f'{comp_char}_{macro_var}'] = big_merged_df[comp_char] * big_merged_df[macro_var]



# print(merged_df.head())
# print(merged_df.columns.tolist())
# print(merged_df.tail())

start = np.datetime64('1957-03-31')
cutoff1 = np.datetime64('1975-01-31')
cutoff2 = np.datetime64('1987-01-31')

# print(date:= datetime.datetime.now())
# # merged_df[merged_df["DATE"] < cutoff1].to_csv("train_500.csv", index=False)
# print(timespend1 := datetime.datetime.now() - date)
# merged_df[(merged_df["DATE"] < cutoff1) & (merged_df["DATE"] > start)].to_pickle("train_500.pkl")
# print(timespend2 := datetime.datetime.now() - timespend1 - date)
# # merged_df[(merged_df['DATE'] < cutoff2) & (merged_df['DATE'] >= cutoff1)].to_csv("validate_500.csv", index=False)
# print(timespend3 := datetime.datetime.now() - timespend1 - timespend2 - date)
# merged_df[(merged_df['DATE'] < cutoff2) & (merged_df['DATE'] >= cutoff1)].to_pickle("validate_500.pkl")
# print(timespend4 := datetime.datetime.now() - timespend1 - timespend2 - timespend3 - date)
# # merged_df[merged_df["DATE"] >= cutoff2].to_csv("test_500.csv", index=False)
# print(timespend5 := datetime.datetime.now() - timespend1 - timespend2 -timespend3 - timespend4 - date)
# merged_df[merged_df["DATE"] >= cutoff2].to_pickle("test_500.pkl")
# print(timespend6 := datetime.datetime.now() - timespend1 - timespend2 - timespend3 - timespend4 - timespend5 - date)
big_merged_df[(big_merged_df["DATE"] < cutoff1) & (big_merged_df["DATE"] > start)].to_pickle("train_big_1000.pkl")
big_merged_df[(big_merged_df['DATE'] < cutoff2) & (big_merged_df['DATE'] >= cutoff1)].to_pickle("validate_big_1000.pkl")
big_merged_df[big_merged_df["DATE"] >= cutoff2].to_pickle("test_big_1000.pkl")

small_merged_df[(small_merged_df["DATE"] < cutoff1) & (small_merged_df["DATE"] > start)].to_pickle("train_small_1000.pkl")
small_merged_df[(small_merged_df['DATE'] < cutoff2) & (small_merged_df['DATE'] >= cutoff1)].to_pickle("validate_small_1000.pkl")
small_merged_df[small_merged_df["DATE"] >= cutoff2].to_pickle("test_small_1000.pkl")
# merged_df.to_csv("final.csv", index=False)

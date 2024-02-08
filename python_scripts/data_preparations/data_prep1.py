import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import gc
import  time
import warnings

data_directory = '/home/dirk/Documents/GitHub/data'
os.chdir(data_directory)
warnings.filterwarnings('ignore')


# start date and end date of the sample
#stdt, nddt = 19570301, 20161231
stdt, nddt = 19570301, 20161231

# load firm characteristics data
data_ch = pd.read_csv('GKX_20201231.csv')
data_ch = data_ch[(data_ch['DATE']>=stdt)&(data_ch['DATE']<=nddt)].reset_index(drop=True)
data_ch['DATE'] = pd.to_datetime(data_ch['DATE'],format='%Y%m%d')+pd.offsets.MonthEnd(0)
# data_ch.to_csv("GKX_19570301_20201231.csv", index=False)
characteristics = list(set(data_ch.columns).difference({'permno','DATE','SHROUT','mve0','sic2','RET','prc'}))

print(data_ch.head())

num_stocks = data_ch['permno'].nunique()

print("Number of unique stocks:", num_stocks)

monthly_stock_counts = data_ch.groupby(data_ch['DATE'].dt.to_period("M"))['permno'].nunique().reset_index()

# Calculate the average number of unique stocks per month
average_stocks_per_month = monthly_stock_counts['permno'].mean()

print("Average number of unique stocks per month:", average_stocks_per_month)
print(data_ch.isnull().sum())
# fill na with cross-sectional median
for ch in characteristics:
    data_ch[ch] = data_ch.groupby('DATE')[ch].transform(lambda x: x.fillna(x.median()))
print(data_ch.isnull().sum())

for ch in characteristics:
    data_ch[ch] = data_ch[ch].fillna(0)

data_ch.columns[data_ch.isnull().sum() != 0]

def fill_na(data_ch, characteristics):
    for ch in characteristics:
         data_ch[ch] = data_ch.groupby('DATE')[ch].transform(lambda x: x.fillna(x.median()))
    for ch in characteristics:
         data_ch[ch] = data_ch[ch].fillna(0)
    return data_ch

data_ch = fill_na(data_ch, characteristics)
print(data_ch.head())

def get_sic_dummies(data_ch):
    sic_dummies = pd.get_dummies(data_ch['sic2'].fillna(999).astype(int),prefix='sic').drop('sic_999',axis=1)
    data_ch_d = pd.concat([data_ch,sic_dummies],axis=1)
    data_ch_d.drop(['prc','SHROUT','mve0','sic2'],inplace=True,axis=1)
    return data_ch_d
data_ch_d = get_sic_dummies(data_ch)
sic_dummies_counts = data_ch_d.filter(like='sic_').sum()
# Display the counts
print("Counts of each dummy variable:")
print(sic_dummies_counts)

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
print(data_ma.head())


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
tst_end = np.datetime64('2017-01-31')
def trn_vld_tst(data):

    # training setstdt_vld = np.datetime64('2001-01-31')
    # X_trn, y_trn = interactions(data[data['DATE']<stdt_vld],data_ma[data_ma['yyyymm']<stdt_vld],characteristics,ma_predictors)
    # print("train done")
    # validation set
    # X_vld, y_vld = interactions(data[(data['DATE']<stdt_tst)&(data['DATE']>=stdt_vld)],data_ma[(data_ma['yyyymm']<stdt_tst)&(data_ma['yyyymm']>=stdt_vld)],characteristics,ma_predictors)
    # print("validation dont")
    # # testing set
    X_tst, y_tst = interactions(data[(data['DATE']<tst_end)&(data['DATE']>=stdt_tst)],data_ma[(data_ma['yyyymm']<tst_end)&(data_ma['yyyymm']>=stdt_tst)],characteristics,ma_predictors)
    print("test done")
    return (
        # X_trn,
        # X_vld,
        X_tst,
        # y_trn,
        # y_vld,
        y_tst
    )

(
    # X_trn,
    #  X_vld,
     X_tst,
     # y_trn,
     # y_vld,
     y_tst
 ) = trn_vld_tst(data_ch)
dir = "/home/dirk/Documents/GitHub/data/processed/small"
# dir = "/Users/moritzrichter/Desktop/data/sample_split_data"
# X_trn.to_csv(f'{dir}/X_train.csv', index=False)
# y_trn.to_csv(f'{dir}/y_train.csv', index=False)

# X_vld.to_csv(f'{dir}/X_validation.csv', index=False)
# y_vld.to_csv(f'{dir}/y_validation.csv', index=False)
#
X_tst.to_csv(f'{dir}/X_test.csv', index=False)
y_tst.to_csv(f'{dir}/y_test.csv', index=False)
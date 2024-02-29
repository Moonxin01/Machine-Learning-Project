#!/usr/bin/env python
# coding: utf-8

# ### Empirical Asset Pricing via Machine Learning (Gu, Kelly and Xiu, 2020)

# This jupyter notebook is a simple version of replication code in Python of the seminal work [Gu, Kelly and Xiu (2020)](https://doi.org/10.1093/rfs/hhaa009).

# In[1]:


# Import necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import gc # garbage collection module to release memory usage in time
import time
import warnings


directory_path = '/Users/moritzrichter/Desktop/data/'
os.chdir(directory_path)
         
warnings.filterwarnings('ignore')

get_ipython().run_line_magic('matplotlib', 'inline')


# ## Data Preparation
# ### Firm Characteristics Data
# 
# The newest version of firm characteristics data are downloaded Prof [Yuan Yao](https://yao-lab.github.io/) provide a dropbox [link](https://www.dropbox.com/s/zzgjdubvv23xkfp/datashare.zip?dl=0) which takes only a few minutes to download. However, the current version ends at 2021.

# In[2]:


get_ipython().run_cell_magic('time', '', "# start date and end date of the sample\nstdt, nddt = 19570301, 20161231\n\n# load firm characteristics data\ndata_ch = pd.read_csv('GKX_20201231.csv')\ndata_ch = data_ch[(data_ch['DATE']>=stdt)&(data_ch['DATE']<=nddt)].reset_index(drop=True)\ndata_ch['DATE'] = pd.to_datetime(data_ch['DATE'],format='%Y%m%d')+pd.offsets.MonthEnd(0)\ncharacteristics = list(set(data_ch.columns).difference({'permno','DATE','SHROUT','mve0','sic2','RET','prc'}))\n\ndata_ch.head()\n")


# In[3]:


num_stocks = data_ch['permno'].nunique()

print("Number of unique stocks:", num_stocks)


# In[4]:


print("Number of columns:", len(data_ch.columns))
print("Columns:", data_ch.columns.tolist())


# - `permno`: Permanent number assigned to each security.
# - `DATE`: Date of the data.
# - `mvel1`: Monthly market value of equity (lagged one month).
# - `RET`: Holding period return.
# - `prc`: Closing price of the stock.
# - `SHROUT`: Number of shares outstanding.
# - `beta`: Beta, a measure of the stock's risk in relation to the market.
# - `betasq`: Square of beta.
# - `chmom`: Change in monthly return.
# - `dolvol`: Dollar trading volume.
# - `idiovol`: Idiosyncratic volatility.
# - `indmom`: Industry momentum.
# - `mom1m`: One-month momentum.
# - `mom6m`: Six-month momentum.
# - `mom12m`: Twelve-month momentum.
# - `mom36m`: Thirty-six-month momentum.
# - `mve0`: Market value of equity (at the beginning of the month).
# - `pricedelay`: Price delay.
# - `turn`: Trading turnover.
# - `absacc`: Absolute accruals.
# - `acc`: Accruals.
# - `age`: Age of the firm.
# - `agr`: Asset growth.
# - `cashdebt`: Cash to debt ratio.
# - `cashpr`: Cash productivity.
# - `cfp`: Cash flow to price ratio.
# - `cfp_ia`: Cash flow to price ratio for investment assets.
# - `chatoia`: Change in asset turnover.
# - `chcsho`: Change in shares outstanding.
# - `chempia`: Change in operating profitability.
# - `chinv`: Change in inventory.
# - `chpmia`: Change in profit margin.
# - `convind`: Conventional industry.
# - `currat`: Current assets to current liabilities ratio.
# - `depr`: Depreciation.
# - `divi`: Dividend yield.
# - `divo`: Dividend payout.
# - `dy`: Dividend yield.
# - `egr`: Earnings growth.
# - `ep`: Earnings to price ratio.
# - `gma`: Gross profitability.
# - `grcapx`: Growth in capital expenditures.
# - `grltnoa`: Growth in long-term net operating assets.
# - `herf`: Herfindahl index.
# - `hire`: Internal growth rate.
# - `invest`: Investments.
# - `lev`: Leverage.
# - `lgr`: Log of capital expenditures.
# - `mve_ia`: Market value of equity for investment assets.
# - `operprof`: Operating profitability.
# - `orgcap`: Organizational capital.
# - `pchcapx_ia`: Percentage change in capital expenditures for investment assets.
# - `pchcurrat`: Percentage change in current assets.
# - `pchdepr`: Percentage change in depreciation.
# - `pchgm_pchsale`: Percentage change in gross margin over sales.
# - `pchquick`: Percentage change in quick ratio.
# - `pchsale_pchinvt`: Percentage change in sales over inventory.
# - `pchsale_pchrect`: Percentage change in sales over receivables.
# - `pchsale_pchxsga`: Percentage change in sales over selling, general, and administrative expenses.
# - `pchsaleinv`: Percentage change in sales over inventory.
# - `pctacc`: Percent accruals.
# - `ps`: Price to sales ratio.
# - `quick`: Quick ratio.
# - `rd`: Research and development.
# - `rd_mve`: Research and development to market value of equity ratio.
# - `rd_sale`: Research and development to sales ratio.
# - `realestate`: Real estate.
# - `roic`: Return on invested capital.
# - `salecash`: Sales to cash ratio.
# - `saleinv`: Sales to inventory ratio.
# - `salerec`: Sales to receivables ratio.
# - `secured`: Secured debt.
# - `securedind`: Secured industry.
# - `sgr`: Sales growth.
# - `sin`: Sales to inventory ratio.
# - `sp`: S&P rating.
# - `tang`: Tangibility.
# - `tb`: Tobin's Q.
# - `aeavol`: Abnormal earnings announcement volume.
# - `cash`: Cash.
# - `chtx`: Change in taxes.
# - `cinvest`: Investment in capital expenditures.
# - `ear`: Earnings announcement returns.
# - `nincr`: Number of increases in dividends.
# - `roaq`: Return on average equity.
# - `roavol`: Return on assets volatility.
# - `roeq`: Return on equity.
# - `rsup`: Repurchases.
# - `stdacc`: Standard deviation of accruals.
# - `stdcf`: Standard deviation of cash flow.
# - `ms`: Market-to-book ratio.
# - `baspread`: Bid-ask spread.
# - `ill`: Illiquidity.
# - `maxret`: Maximum monthly return.
# - `retvol`: Return volatility.
# - `std_dolvol`: Standard deviation of dollar trading volume.
# - `std_turn`: Standard deviation of trading turnover.
# - `zerotrade`: Zero trading days.
# - `sic2`: Industry code (2-digit).
# - `bm`: Book-to-market ratio.
# - `bm_ia`: Book-to-market ratio for investment assets.

# In[5]:


def show_mom1m(data_frame):
    if 'mom1m' in data_frame.columns:
        mom1m_values = data_frame['mom1m']
        print("Values in 'mom1m' column:")
        print(mom1m_values)
    else:
        print("The 'mom1m' column does not exist in the DataFrame.")

show_mom1m(data_ch)


# **Short-term reversal** is a trading strategy that involves taking positions in assets that have performed poorly in the recent past, expecting a reversal in their performance. In the context of the provided dataset, we use historical returns to calculate short-term reversal.

# In[6]:


data_ch['ShortTermReversal'] = data_ch['RET'].shift(1)  # Lagged one period

# Filter stocks with negative returns in the past month
short_term_reversal_candidates = data_ch[data_ch['ShortTermReversal'] < 0]

# Display the relevant columns for analysis
relevant_columns = ['permno', 'DATE', 'RET', 'mom1m', 'ShortTermReversal']
print(short_term_reversal_candidates[relevant_columns])


# In[7]:


# Remove stocks with prices below 5
data_ch = data_ch[data_ch['prc'] >= 5]


# In[8]:


crsp_data = pd.read_csv('CRSP_data.csv')  # CRSP data file

print(crsp_data.columns.tolist())


# In[9]:


# Filter CRSP data for NYSE stocks
nyse_stocks = crsp_data[crsp_data['EXCHCD'] == 1]


# In[10]:


# Rename 'PERMNO' column in nyse_stocks to match 'permno' in data_ch
nyse_stocks.rename(columns={'PERMNO': 'permno'}, inplace=True)


# In[11]:


# Drop duplicates based on 'permno' column
nyse_stocks.drop_duplicates(subset='permno', keep='first', inplace=True)


# In[12]:


# Check for missing values in 'permno' column of nyse_stocks
print("Missing values in 'permno' column of nyse_stocks:", nyse_stocks['permno'].isnull().sum())

# Check for duplicates in 'permno' column of nyse_stocks
print("Number of duplicates in 'permno' column of nyse_stocks:", nyse_stocks['permno'].duplicated().sum())


# In[13]:


# Calculate market cap percentiles
nyse_stocks['market_cap'] = nyse_stocks['PRC'] * nyse_stocks['SHROUT']  
percentile_20 = np.percentile(nyse_stocks['market_cap'], 20)

# Merge data_ch with nyse_stocks based on 'permno' column
data_ch = data_ch.merge(nyse_stocks[['permno', 'market_cap']], on='permno', how='left')

# Calculate market cap percentiles
percentile_20 = np.percentile(data_ch['market_cap'].dropna(), 20)

# Filter data_ch based on market cap percentile
data_ch = data_ch[data_ch['market_cap'] >= percentile_20]


# In[14]:


# Drop unnecessary columns
data_ch.drop(columns=['market_cap'], inplace=True)

# List of characteristics
characteristics = list(set(data_ch.columns).difference({'permno', 'DATE', 'SHROUT', 'mve0', 'sic2', 'RET', 'prc'}))

data_ch.head()


# In[15]:


num_stocks = data_ch['permno'].nunique()

print("Number of unique stocks:", num_stocks)


# ### Missing Characteristics
# According to the paper, the __missing data__ are replaced by the _cross-sectional median_.

# In[16]:


# missing data before filling
data_ch.isnull().sum()


# In[17]:


get_ipython().run_cell_magic('time', '', "# fill na with cross-sectional median\nfor ch in characteristics:\n     data_ch[ch] = data_ch.groupby('DATE')[ch].transform(lambda x: x.fillna(x.median()))\n")


# In[18]:


# missing data after filling
data_ch.isnull().sum()


# Since there are some characeristics that are all missing at some time point, we still encounter missing data after the filling process. Then, let's try to fill the remaining na with time-series median. Unfortunately, after filling na with time-series median, na still exists. Since there is no further instruction of how to deal with remaining na in the data, after consulting some replication code online, I __fill the remaining na with 0__.

# In[19]:


for ch in characteristics:
     data_ch[ch] = data_ch[ch].fillna(0)
    
data_ch.columns[data_ch.isnull().sum()!=0]


# In[20]:


def fill_na(data_ch, characteristics):
    for ch in characteristics:
         data_ch[ch] = data_ch.groupby('DATE')[ch].transform(lambda x: x.fillna(x.median()))
    for ch in characteristics:
         data_ch[ch] = data_ch[ch].fillna(0)
    return data_ch


# ### Transform SIC Code into Dummies

# In[21]:


# get dummies for SIC code
def get_sic_dummies(data_ch):
    sic_dummies = pd.get_dummies(data_ch['sic2'].fillna(999).astype(int),prefix='sic').drop('sic_999',axis=1)
    data_ch_d = pd.concat([data_ch,sic_dummies],axis=1)
    data_ch_d.drop(['prc','SHROUT','mve0','sic2'],inplace=True,axis=1)
    return data_ch_d


# In[22]:


data_ch_d = get_sic_dummies(data_ch)


# ### Macroeconomic Predictors Data
# 
# The eight macroeconomic predictors follows the definitions by Welch and Goyal (2008, RFS). The data are available on Prof Goyal's [website](https://sites.google.com/view/agoyal145).

# In[23]:


# load macroeconomic predictors data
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
data_ma.head()


# ### Construct the Dataset including all the Features
# Besides adding the interaction terms, this function also transform the data into (-1, 1).

# In[24]:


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


# ### Split the Sample into Training Set, Validation Set and Testing Set
# 
# According to the paper, the authors use first 18 years (1957-1974) for training, last 30 years (1987-2016) for out-of-sample testing, and the 12 years in the middle (1975-1986) for tuning hyperparameters.

# In[25]:


stdt_trn = np.datetime64('1957-01-31')  # Start date for training data
stdt_vld = np.datetime64('1975-01-31')  # Start date for validation data
stdt_tst = np.datetime64('1987-01-31')  # Start date for testing data

def trn_vld_tst(data):

    # training set
    X_trn, y_trn = interactions(data[data['DATE'] < stdt_vld], 
                                data_ma[data_ma['yyyymm'] < stdt_vld],
                                characteristics, ma_predictors)

    # validation set
    X_vld, y_vld = interactions(data[(data['DATE'] < stdt_tst) & (data['DATE'] >= stdt_vld)], 
                                data_ma[(data_ma['yyyymm'] < stdt_tst) & (data_ma['yyyymm'] >= stdt_vld)],
                                characteristics, ma_predictors)

    # testing set
    X_tst, y_tst = interactions(data[data['DATE'] >= stdt_tst], 
                                data_ma[data_ma['yyyymm'] >= stdt_tst],
                                characteristics, ma_predictors)

    return X_trn, X_vld, X_tst, y_trn, y_vld, y_tst


# In[ ]:


get_ipython().run_cell_magic('time', '', '\nX_trn, X_vld, X_tst, y_trn, y_vld, y_tst = trn_vld_tst(data_ch)\n')


# In[ ]:


y_trn.head()


# In[ ]:


X_trn.head()


# In[ ]:


import os

directory_path = '/Users/moritzrichter/Desktop/data/sample_split_data'

if not os.path.exists(directory_path):
    os.makedirs(directory_path)


# In[ ]:


# Save the data to CSV files with specified directory path
X_trn.to_csv('/Users/moritzrichter/Desktop/data/sample_split_data/X_train.csv', index=False)
y_trn.to_csv('/Users/moritzrichter/Desktop/data/sample_split_data/y_train.csv', index=False)

X_vld.to_csv('/Users/moritzrichter/Desktop/data/sample_split_data/X_validation.csv', index=False)
y_vld.to_csv('/Users/moritzrichter/Desktop/data/sample_split_data/y_validation.csv', index=False)

X_tst.to_csv('/Users/moritzrichter/Desktop/data/sample_split_data/X_test.csv', index=False)
y_tst.to_csv('/Users/moritzrichter/Desktop/data/sample_split_data/y_test.csv', index=False)


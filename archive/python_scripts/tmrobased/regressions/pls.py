import os
import pandas as pd
from archive.python_scripts.tmrobased.regressions.utils import val_fun, evaluate
from sklearn.cross_decomposition import PLSRegression

data_directory = '/home/dirk/Documents/GitHub/data/replication'
os.chdir(data_directory)


X_trn = pd.read_pickle("top/x_train.pkl")
X_vld = pd.read_pickle("top/x_validate.pkl")
X_tst = pd.read_pickle("top/x_test.pkl")
y_trn = pd.read_pickle("top/y_train.pkl")
y_vld = pd.read_pickle("top/y_validate.pkl")
y_tst = pd.read_pickle("top/y_test.pkl")
params = {'n_components': [1, 5, 10, 50]}
PLS = val_fun(PLSRegression,params=params,X_trn=X_trn,y_trn=y_trn,X_vld=X_vld,y_vld=y_vld)
pls_pred_is = PLS.predict(X_trn)
pls_pred_os = PLS.predict(X_tst)
evaluate(y_trn, pls_pred_is, insample=True)
evaluate(y_tst, pls_pred_os)

X_trn = pd.read_pickle("bottom/x_train.pkl")
X_vld = pd.read_pickle("bottom/x_validate.pkl")
X_tst = pd.read_pickle("bottom/x_test.pkl")
y_trn = pd.read_pickle("bottom/y_train.pkl")
y_vld = pd.read_pickle("bottom/y_validate.pkl")
y_tst = pd.read_pickle("bottom/y_test.pkl")
PLS = val_fun(PLSRegression,params=params,X_trn=X_trn,y_trn=y_trn,X_vld=X_vld,y_vld=y_vld)
pls_pred_is = PLS.predict(X_trn)
pls_pred_os = PLS.predict(X_tst)
evaluate(y_trn, pls_pred_is, insample=True)
evaluate(y_tst, pls_pred_os)
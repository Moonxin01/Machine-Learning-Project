import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, HuberRegressor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from python_scripts.tmrobased.regressions.utils import val_fun, evaluate

data_directory = '/home/dirk/Documents/GitHub/data/replication'
os.chdir(data_directory)


class PCRegressor:
    def __init__(self, n_PCs=1, loss='mse'):
        self.n_PCs = n_PCs
        if loss not in ['huber', 'mse']:
            raise AttributeError(
                f"The loss should be either 'huber' or 'mse', but {loss} is given"
            )
        else:
            self.loss = loss

    def set_params(self, **params):
        for param in params.keys():
            setattr(self, param, params[param])
        return self

    def fit(self, X, y):
        X = np.array(X)
        N, K = X.shape
        y = np.array(y).reshape((N, 1))
        self.mu = np.mean(X, axis=0).reshape((1, K))
        self.sigma = np.std(X, axis=0).reshape((1, K))
        self.sigma = np.where(self.sigma == 0, 1, self.sigma)
        X = (X - self.mu) / self.sigma
        pca = PCA()
        X = pca.fit_transform(X)[:, :self.n_PCs]
        self.pc_coef = pca.components_.T[:, :self.n_PCs]
        if self.loss == 'mse':
            self.model = LinearRegression().fit(X, y)
        else:
            self.model = HuberRegressor().fit(X, y)
        return self

    def predict(self, X):
        X = np.array(X)
        X = (X - self.mu) / self.sigma
        X = X @ self.pc_coef
        return self.model.predict(X)


X_trn = pd.read_pickle("top/x_train.pkl")
X_vld = pd.read_pickle("top/x_validate.pkl")
X_tst = pd.read_pickle("top/x_test.pkl")
y_trn = pd.read_pickle("top/y_train.pkl")
y_vld = pd.read_pickle("top/y_validate.pkl")
y_tst = pd.read_pickle("top/y_test.pkl")

params = {'n_PCs':[1,3,5,7,10,50],'loss':['mse','huber']}
PCR = val_fun(PCRegressor,params=params,X_trn=X_trn,y_trn=y_trn,X_vld=X_vld,y_vld=y_vld,sleep=0)
evaluate(y_trn, PCR.predict(X_trn), insample=True)
evaluate(y_tst, PCR.predict(X_tst))

X_trn = pd.read_pickle("bottom/x_train.pkl")
X_vld = pd.read_pickle("bottom/x_validate.pkl")
X_tst = pd.read_pickle("bottom/x_test.pkl")
y_trn = pd.read_pickle("bottom/y_train.pkl")
y_vld = pd.read_pickle("bottom/y_validate.pkl")
y_tst = pd.read_pickle("bottom/y_test.pkl")

PCR = val_fun(PCRegressor,params=params,X_trn=X_trn,y_trn=y_trn,X_vld=X_vld,y_vld=y_vld,sleep=3)
evaluate(y_trn, PCR.predict(X_trn), insample=True)
evaluate(y_tst, PCR.predict(X_tst))
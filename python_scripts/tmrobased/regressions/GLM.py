import os
import warnings

import numpy as np
import pandas as pd
from group_lasso import GroupLasso
from numpy.linalg import svd
from tqdm import tqdm

from python_scripts.tmrobased.regressions.utils import val_fun, evaluate, grad_mse, grad_huber, prox


data_directory = '/home/dirk/Documents/GitHub/data/replication'
os.chdir(data_directory)
warnings.filterwarnings('ignore')




def flatten(l):
    return [item for sublist in l for item in sublist]


def SplineTransform(data, knots=3):
    spline_data = pd.DataFrame(np.ones((data.shape[0], 1)), index=data.index, columns=['const'])
    for i in tqdm(data.columns):
        i_dat = data.loc[:, i]
        i_sqr = i_dat ** 2
        i_cut, bins = pd.cut(i_dat, 3, right=True, ordered=True, retbins=True)
        i_dum = pd.get_dummies(i_cut)
        for j in np.arange(knots):
            i_dum.iloc[:, j] = i_dum.iloc[:, j] * ((i_dat - bins[j]) ** 2)
        i_dum.columns = [f"{i}_{k}" for k in np.arange(1, knots + 1)]
        spline_data = pd.concat((spline_data, i_dat, i_dum), axis=1)
    return spline_data


class GLMRegression:

    def __init__(self, knots=3, lmd=1e-4, l1_reg=1e-4, random_state=12308):
        self.knots = knots
        self.lmd = lmd
        self.random_state = random_state
        self.l1_reg = l1_reg

    def set_params(self, **params):
        for param in params.keys():
            setattr(self, param, params[param])
        return self

    def fit(self, X, y):
        groups = [0] + flatten([list(np.repeat(i, self.knots + 1))[:] for i in np.arange(1, X.shape[1] + 1)])
        X = SplineTransform(X)
        self.mod = GroupLasso(
            groups=groups, group_reg=self.lmd, l1_reg=self.l1_reg,
            fit_intercept=False, random_state=self.random_state
        )
        self.mod = self.mod.fit(X, y)
        return self

    def predict(self, X):
        X = SplineTransform(X)
        return self.mod.predict(X)



X_trn = pd.read_pickle("top/x_train.pkl")
X_vld = pd.read_pickle("top/x_validate.pkl")
X_tst = pd.read_pickle("top/x_test.pkl")
y_trn = pd.read_pickle("top/y_train.pkl")
y_vld = pd.read_pickle("top/y_validate.pkl")
y_tst = pd.read_pickle("top/y_test.pkl")
params = {
    'knots':[3],
    'lmd':[1e-4,1e-1],#list(np.linspace(1e-4,1e-1,10)),
    'l1_reg':[1e-4,0]
}
GLM = val_fun(GLMRegression,params=params,X_trn=X_trn,y_trn=y_trn,X_vld=X_vld,y_vld=y_vld)
np.sum(GLM.mod.sparsity_mask)

evaluate(y_trn, GLM.predict(X_trn), insample=True)
evaluate(y_tst, GLM.predict(X_tst))
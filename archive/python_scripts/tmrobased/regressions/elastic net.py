import os

import numpy as np
import pandas as pd
from numpy.linalg import svd

from archive.python_scripts.tmrobased.regressions.utils import val_fun, evaluate, grad_mse, grad_huber, prox


data_directory = '/home/dirk/Documents/GitHub/data/replication'
os.chdir(data_directory)


class ENet:

    def __init__(
            self, lmd=1, rho=0.5, L=1, verbose=False,
            xi=1.35, max_iter=3000, tol=1e-4, loss='huber', random_state=None
    ):
        self.lmd = lmd
        self.rho = rho
        self.L = L
        self.verbose = verbose
        self.xi = xi
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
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
        K = X.shape[1]
        X = np.array(X)
        N = len(y)
        y = np.array(y).reshape((N, 1))
        gamma = 1 / self.L
        # initialize theta
        if self.random_state != None:
            np.random.seed(self.random_state)
            theta = np.random.uniform(size=(K, 1))
        else:
            theta = np.zeros((K, 1))

        for m in np.arange(self.max_iter):
            theta_old = theta

            if self.loss == 'mse':
                theta_bar = theta - gamma * grad_mse(X, y, theta)
            else:
                theta_bar = theta - gamma * grad_huber(X, y, theta, self.xi)

            theta_til = prox(theta_bar, self.lmd, self.rho, gamma)
            theta = theta_til + m / (m + 3) * (theta_til - theta)
            gamma = gamma

            if self.verbose:
                print(f'{m + 1} iters finished.')
                print(f'theta = {theta.T}')
                print(f'{np.sum((theta - theta_old) ** 2)}')

            if np.sum((theta - theta_old) ** 2) < np.sum(theta_old ** 2 * self.tol) or np.sum(
                    np.abs(theta - theta_old)) == 0:
                break
        self.theta = theta_old
        return self

    def predict(self, X):
        X = np.array(X)
        return X @ self.theta


X_trn = pd.read_pickle("top/x_train.pkl")
X_vld = pd.read_pickle("top/x_validate.pkl")
X_tst = pd.read_pickle("top/x_test.pkl")
y_trn = pd.read_pickle("top/y_train.pkl")
y_vld = pd.read_pickle("top/y_validate.pkl")
y_tst = pd.read_pickle("top/y_test.pkl")
L = np.max(svd(X_trn,compute_uv=False))**2

params = {
    'lmd':[1e-4,.1],
    'L':[L],
    'loss':['mse']
}
EN_my_mse = val_fun(ENet,params=params,X_trn=X_trn,y_trn=y_trn,X_vld=X_vld,y_vld=y_vld)
evaluate(y_trn, EN_my_mse.predict(X_trn), insample=True)
evaluate(y_tst, EN_my_mse.predict(X_tst))
xi = np.max((1,(y_trn-EN_my_mse.predict(X_trn).flatten()).quantile(.999)))
params = {
    'lmd':list(np.linspace(1e-4,1e-3,10)),
    'L':[2*xi],
    'loss':['huber']
}
EN_my_hub = val_fun(ENet,params=params,X_trn=X_trn,y_trn=y_trn,X_vld=X_vld,y_vld=y_vld)



# X_trn = pd.read_pickle("bottom/x_train.pkl")
# X_vld = pd.read_pickle("bottom/x_validate.pkl")
# X_tst = pd.read_pickle("bottom/x_test.pkl")
# y_trn = pd.read_pickle("bottom/y_train.pkl")
# y_vld = pd.read_pickle("bottom/y_validate.pkl")
# y_tst = pd.read_pickle("bottom/y_test.pkl")
# L = np.max(svd(X_trn,compute_uv=False))**2
#
# params = {
#     'lmd':[1e-4,.1],
#     'L':[L],
#     'loss':['mse']
# }
# EN_my_mse = val_fun(ENet,params=params,X_trn=X_trn,y_trn=y_trn,X_vld=X_vld,y_vld=y_vld)
# evaluate(y_trn, EN_my_mse.predict(X_trn), insample=True)
# evaluate(y_tst, EN_my_mse.predict(X_tst))
# xi = np.max((1,(y_trn-EN_my_mse.predict(X_trn).flatten()).quantile(.999)))
# params = {
#     'lmd':list(np.linspace(1e-4,1e-3,10)),
#     'L':[2*xi],
#     #'L':[2],
#     'loss':['huber']
# }
# EN_my_hub = val_fun(ENet,params=params,X_trn=X_trn,y_trn=y_trn,X_vld=X_vld,y_vld=y_vld)
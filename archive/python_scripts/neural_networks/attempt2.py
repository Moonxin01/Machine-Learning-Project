import os

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import Dataset


class CustomDataset(Dataset):
    def __init__(self, X, Y):
        self.x_data=torch.FloatTensor(X.values)
        self.y_data=torch.FloatTensor(Y.values.reshape(-1,1))
    def __len__(self):
        return len(self.x_data)
    def __getitem__(self,idx):
        x=self.x_data[idx]
        y=self.y_data[idx]
        return x, y


data_directory = '/home/dirk/Documents/GitHub/data'
os.chdir(data_directory)


device = ("cuda" if torch.cuda.is_available()
          else "mps"
          if torch.backends.mps.is_available()
          else "cpu")
print(device)
train_df = pd.read_pickle("train_500.pkl")
validate_df = pd.read_pickle("validate_500.pkl")
test_df = pd.read_pickle("test_500.pkl")


def x_variables(df:pd.DataFrame):
    return df.drop(["DATE", "permno"], axis=1).astype(float)


def X_Y_split(df:pd.DataFrame):
    return df.drop(["RET"], axis=1), df.RET


train_x, train_y = X_Y_split(x_variables(train_df))
validate_x, validate_y = X_Y_split(x_variables(validate_df))
test_x, test_y = X_Y_split(x_variables(test_df))

class NN1(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(784, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NN1().to(device)
print(model)
X = torch.rand(1, 28, 28, device=device)
logits = model(X)
pred_probab = nn.Softmax(dim=1)(logits)
y_pred = pred_probab.argmax(1)
print(f"Predicted class: {y_pred}")
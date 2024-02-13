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


def x_variables(df:pd.DataFrame):
    return df.drop(["DATE", "permno"], axis=1).astype(float)


def X_Y_split(df:pd.DataFrame):
    return df.drop(["RET"], axis=1), df.RET




class NN1(nn.Module):
    def __init__(self):
        super(NN1, self).__init__()
        self.fc1 = nn.Linear(919, 32)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class NN2(nn.Module):
    def __init__(self):
        super(NN2, self).__init__()
        self.fc1 = nn.Linear(919, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class NN3(nn.Module):
    def __init__(self):
        super(NN3, self).__init__()
        self.fc1 = nn.Linear(919, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 8)
        self.fc4 = nn.Linear(8, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        return x


class NN4(nn.Module):
    def __init__(self):
        super(NN4, self).__init__()
        self.fc1 = nn.Linear(919, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 8)
        self.fc4 = nn.Linear(8, 4)
        self.fc5 = nn.Linear(4, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = self.fc5(x)
        return x


class NN5(nn.Module):
    def __init__(self):
        super(NN5, self).__init__()
        self.fc1 = nn.Linear(919, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 8)
        self.fc4 = nn.Linear(8, 4)
        self.fc5 = nn.Linear(4, 2)
        self.fc6 = nn.Linear(2, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = F.relu(self.fc5(x))
        x = self.fc6(x)
        return x

#data
train_df = pd.read_pickle("train_500.pkl")
validate_df = pd.read_pickle("validate_500.pkl")
test_df = pd.read_pickle("test_500.pkl")
# train_x, train_y = X_Y_split(x_variables(train_df))
# validate_x, validate_y = X_Y_split(x_variables(validate_df))
# test_x, test_y = X_Y_split(x_variables(test_df))

#parameters
input_size = 919
num_classes = 1
learning_rate = 0.001
batch_size = 10_000
number_of_epochs = 100

#initiate model
neural_instance = NN4().to(device=device)

# loss and opti
criterion = nn.MSELoss()
optimizer = optim.Adam(neural_instance.parameters(), lr=learning_rate)



for epoch in range(number_of_epochs):
    for batch_id, (data, target) in enumerate(DataLoader(dataset=train_df, batch_size=batch_size)):
        print(data, target)
        quit()

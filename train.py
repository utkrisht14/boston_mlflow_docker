import argparse
import warnings
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import mlflow
import mlflow.pytorch
import wandb


warnings.filterwarnings("ignore")

# Dataset part

class BostonDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# Define the model

class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.model(x)


# Train script

def train_model(lr, epochs):

    wandb.init(project="boston_project", config={"lr": lr, "epochs": epochs})
    config = wandb.config

    df = pd.read_csv(r"data/boston_housing.csv")
    X = df.drop(columns=["PRICE"]).values
    y = df["PRICE"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).reshape(-1,1)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).reshape(-1,1)

    train_loader = DataLoader(BostonDataset(X_train_tensor, y_train_tensor), batch_size=32, shuffle=True)
    test_loader = DataLoader(BostonDataset(X_test_tensor, y_test_tensor), batch_size=32, shuffle=False)

    # Define the model and the optimizer
    model = MLP(input_dim=df.shape[1]-1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion=nn.MSELoss()

    mlflow.pytorch.autolog()

    with mlflow.start_run():
        for epoch in (range(epochs)):
            model.train()
            epoch_loss = 0

            for Xb, yb in train_loader:
                optimizer.zero_grad()
                y_pred = model(Xb)
                loss = criterion(y_pred, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            wandb.log({"train_loss": epoch_loss / len(train_loader)})

        # Evaluation
        model.eval()
        y_pred = []

        with torch.no_grad():
            for Xb, yb in test_loader:
                y_pred.extend(model(Xb))

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        wandb.log({"rmse":rmse})
        print("RMSE: ", rmse)

        mlflow.log_metric("rmse", rmse)
        mlflow.pytorch.log_model(model, "model")

# CLI

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    train_model(args.lr, args.epochs)
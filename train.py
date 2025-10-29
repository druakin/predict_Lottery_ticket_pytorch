import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from config import cfg
from models.lstm_model import LSTMLotteryModel
from utils.dataset import LotteryDataset
import numpy as np

def train_model():
    X = np.load("data/X.npy")
    y = np.load("data/y.npy")

    dataset = LotteryDataset(X, y)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

    model = LSTMLotteryModel(cfg.input_size, cfg.hidden_size, cfg.output_size, cfg.num_layers, cfg.dropout).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = torch.nn.MSELoss()

    for epoch in range(cfg.epochs):
        total_loss = 0
        for Xb, yb in tqdm(loader, desc=f"Epoch {epoch+1}/{cfg.epochs}"):
            Xb, yb = Xb.to(cfg.device), yb.to(cfg.device)
            optimizer.zero_grad()
            pred = model(Xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1} | Loss: {total_loss/len(loader):.4f}")

    torch.save(model.state_dict(), f"models/{cfg.name}_model.pt")
    print(f"✅ 模型已保存: models/{cfg.name}_model.pt")

if __name__ == "__main__":
    train_model()

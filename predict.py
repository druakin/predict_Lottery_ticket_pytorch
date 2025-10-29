import torch
import numpy as np
from models.lstm_model import LSTMLotteryModel
from config import cfg
from data.prepare_dataset import prepare_dataset

def predict_next():
    _, _, scaler = prepare_dataset("data/history.csv")
    X = np.load("data/X.npy")
    last = torch.tensor(X[-1:]).float()

    model = LSTMLotteryModel(cfg.input_size, cfg.hidden_size, cfg.output_size)
    model.load_state_dict(torch.load(f"models/{cfg.name}_model.pt", map_location="cpu"))
    model.eval()

    with torch.no_grad():
        pred = model(last).numpy().flatten()
        pred_rescaled = scaler.inverse_transform(pred.reshape(1, -1)).flatten().astype(int)
        print(f"🎯 Predicted numbers ({cfg.name}):", np.sort(pred_rescaled))

if __name__ == "__main__":
    predict_next()

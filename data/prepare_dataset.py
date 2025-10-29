import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def prepare_dataset(path="data/history.csv", window=5):
    df = pd.read_csv(path)
    values = df.iloc[:, 1:].values
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)

    X, y = [], []
    for i in range(len(scaled) - window):
        X.append(scaled[i:i+window])
        y.append(scaled[i+window])
    X, y = np.array(X), np.array(y)
    np.save("data/X.npy", X)
    np.save("data/y.npy", y)
    print(f"✅ 数据集生成成功: X={X.shape}, y={y.shape}")
    return X, y, scaler

if __name__ == "__main__":
    prepare_dataset()

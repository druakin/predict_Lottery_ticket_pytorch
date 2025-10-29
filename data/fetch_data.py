import requests
import pandas as pd
from bs4 import BeautifulSoup

def fetch_lottery_data(url):
    response = requests.get(url, timeout=10)
    response.encoding = "gb2312"
    soup = BeautifulSoup(response.text, "html.parser")
    rows = soup.select("tr.t_tr1")
    records = []
    for r in rows:
        cols = [c.text.strip() for c in r.select("td")]
        if len(cols) < 7:
            continue
        issue = cols[0]
        balls = [int(x) for x in cols[1:7]]
        records.append([issue] + balls)
    df = pd.DataFrame(records, columns=["issue", "b1", "b2", "b3", "b4", "b5", "b6"])
    df.to_csv("data/history.csv", index=False)
    print(f"✅ 已保存到 data/history.csv, 共 {len(df)} 条记录")
    return df

if __name__ == "__main__":
    fetch_lottery_data("https://datachart.500.com/ssq/history/newinc/history.php")

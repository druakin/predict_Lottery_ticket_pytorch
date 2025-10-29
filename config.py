# config.py
class Config:
    def __init__(self, name="ssq"):
        self.name = name
        self.epochs = 120
        self.batch_size = 64
        self.learning_rate = 1e-3
        self.hidden_size = 128
        self.num_layers = 2
        self.dropout = 0.2
        self.device = "cuda" if __import__('torch').cuda.is_available() else "cpu"

        if name == "ssq":
            self.input_size = 33
            self.output_size = 6
            self.url = "https://datachart.500.com/ssq/history/newinc/history.php"
        else:
            self.input_size = 35
            self.output_size = 5
            self.url = "https://datachart.500.com/dlt/history/newinc/history.php"

cfg = Config()

"""Non-residual graph propagation followed by bidirectional sequence modeling."""
from torch import nn

from model.gnn import GraphEncoder


class Model(nn.Module):
    def __init__(self, in_dim=256, gnn_hidden=256, gnn_depth=3, graph="all",
                 lstm_hidden=128, lstm_depth=2, dropout=0.15):
        super().__init__()
        self.graph = GraphEncoder(in_dim, gnn_hidden, gnn_depth, graph, dropout)
        self.relations = self.graph.relations
        self.lstm = nn.LSTM(gnn_hidden, lstm_hidden, lstm_depth, batch_first=True,
                            bidirectional=True, dropout=dropout if lstm_depth > 1 else 0)
        self.output = nn.Sequential(nn.LayerNorm(2 * lstm_hidden), nn.Linear(2 * lstm_hidden, 5))

    def forward(self, x, batch):
        h, _ = self.lstm(self.graph(x, batch))
        return self.output(h)

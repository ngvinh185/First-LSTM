from dataset import _dict
import torch.nn as nn
import torch
from config import num_class
vocab_size = len(_dict)
# print(vocab_size)
class embedding(nn.Module):
  def __init__(self, vocab_size, num_embedd):
    super().__init__()
    self.emb = nn.Embedding(vocab_size, num_embedd)
  def forward(self, x):
    x = self.emb(x)
    return x

class LSTMcell(nn.Module):
  def __init__(self, num_emb, num_hidden):
    super().__init__()
    self.num_emb = num_emb
    self.num_hidden = num_hidden
    self.W = nn.Parameter(torch.randn(4 * self.num_hidden, self.num_emb + self.num_hidden))
    self.b = nn.Parameter(torch.randn(4 * self.num_hidden))
    nn.init.xavier_uniform_(self.W, gain=1.0)
    nn.init.zeros_(self.b)
  def forward(self, x, c_prev, a_prev):
    combined = torch.cat((a_prev, x), dim = 1)
    gate = combined @ self.W.T + self.b

    f = torch.sigmoid(gate[:, 0 * self.num_hidden: 1 * self.num_hidden])
    i = torch.sigmoid(gate[:, 1 * self.num_hidden: 2 * self.num_hidden])
    g = torch.tanh(gate[:, 2 * self.num_hidden: 3 * self.num_hidden])
    o = torch.sigmoid(gate[:, 3 * self.num_hidden: 4 * self.num_hidden])

    new_c = f * c_prev + i * g
    new_a = o * torch.tanh(new_c)
    return new_c, new_a
  
class LSTM(nn.Module):
  def __init__(self, num_emb, num_hidden):
    super().__init__()
    self.cell = LSTMcell(num_emb, num_hidden)
    self.num_hidden = num_hidden
  def forward(self, x):
    # x (batch, input_length, num_emb)
    batch, input_length, num_emb = x.shape
    a_pre = torch.zeros(batch, self.num_hidden, device=x.device)
    c_pre = torch.zeros(batch, self.num_hidden, device=x.device)
    sum_c = torch.zeros(batch, self.num_hidden, device=x.device)
    sum_a = torch.zeros(batch, self.num_hidden, device=x.device)
    
    for t in range(input_length):
      c, a = self.cell(x[:, t, :], c_pre, a_pre)
      c_pre = c
      a_pre = a
      sum_c += c_pre
      sum_a += a_pre
    return sum_c / input_length, sum_a / input_length
  
class TextLSTM(nn.Module):
  def __init__(self, vocab_size, num_emb, num_hidden):
    super().__init__()
    self.emb = embedding(vocab_size, num_emb)
    self.lstm = LSTM(num_emb, num_hidden)
    self.fc = nn.Sequential(
      nn.Linear(num_hidden, num_hidden//2),
      nn.BatchNorm1d(num_hidden//2),
      nn.ReLU(),
      nn.Linear(num_hidden//2, num_class)
    )
  def forward(self, x):
    x = self.emb(x)
    _, x = self.lstm(x)  
    x = self.fc(x)
    return x
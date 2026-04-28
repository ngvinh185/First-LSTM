import torch
device = torch.device('cuda:2')
print(device)
batch_size = 32
max_epoch = 100
max_len = 100
num_class = 4
num_emb = 256
num_hidden = 128
lr = 1e-3

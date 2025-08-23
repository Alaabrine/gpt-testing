import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

####
# Hyperparameters
####
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
lr = 1e-3
max_iters = 10000
block_size = 8
batch_size = 32
####

print(device)


with open('input.txt','r', encoding= 'utf-8') as f:
    text = f.read()

print("length of dataset is :", len(text), "\n")
print(text[0:1000])

chars = sorted(list(set(text)))
print("\n", chars)
vocab_size = len(chars)


# Encoding is usually different (more complex) for real production
# scale GPTs (like what I want to build)
stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}

encode = lambda w: [stoi[c] for c in w]
decode = lambda l: ''.join([itos[i] for i in l])

#Example: encoding and decoding
print(encode("boiii ts so frigin tuff")) 
print(decode(encode("boiii ts so frigin tuff")))


# Data tensor
data = torch.tensor(encode(text), dtype = torch.long)
print("data shape:", data.shape, "\n")
print("data type:", data.dtype, "\n")
print(data[:1000], "\n")

n = int(0.9 * len(data))

# Traininf data
train_data = data[:n]
validation_data = data[n:]

torch.manual_seed(1337) # Set to have repeatability


def get_batch(split):
    data = train_data if split == 'train' else validation_data
    ix = torch.randint(0,len(data)-block_size, (batch_size,))
    x = torch.stack([data[k:k + block_size] for k in ix])
    y = torch.stack([data[k+1:k+1 + block_size] for k in ix])
    x,y = x.to(device), y.to(device)
    return (x,y) # at index x[i], we will have y[i] next (prediction)

# my batches
x,y = get_batch('train')

print(x, "\n") # input to transformer
print(y, "\n") # output to train based on


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train','val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X,Y = get_batch(split)
            logits, loss = model(X,Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


class BigramLM(nn.Module):
    def __init__(self,vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size, device = device)

    def forward(self, idx, targets = None):

        logits = self.token_embedding_table(idx)

        if targets is None: 
            loss = None
        else: 
            B,T,C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        # idx and targets are both (B,T) sized tensors of integers
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        for n in range(max_new_tokens):
            logits,loss = self(idx)
            logits = logits[:,-1,:]
            probs = F.softmax(logits, dim = 1)
            idx_next = torch.multinomial(probs,num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            # print(idx)
        return idx
        

model = BigramLM(vocab_size)
model = model.to(device=device)

logits,loss = model(x,y)

print(logits, "\n\n logits.shape: ", logits.shape)
print(loss)

print(decode(model.generate(torch.zeros((1,1), dtype = torch.long, device = device), max_new_tokens=100)[0].tolist()))

# Optimizer (minimizing loss function)
optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3)

batch_size = 32

#training larger size batches:
for steps in range(max_iters):

    # Check loss every once in a while:
    if steps % eval_iters == 0:
        losses = estimate_loss()
        print(f"At step {steps}: train loss {losses['train']}, val loss {losses['val']}")

    #get new batch
    xb,yb = get_batch('train')

    # Evaluate loss and optimize
    logits,loss = model(xb,yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print(loss, '\n')

print(decode(model.generate(torch.zeros((1,1), dtype = torch.long, device=device), max_new_tokens=500)[0].tolist()))

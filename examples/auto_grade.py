import torch

w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

x = 3.0
y = 5.0

pred = w * x + b

loss = (pred - y) ** 2

loss.backward()

print(w.grad)
print(b.grad)

# output
# tensor(12.)
# tensor(4.)
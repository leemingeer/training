import torch

# 目标：最小化 loss = (w * x)^2，固定 x=3，用 SGD 更新 w
w = torch.tensor(2.0, requires_grad=True)  # 可训练参数，初值 w=2.0
x = torch.tensor(3.0)                      # 常量输入，无梯度

optimizer = torch.optim.SGD([w], lr=0.01)   # SGD: w := w - lr * ∂loss/∂w

for step in range(10):
    # 清理上次留下的梯度（默认梯度累加，不清理会叠加）
    optimizer.zero_grad()

    # ---------- forward ----------
    # y = w * x
    # 第 1 步时: y = 2.0 * 3.0 = 6.0
    y = w * x

    # loss = y^2 = (w * x)^2
    # 第 1 步时: loss = 6.0^2 = 36.0
    loss = y ** 2

    # ---------- backward：链式求导 ----------
    # ∂loss/∂y = 2 * y
    # ∂y/∂w   = x
    # ∂loss/∂w = ∂loss/∂y * ∂y/∂w = 2 * y * x = 2 * (w*x) * x = 2 * w * x^2
    # 第 1 步时: ∂loss/∂w = 2 * 2.0 * 3.0^2 = 2 * 2 * 9 = 36.0
    # 结果写入 w.grad
    loss.backward()

    # ---------- optimizer.step()：权重更新 ----------
    # SGD: w_new = w_old - lr * w.grad
    # 第 1 步时: w_new = 2.0 - 0.01 * 36.0 = 2.0 - 0.36 = 1.64
    optimizer.step()

    print(f"Step {step+1}, Loss: {loss.item()}, w: {w.item()}")

import torch
from plot_loss import plot_loss

# 目标：最小化 loss = (w2 * (w1 * x))^2，固定 x=3，用 SGD 更新 w1、w2
# 两层：h = w1 * x，y = w2 * h
w1 = torch.tensor(2.0, requires_grad=True)  # 第 1 层参数，初值 2.0
w2 = torch.tensor(1.5, requires_grad=True)  # 第 2 层参数，初值 1.5
x = torch.tensor(3.0)                       # 常量输入，无梯度

optimizer = torch.optim.SGD([w1, w2], lr=0.01)  # SGD: wi := wi - lr * ∂loss/∂wi
losses = []

for step in range(10):
    # 清理上次留下的梯度（默认梯度累加，不清理会叠加）
    optimizer.zero_grad()

    # ---------- forward ----------
    # 第 1 层: h = w1 * x
    # 第 1 步时: h = 2.0 * 3.0 = 6.0
    h = w1 * x

    # 第 2 层: y = w2 * h = w2 * w1 * x
    # 第 1 步时: y = 1.5 * 6.0 = 9.0
    y = w2 * h

    # loss = y^2 = (w2 * w1 * x)^2
    # 第 1 步时: loss = 9.0^2 = 81.0
    loss = y ** 2

    # ---------- backward：链式求导 ----------
    # ∂loss/∂y = 2 * y
    # ∂y/∂w2  = h
    # ∂y/∂h   = w2
    # ∂h/∂w1  = x
    #
    # ∂loss/∂w2 = ∂loss/∂y * ∂y/∂w2 = 2 * y * h
    # 第 1 步时: ∂loss/∂w2 = 2 * 9.0 * 6.0 = 108.0  → 写入 w2.grad
    #
    # ∂loss/∂w1 = ∂loss/∂y * ∂y/∂h * ∂h/∂w1 = 2 * y * w2 * x
    # 第 1 步时: ∂loss/∂w1 = 2 * 9.0 * 1.5 * 3.0 = 81.0  → 写入 w1.grad
    loss.backward()

    # ---------- optimizer.step()：权重更新 ----------
    # SGD: w_new = w_old - lr * w.grad
    # 第 1 步时:
    #   w1_new = 2.0 - 0.01 * 81.0  = 2.0 - 0.81  = 1.19
    #   w2_new = 1.5 - 0.01 * 108.0 = 1.5 - 1.08  = 0.42
    optimizer.step()

    losses.append(loss.item())
    print(
        f"Step {step+1}, Loss: {loss.item():.4f}, "
        f"w1: {w1.item():.4f}, w2: {w2.item():.4f}"
    )

plot_loss(losses, save_path="loss.png")

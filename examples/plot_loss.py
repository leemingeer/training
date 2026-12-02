"""TensorBoard 风格的 loss 下降曲线。"""

from __future__ import annotations

from typing import Sequence


def plot_loss(
    losses: Sequence[float],
    *,
    title: str = "train/loss",
    xlabel: str = "step",
    ylabel: str = "loss",
    save_path: str | None = None,
    show: bool = True,
):
    """绘制 loss 随 step 下降的曲线。

    Args:
        losses: 每个 step 的 loss 列表，例如 [81.0, 2.25, ...]
        title: 图标题（类似 TensorBoard 的 scalar tag）
        xlabel / ylabel: 坐标轴标签
        save_path: 若给定则保存图片，例如 "loss.png"
        show: 是否弹出窗口显示
    """
    import matplotlib.pyplot as plt

    steps = list(range(1, len(losses) + 1))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, losses, color="#f57c00", linewidth=2, marker="o", markersize=4)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(1, max(steps) if steps else 1)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, ax


if __name__ == "__main__":
    # 与 optimizer_two_layers.py 第 1–10 步一致的示例数据
    demo = [
        81.0,
        2.2482,
        1.170145,
        0.65403,
        0.379288,
        0.224523,
        0.134499,
        0.081139,
        0.049155,
        0.029854,
    ]
    plot_loss(demo, save_path="loss.png")

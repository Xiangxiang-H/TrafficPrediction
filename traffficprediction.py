import numpy as np
import torch
import torch.nn as nn
import pytorch_lightning as pl
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data import random_split  # 新增这行导入
import torch.nn.functional as F


# ==================== 1. 工具函数 ====================
def calculate_laplacian(matrix):
    matrix = matrix + torch.eye(matrix.size(0))
    row_sum = matrix.sum(1)
    d_inv_sqrt = torch.pow(row_sum, -0.5).flatten()
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
    return matrix.matmul(d_mat_inv_sqrt).transpose(0, 1).matmul(d_mat_inv_sqrt)


# ==================== 2. T-GCN模型 ====================
# ==================== 模型模块 ====================
class TGCN(nn.Module):
    def __init__(self, adj, hidden_dim=64, output_dim=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.register_buffer("laplacian", calculate_laplacian(torch.FloatTensor(adj)))
        self.tgcn_cell = TGCNCell(adj, adj.shape[0], hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, inputs):
        batch_size, seq_len, num_nodes = inputs.shape
        hidden = torch.zeros(batch_size, num_nodes * self.hidden_dim).to(inputs.device)
        for t in range(seq_len):
            hidden, _ = self.tgcn_cell(inputs[:, t, :], hidden)
        return self.output_layer(hidden.view(batch_size, num_nodes, -1))  # (B,N,output_dim)


# ==================== TGCNGraphConv ====================
class TGCNGraphConv(nn.Module):
    def __init__(self, adj, in_dim, out_dim, bias=0.0):
        super().__init__()
        self.register_buffer("laplacian", calculate_laplacian(torch.FloatTensor(adj)))
        self.weights = nn.Parameter(torch.FloatTensor(in_dim, out_dim))  # 修改1：输入维度修正
        self.bias = nn.Parameter(torch.FloatTensor(out_dim))
        nn.init.xavier_uniform_(self.weights)
        nn.init.constant_(self.bias, bias)

    def forward(self, inputs, hidden):
        # inputs: (B, N), hidden: (B, N, H)
        concat = torch.cat([
            inputs.unsqueeze(2),  # (B, N, 1)
            hidden  # (B, N, H)
        ], dim=2)  # -> (B, N, H+1)

        # 新增维度验证
        assert concat.shape[2] == self.weights.shape[0]
        f"特征维度{concat.shape[2]}与权重维度{self.weights.shape[0]}不匹配"

        transformed = torch.einsum('nm,bmi->bni', self.laplacian, concat)
        return torch.einsum('bni,io->bno', transformed, self.weights) + self.bias


# ==================== 修改后的TGCNCell ====================
class TGCNCell(nn.Module):
    def __init__(self, adj, input_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        # 修改2：正确设置输入维度
        self.graph_conv1 = TGCNGraphConv(adj, hidden_dim + 1, hidden_dim * 2)
        self.graph_conv2 = TGCNGraphConv(adj, hidden_dim + 1, hidden_dim)

    def forward(self, inputs, hidden):
        batch_size, num_nodes = inputs.shape
        # 修改3：严格重塑hidden维度
        hidden = hidden.view(batch_size, num_nodes, self.hidden_dim)
        concat = torch.sigmoid(self.graph_conv1(inputs, hidden))
        r, u = torch.chunk(concat, 2, dim=2)

        c = torch.tanh(self.graph_conv2(inputs, r * hidden))
        new_hidden = u * hidden + (1 - u) * c

        return new_hidden.flatten(1), new_hidden



# ==================== 数据模块 ====================
class BikeDataModule(pl.LightningDataModule):
    def __init__(self, data_path, batch_size=32, seq_len=24, pre_len=3):
        super().__init__()
        self.data_path = data_path
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.pre_len = pre_len

    def setup(self, stage=None):
        self.full_data = np.load(self.data_path)['X']  # (N,20,T)
        total_time_steps = self.full_data.shape[2]

        # 参数校验
        if self.seq_len + self.pre_len > total_time_steps:
            raise ValueError(
                f"时间步不足: 需要{self.seq_len + self.pre_len}步，文件只有{total_time_steps}步\n"
                f"解决方案:\n"
                f"1. 减少seq_len或pre_len\n"
                f"2. 重新生成更长的时间序列数据"
            )

        X = torch.FloatTensor(self.full_data[:, :, :self.seq_len])  # (N,20,seq_len)
        Y = torch.FloatTensor(self.full_data[:, :, self.seq_len:self.seq_len + self.pre_len])  # (N,20,pre_len)

        # 转换为 (N, seq_len, 20) 和 (N, pre_len, 20)
        self.dataset = TensorDataset(X.permute(0, 2, 1), Y.permute(0, 2, 1))

        # 分割数据集
        train_size = int(0.8 * len(self.dataset))
        self.train_ds, self.val_ds = random_split(self.dataset, [train_size, len(self.dataset) - train_size])

        self.mean = X.mean(dim=(0, 2), keepdim=True)
        self.std = X.std(dim=(0, 2), keepdim=True)
        X = (X - self.mean) / (self.std + 1e-8)
        Y = (Y - self.mean) / (self.std + 1e-8)


    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size)

# ==================== 预测任务模块 ====================
class ForecastTask(pl.LightningModule):
    def __init__(self, model, lr=1e-3):
        super().__init__()
        self.model = model
        self.lr = lr

    def training_step(self, batch, batch_idx):
        x, y = batch
        pred = self.model(x)
        loss = F.mse_loss(pred, y.permute(0,2,1))
        self.log("train_loss", loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def validation_step(self, batch, batch_idx):
        x, y = batch
        pred = self.model(x)  # (B, N, pre_len)
        # 维度对齐 (B, pre_len, N) -> (B, N, pre_len)
        loss = F.mse_loss(pred, y.permute(0, 2, 1))
        self.log("val_loss", loss)
        return pred.permute(0, 2, 1), y  # 恢复原始维度用于可视化



# ==================== 5. 可视化回调 ====================
class VisCallback(pl.Callback):
    def on_validation_end(self, trainer, pl_module):
        val_loader = trainer.datamodule.val_dataloader()
        x, y = next(iter(val_loader))
        with torch.no_grad():
            pred = pl_module(x.to(pl_module.device)).cpu().numpy()

        plt.figure(figsize=(12, 6))
        for i in range(3):  # 可视化前3个节点
            plt.subplot(3, 1, i + 1)
            plt.plot(y[0, :, i], label="True")
            plt.plot(pred[0, :, i], label="Predicted")
            plt.title(f"Cluster {i} Traffic Flow")
            plt.legend()
        plt.tight_layout()
        plt.show()


# ==================== 主执行流程 ====================
if __name__ == "__main__":
    # 参数配置
    data_path = r"saved_results/X_input.npz"
    adj_path = r"saved_results/adj_matrix.csv"
    seq_len = 21
    pre_len = 3

    # 初始化
    adj_matrix = np.loadtxt(adj_path, delimiter=",")
    data_module = BikeDataModule(data_path, seq_len=seq_len, pre_len=pre_len)
    data_module.setup()  # 确保数据模块已经设置
    model = TGCN(adj_matrix, hidden_dim=64, output_dim=pre_len)
    task = ForecastTask(model, lr=1e-3)

    # 训练
    trainer = pl.Trainer(max_epochs=50)
    trainer.fit(task, datamodule=data_module)

    # 获取反归一化参数
    # 确保从正确的设备获取数据
    mean = data_module.mean.cpu().squeeze(0).squeeze(-1)  # (20,)
    std = data_module.std.cpu().squeeze(0).squeeze(-1)  # (20,)
    mean_np = mean.numpy().reshape(1, -1, 1)  # (1, 20, 1)
    std_np = std.numpy().reshape(1, -1, 1)  # (1, 20, 1)

    # 获取验证集数据
    val_loader = data_module.val_dataloader()
    x, y_true = next(iter(val_loader))

    # 预测
    with torch.no_grad():
        # 确保模型在CPU上
        model = model.cpu()
        y_pred = model(x).numpy()  # (B, N, pre_len)

    # 反归一化处理 - 确保正确的形状
    # 输入序列历史值 (B, seq_len, N) -> (B, N, seq_len)
    history = x.permute(0, 2, 1).numpy()  # (32, 20, 21)
    history_orig = history * std_np + mean_np

    # 真实值 (B, pre_len, N) -> (B, N, pre_len)
    y_true_reshaped = y_true.permute(0, 2, 1).numpy()  # (32, 20, 3)
    y_true_orig = y_true_reshaped * std_np + mean_np

    # 预测值 (B, N, pre_len)
    y_pred_orig = y_pred * std_np + mean_np

    # 取第一个样本进行可视化
    sample_idx = 0

    # 创建完整时间索引
    total_timesteps = seq_len + pre_len
    time_index = np.arange(total_timesteps)

    # 提取第一个样本的数据
    history_sample = history_orig[sample_idx]  # (20, 21)
    true_future = y_true_orig[sample_idx]  # (20, 3)
    pred_future = y_pred_orig[sample_idx]  # (20, 3)

    # 创建完整的时间序列数据
    full_true = np.hstack([history_sample, true_future])  # (20, 24)

    # 创建预测序列 - 历史部分用NaN填充
    full_pred = np.hstack([
        np.full((20, seq_len), np.nan),  # 历史部分无预测值
        pred_future  # 预测部分
    ])  # (20, 24)

    # 可视化 - 包含完整历史数据和预测结果
    plt.figure(figsize=(15, 10))

    for i in range(3):  # 绘制前3个节点
        plt.subplot(3, 1, i + 1)

        # 完整真实值（历史 + 未来）
        plt.plot(time_index, full_true[i, :],
                 label="True Values", color="blue", linewidth=2.0)

        # 预测值（只有预测部分）
        plt.plot(time_index, full_pred[i, :],
                 label="Predicted", color="red", linestyle="--", linewidth=2.0)

        # 标记预测起始点
        plt.axvline(x=seq_len - 0.5, color="gray", linestyle=":", alpha=0.8)
        plt.text(seq_len - 0.5 + 0.1, np.nanmax(full_true[i, :]) * 0.8,
                 "Prediction Start", rotation=90, fontsize=10)

        plt.title(f"Cluster {i} Bike Traffic Flow (True vs Predicted)")
        plt.xlabel("Time Step")
        plt.ylabel("Bike Count")
        plt.legend()
        plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('full_prediction_plot.png', dpi=300)
    plt.show()
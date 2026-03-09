import pandas as pd
import matplotlib.pyplot as plt
import os
from datetime import datetime
import re
import shutil
from tqdm import tqdm
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from scipy.sparse import lil_matrix
import json
from pathlib import Path

# 输入输出设置
input_file = "combined_citibike_data.csv"
output_folder = "bike_type_data"
os.makedirs(output_folder, exist_ok=True)

# 定义统一的列数据类型
dtype_spec = {
    'ride_id': 'str',
    'rideable_type': 'category',
    'started_at': 'str',
    'ended_at': 'str',
    'start_station_name': 'str',
    'start_station_id': 'str',  # 统一转为字符串类型
    'end_station_name': 'str',
    'end_station_id': 'str',  # 统一转为字符串类型
    'start_lat': 'float32',
    'start_lng': 'float32',
    'end_lat': 'float32',
    'end_lng': 'float32',
    'member_casual': 'category'
}


# 分类型处理函数
def process_bike_data(chunk, bike_type):
    """处理并清洗指定类型的骑行数据"""
    filtered = chunk[chunk["rideable_type"] == bike_type].copy()
    if filtered.empty:
        return None

    try:
        # 时间转换（增加错误处理）
        filtered['started_at'] = pd.to_datetime(
            filtered['started_at'],
            format='mixed',
            errors='coerce'
        )
        filtered['ended_at'] = pd.to_datetime(
            filtered['ended_at'],
            format='mixed',
            errors='coerce'
        )

        # 计算有效骑行时长（过滤无效数据）
        filtered['duration_min'] = (
                (filtered['ended_at'] - filtered['started_at']).dt.total_seconds() / 60
        )
        # 过滤异常时长（1分钟到24小时）
        filtered = filtered[
            (filtered['duration_min'] > 1) &
            (filtered['duration_min'] < 1440)
            ]
        return filtered.dropna(subset=['duration_min'])
    except Exception as e:
        print(f"处理{bike_type}数据时出错: {str(e)}")
        return None


# 初始化数据容器
stats = {
    'electric': {'monthly': pd.DataFrame(), 'duration': []},
    'classic': {'monthly': pd.DataFrame(), 'duration': []}
}

# 分块处理数据（增加进度显示）
chunk_size = 50000
for i, chunk in enumerate(pd.read_csv(input_file, chunksize=chunk_size, dtype=dtype_spec)):
    print(f"正在处理第 {i + 1} 个数据块...")

    # 处理电动自行车
    electric = process_bike_data(chunk, 'electric_bike')
    if electric is not None:
        # 保存数据（指定数值类型）
        electric[['duration_min']].astype('float32').to_csv(
            os.path.join(output_folder, 'electric_durations.csv'),
            mode='a', header=not os.path.exists(os.path.join(output_folder, 'electric_durations.csv')),
            index=False
        )
        # 收集时长数据
        stats['electric']['duration'].extend(electric['duration_min'].tolist())
        # 月度统计
        monthly = electric.resample('M', on='started_at').size().reset_index(name='count')
        stats['electric']['monthly'] = pd.concat([stats['electric']['monthly'], monthly])

    # 处理经典自行车
    classic = process_bike_data(chunk, 'classic_bike')
    if classic is not None:
        classic[['duration_min']].astype('float32').to_csv(
            os.path.join(output_folder, 'classic_durations.csv'),
            mode='a', header=not os.path.exists(os.path.join(output_folder, 'classic_durations.csv')),
            index=False
        )
        stats['classic']['duration'].extend(classic['duration_min'].tolist())
        monthly = classic.resample('M', on='started_at').size().reset_index(name='count')
        stats['classic']['monthly'] = pd.concat([stats['classic']['monthly'], monthly])


# 合并统计结果
def combine_stats(df):
    return df.groupby('started_at').sum().reset_index()


electric_monthly = combine_stats(stats['electric']['monthly'])
classic_monthly = combine_stats(stats['classic']['monthly'])

# 可视化设置
plt.style.use('seaborn-v0_8')
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

# 月度趋势对比
ax1.plot(electric_monthly['started_at'], electric_monthly['count'],
         label='Electric Bikes', color='#FF6F61')
ax1.plot(classic_monthly['started_at'], classic_monthly['count'],
         label='Classic Bikes', color='#6B5B95')
ax1.set_title('Monthly Ride Comparison', fontsize=14, pad=20)
ax1.set_xlabel('')
ax1.set_ylabel('Number of Rides', fontsize=10)
ax1.legend()
ax1.grid(True, alpha=0.3)


# 骑行时长分布对比
def plot_duration(ax, data, color, label):
    ax.hist(data, bins=50, range=(0, 120),
            density=True, alpha=0.7,
            color=color, label=label)
    ax.set_xlabel('Duration (minutes)', fontsize=10)
    ax.set_ylabel('Density', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend()


plot_duration(ax2, stats['electric']['duration'], '#88B04B', 'Electric')
plot_duration(ax2, stats['classic']['duration'], '#F7CAC9', 'Classic')
ax2.set_title('Ride Duration Distribution', fontsize=14, pad=20)

plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'analysis_results.png'), dpi=300)
plt.show()

print("处理完成！结果保存在：", output_folder)

# 输入文件列表
files_to_process = ['electric_bikes.csv', 'classic_bikes.csv']

# ======================== 1. 内存优化的数据读取与预处理 ========================
# 定义需要保留的列和数据类型优化
required_columns = [
    "start_station_id", "end_station_id",
    "start_lat", "start_lng", "end_lat", "end_lng", "started_at"
]

dtypes = {
    "start_station_id": "category",
    "end_station_id": "category",
    "start_lat": "float32",
    "start_lng": "float32",
    "end_lat": "float32",
    "end_lng": "float32",
    "started_at": "str"  # 后续转换为datetime
}

manhattan_bounds = {
    "lat_min": 40.70, "lat_max": 40.85,
    "lng_min": -74.02, "lng_max": -73.93
}

# 分块读取数据（内存优化）
chunk_size = 100000  # 根据内存调整
manhattan_chunks = []

for chunk in pd.read_csv(
        "combined_citibike_data.csv",
        usecols=required_columns,
        dtype=dtypes,
        chunksize=chunk_size
):
    # 筛选曼哈顿区域数据
    mask = (
            chunk["start_lat"].between(manhattan_bounds["lat_min"], manhattan_bounds["lat_max"]) &
            chunk["start_lng"].between(manhattan_bounds["lng_min"], manhattan_bounds["lng_max"]) &
            chunk["end_lat"].between(manhattan_bounds["lat_min"], manhattan_bounds["lat_max"]) &
            chunk["end_lng"].between(manhattan_bounds["lng_min"], manhattan_bounds["lng_max"])
    )
    filtered = chunk[mask].copy()

    # 优化时间解析（处理格式不一致问题）
    filtered["started_at"] = pd.to_datetime(
        filtered["started_at"],
        format="ISO8601",  # 自动处理有无毫秒的情况
        errors="coerce"
    )
    filtered = filtered.dropna(subset=["started_at"])  # 清理无效时间数据

    manhattan_chunks.append(filtered)

manhattan_data = pd.concat(manhattan_chunks)

# ======================== 2. 站点聚类 ========================
# 收集所有起点和终点的唯一站点信息
start_stations = manhattan_data[["start_station_id", "start_lat", "start_lng"]].rename(
    columns={"start_station_id": "station_id", "start_lat": "lat", "start_lng": "lng"}
)
end_stations = manhattan_data[["end_station_id", "end_lat", "end_lng"]].rename(
    columns={"end_station_id": "station_id", "end_lat": "lat", "end_lng": "lng"}
)
all_stations = pd.concat([start_stations, end_stations]).drop_duplicates(subset=["station_id"])

# 确保聚类覆盖所有出现过的站点
n_clusters = 20
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
all_stations["cluster"] = kmeans.fit_predict(all_stations[["lat", "lng"]])
cluster_mapping = all_stations.set_index("station_id")["cluster"].to_dict()

# 验证聚类结果
print("聚类标签范围:", all_stations["cluster"].unique())  # 应输出0-19

# ======================== 3. 邻接矩阵生成 ========================
# 应用映射前检查缺失值
manhattan_data["start_cluster"] = manhattan_data["start_station_id"].map(cluster_mapping)
manhattan_data["end_cluster"] = manhattan_data["end_station_id"].map(cluster_mapping)

# 确保无缺失值
assert manhattan_data["start_cluster"].isna().sum() == 0, "存在未映射的起点站点"
assert manhattan_data["end_cluster"].isna().sum() == 0, "存在未映射的终点站点"

# 创建正确维度的邻接矩阵
adj_matrix = lil_matrix((n_clusters, n_clusters), dtype=np.int32)  # 20x20
for _, row in manhattan_data.iterrows():
    i = row["start_cluster"]
    j = row["end_cluster"]
    adj_matrix[i, j] += 1

adj_matrix_dense = adj_matrix.toarray()

# 在邻接矩阵生成后添加验证
assert adj_matrix.shape == (n_clusters, n_clusters), \
    f"邻接矩阵维度错误，预期({n_clusters},{n_clusters})，实际{adj_matrix.shape}"
print(f"邻接矩阵维度验证通过：{adj_matrix.shape}")
# ======================== 4. 高效特征矩阵生成 ========================
# 生成时间索引
hourly_index = pd.date_range(
    start=manhattan_data["started_at"].min().floor("H"),
    end=manhattan_data["started_at"].max().ceil("H"),
    freq="H"
)

# 使用numpy数组替代DataFrame
feature_matrix = np.zeros((n_clusters, len(hourly_index)), dtype=np.float32)  # 动态维度

# 按小时预分组加速处理
grouped_outflow = manhattan_data.groupby(
    ["start_cluster", pd.Grouper(key="started_at", freq="H")]
).size().unstack(fill_value=0)

grouped_inflow = manhattan_data.groupby(
    ["end_cluster", pd.Grouper(key="started_at", freq="H")]
).size().unstack(fill_value=0)

# 修改分组后的索引处理
full_clusters = pd.Index(range(n_clusters), name='cluster')

grouped_outflow = grouped_outflow.reindex(full_clusters, fill_value=0)
grouped_inflow = grouped_inflow.reindex(full_clusters, fill_value=0)

# 合并流量数据
for cluster in range(20):
    outflow = grouped_outflow.loc[cluster].reindex(hourly_index, fill_value=0)
    inflow = grouped_inflow.loc[cluster].reindex(hourly_index, fill_value=0)
    feature_matrix[cluster] = (outflow + inflow).values.astype(np.float32)

# 归一化处理
scaler = MinMaxScaler()
feature_matrix_normalized = scaler.fit_transform(feature_matrix.T).T  # (20, timesteps)

# ======================== 5. T-GCN输入生成 ========================
T = 24  # 历史时间窗口长度

# 使用滑动窗口视图替代循环
windows = np.lib.stride_tricks.sliding_window_view(
    feature_matrix_normalized, window_shape=T, axis=1
)
X = np.transpose(windows, (1, 0, 2))  # Shape: (样本数, 20, 24)

print("最终输入形状:", X.shape)


# ======================== 6. 数据保存模块 ========================


# 定义存储路径（绝对路径更可靠）
output_dir = Path(r"D:\trafficprediction\.venv\saved_results")  # ① 存储目录
os.makedirs(output_dir, exist_ok=True)                   # ② 自动创建目录

# 保存邻接矩阵（CSV格式）
pd.DataFrame(adj_matrix_dense).to_csv(
    output_dir / "adj_matrix.csv",
    header=False,
    index=False,
)

# 保存归一化特征矩阵（二进制格式）
np.save(
    output_dir / "feature_matrix.csv",
    feature_matrix_normalized
)

# 保存T-GCN输入数据（压缩格式）
np.savez_compressed(
    output_dir / "X_input.npz",
    X=X
)

# 保存聚类映射关系（JSON格式）
with open(output_dir / "cluster_mapping.json", "w") as f:
    json.dump(cluster_mapping, f, indent=2)

print(f"""
=== 数据保存完成 ===
存储位置：{output_dir.resolve()}
生成文件：
  - adj_matrix.csv        (邻接矩阵)
  - feature_matrix.npy    (归一化特征矩阵)
  - X_input.npz           (T-GCN输入数据)
  - cluster_mapping.json  (站点聚类映射)
""")
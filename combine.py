import pandas as pd
import os

# 设置文件夹路径
folder_path = 'citibikedata'

# 获取所有CSV文件
all_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.csv')]

# 读取并合并所有CSV文件
combined_csv = pd.concat([pd.read_csv(f) for f in all_files])

# 保存合并后的文件
combined_csv.to_csv("combined_citibike_data.csv", index=False)

print(f"已合并 {len(all_files)} 个文件到 combined_citibike_data.csv")
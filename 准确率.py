import torch
from torch.utils.data import DataLoader

from LSTM import LSTM
from 数据集 import WeatherDataset

model = LSTM()
model.load_state_dict(torch.load('./weights/LSTM.pth', weights_only=True, map_location='cpu'))
model.eval()

threshold = 0.1

ds = WeatherDataset()
dl = DataLoader(ds, batch_size=100, shuffle=False)
# 回归任务指标
temp_mae = 0.0
temp_rmse = 0.0
count = 0
# 分类任务指标
weather_accuracy = 0.0
wind_dir_accuracy = 0.0
wind_speed_accuracy = 0.0

with torch.inference_mode():
    for i, (inputs, labels) in enumerate(dl):
        # y: 模型的预测值 (N, L, 41)
        # 前 5 个是回归任务，所以前五个输出 5 个特征，代表预测的 最高最低温度，平均温度温差 湿度
        # 接下来的 9 + 9 = 18 个特征代表预测的 多分类 天气
        # 接下来的 8 + 8 = 16 个特征代表预测的 多分类 风向
        # 接下来的 1 + 1 = 2 个特征代表 二分类任务的 风速
        # 模型的每条数据应该预测 5 + 18 + 16 + 2 = 41 个特征
        # label: 真实值 (N, L, 11)
        y, h, c = model(inputs)
        batch_size = inputs.shape[0]
        count += batch_size
        pred = torch.empty_like(labels)
        # 1 回归任务评估（温度，湿度）
        regression_pred = y[..., :5]
        regression_lab = labels[..., :5]
        # 平均绝对误差
        temp_mae += torch.mean(torch.abs(regression_pred - regression_lab)).item()*batch_size
        # 均方根误差
        temp_rmse += torch.sqrt(torch.mean((regression_pred - regression_lab) ** 2)).item()*batch_size

        # 2.天气分类评估
        weather_pred = y[..., 5:23].reshape(*y.shape[:2], 2, 9).softmax(dim=-1).argmax(dim=-1)
        weather_lab = labels[..., 5:7]
        weather_accuracy += (weather_pred == weather_lab).float().mean().item()*batch_size

        # 3. 风向分类评估
        wind_dir_pred = y[..., 23:39].reshape(*y.shape[:2], 2, 8).softmax(dim=-1).argmax(dim=-1)
        wind_dir_lab = labels[..., 7:9]
        wind_dir_accuracy += (wind_dir_pred == wind_dir_lab).float().mean().item()*batch_size

        # 4. 风速二分类评估
        wind_speed_pred = y[..., 39:].sigmoid().round()
        wind_speed_lab = labels[..., 9:]
        wind_speed_accuracy += (wind_speed_pred == wind_speed_lab).float().mean().item()*batch_size

# 计算平均值
temp_mae = temp_mae / count
temp_rmse = temp_rmse / count
weather_accuracy = weather_accuracy / count
wind_dir_accuracy = wind_dir_accuracy / count
wind_speed_accuracy = wind_speed_accuracy / count

print("=== 模型评估结果 ===")
print(f"回归任务 - 平均绝对误差: {temp_mae:.4f}")
print(f"回归任务 - 均方根误差: {temp_rmse:.4f}")
print(f"天气分类准确率: {weather_accuracy:.2%}")
print(f"风向分类准确率: {wind_dir_accuracy:.2%}")
print(f"风速分类准确率: {wind_speed_accuracy:.2%}")



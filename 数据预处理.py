import re
import pandas as pd
import os
import json

# 匹配温度的正则
temp_regex = re.compile(r'(^-?\d+(?:\.\d+)?)℃$')
#  匹配湿度的正则
humidity_regex = re.compile(r'(.+)%')
# 中间有转字的正则
regex = re.compile(r'([^转]+)(?:转([^转]+))?')
weathers = ['晴', '多云', '阴', '阵雨', '雷阵雨', '小雨', '中雨', '大雨', '暴雨']
wind_directions = ['东风', '西风', '南风', '北风', '东北风', '东南风', '西北风', '西南风']
wind_speeds = ['<3级', '3-4级']

# 归一化温度
# def temp_norm1(temp):
#     rate = (temp + 100) / 200
#     x = rate * 2
#     x = x -1
#     return x

def temp_norm2(temp, current_min, current_max, target_min, target_max):
    _current_max = current_max - current_min
    _temp = temp - current_min
    rate = _temp / _current_max
    _target_max = target_max - target_min
    x = rate * _target_max
    x = x + target_min
    return x


# 读取所有原始数据
for entry in os.scandir('原始数据'):
    if entry.name == '重庆天气1.csv':
        df = pd.read_csv(entry.path, encoding='gbk')
    else:
        continue
    processed_data = []

    for i, row in df.iterrows():
        row_data = {}
        high_temp = row['最高温度']
        result = temp_regex.search(high_temp)
        high_temp = float(result.groups()[0])
        # 归一化温度
        high_temp = temp_norm2(high_temp, -100, 100, -1, 1)
        row_data['high_temp'] = high_temp
        # 处理最低温度
        low_temp = row['最低温度']
        result = temp_regex.search(low_temp)
        low_temp = float(result.groups()[0])
        low_temp = temp_norm2(low_temp, -100, 100, -1, 1)
        row_data['low_temp'] = low_temp
        # 处理温差
        temp_span = row['温差']
        result = temp_regex.search(temp_span)
        temp_span = float(result.groups()[0])
        temp_span = temp_norm2(temp_span, -100, 100, -1, 1)
        row_data['temp_span'] = temp_span
        # 处理平均温度
        mean_temp = row['平均温度']
        result = temp_regex.search(mean_temp)
        mean_temp = float(result.groups()[0])
        mean_temp = temp_norm2(mean_temp, -100, 100, -1, 1)
        row_data['mean_temp'] = mean_temp
        # 处理湿度
        humidity = row['平均湿度']
        humidity = humidity_regex.search(humidity)
        humidity = float(humidity.groups()[0])
        # 归一化湿度
        humidity = humidity / 100
        row_data['humidity'] = humidity

        # 处理天气
        weather = row['天气']
        mathch = regex.search(weather)
        groups = mathch.groups()
        row_data['weather_form'] = weathers.index(groups[0])
        row_data['weather_to'] = row_data['weather_form']if groups[1] is None else weathers.index(groups[1])
        # 处理风向和风速
        wind_direction, wind_speed = row['风向/风速'].split()
        groups = regex.search(wind_direction).groups()
        row_data['wind_direction_from'] = wind_directions.index(groups[0])
        row_data['wind_direction_to'] = row_data['wind_direction_from'] if groups[1] is None else wind_directions.index(groups[1])
        # 风速处理
        groups = regex.search(wind_speed).groups()
        row_data['wind_speed_from'] = wind_speeds.index(groups[0])
        row_data['wind_speed_to'] = row_data['wind_speed_from'] if groups[1] is None else wind_speeds.index(groups[1])

        processed_data.append(row_data)
    save_path = os.path.join('处理后数据', f'{os.path.splitext(entry.name)[0]}.json')
    # 保存 json 文件
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(processed_data, f)
        print('数据处理成功！已保存！')

import os
import re
import pandas as pd

regex = re.compile(r'([^转]+)(?:转([^转]+))?')

all_weather = []

for entey in os.scandir('原始数据'):
    df = pd.read_csv(entey.path, encoding='gbk')
    for i, row in df.iterrows():
        weather = row['天气']
        result = regex.search(weather)
        groups = result.groups()
        all_weather += [group for group in groups if group is not None]

all_weather = list(set(all_weather))
print(all_weather)

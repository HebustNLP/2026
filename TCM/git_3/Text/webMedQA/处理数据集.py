import json
from collections import defaultdict
import random


random.seed(42)

# 需要保留的标签
valid_labels = ['内科', '妇产科', '外科', '耳鼻喉科', '皮肤科', '儿科']

# 输入和输出文件路径
input_file = '/home/zhangxiaohan/Text/Datasets/webMedQA/medQA.test.txt'
test_output_file = '/home/zhangxiaohan/Text/Datasets/webMedQA/test_data_cleaned.json'
train_output_file = '/home/zhangxiaohan/Text/Datasets/webMedQA/train_data_cleaned.json'

# 创建字典存储科室数据
filtered_data_by_label = defaultdict(list)

# 读取并处理TXT文件
with open(input_file, 'r', encoding='utf-8') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) != 5:
            continue
        
        label, _id, number, question, answer = parts
        
        if label in valid_labels:
            filtered_data_by_label[label].append({
                'ques_title': question,
                'ques_content': ' ',  # 保持与原代码一致的空内容
                'ans_contents': [answer],
                'categories': [label]
            })

# 分割测试集和训练集
test_data = []
train_data = []

for label, data_list in filtered_data_by_label.items():
    # 前500条作为测试集，剩余作为训练集
    random.shuffle(data_list)
    test_data.extend(data_list[:500])
    if len(data_list) > 5500:
        train_data.extend(data_list[500:5500])  # 自动处理不足500条的情况
    else:
        train_data.extend(data_list[500:])  # 自动处理不足500条的情况

# 保存测试集
if test_data:
    with open(test_output_file, 'w', encoding='utf-8') as f:
        json.dump(test_data, f, ensure_ascii=False, indent=4)
    print(f"测试集已保存至 {test_output_file}（{len(test_data)}条）")
else:
    print("没有有效的测试数据保存")

# 保存训练集
if train_data:
    with open(train_output_file, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=4)
    print(f"训练集已保存至 {train_output_file}（{len(train_data)}条）")
else:
    print("没有有效的训练数据保存")
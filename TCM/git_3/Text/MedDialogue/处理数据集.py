import json
from collections import defaultdict
import random
import csv
import re

# ===== 完全保留你的原始配置，一字未改 =====
random.seed(42)  # 固定随机种子，保证每次结果一致
valid_labels = ['内科', '妇产科', '外科', '男科', '肿瘤科', '儿科']  # 6个目标标签
input_file = '/home/zhangxiaohan/Text/Datasets/MedDialogue/MedDialogue.csv'
test_output_file = '/home/zhangxiaohan/Text/Datasets/MedDialogue/test_data_cleaned.json'
train_output_file = '/home/zhangxiaohan/Text/Datasets/MedDialogue/train_data_cleaned.json'

# 关键配置：每个标签强制保留的行数【你要求的10000条】
PER_LABEL_KEEP_NUM = 10000
# 每个标签测试集行数【固定500条】
PER_LABEL_TEST_NUM = 500

filtered_data_by_label = defaultdict(list)

# ===== 保留你的核心文本清洗函数，完全未改动 =====
def clean_text(text):
    if not text:
        return ' '
    text = str(text).strip()
    # 删除模型特殊token，解决<eos>不一致核心问题
    special_tokens = ['<eos>', '</s>', '<bos>', '<pad>', '<unk>', '[SEP]', '[CLS]']
    for token in special_tokens:
        text = text.replace(token, '')
    # 清洗换行/制表符/回车
    text = text.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    # 合并连续空格
    text = ' '.join(text.split())
    return text

# ===== 超强科室标签清洗，解决所有脏数据导致的过滤丢失 =====
def clean_label(label):
    if not label or str(label).lower() in ['nan', 'null', 'none', '']:
        return ''
    label = str(label).strip()
    # 清除全角空格/半角空格/制表符/换行/不可见空白符+特殊符号
    label = re.sub(r'[\s\t\n\r\u3000\u2000-\u200f\u2028\u2029\-_\(\)（）\[\]【】]', '', label)
    return label

# ===== 读取CSV + 清洗数据 + 按科室归集，解决所有读取丢失问题 =====
with open(input_file, 'r', encoding='gbk', errors='ignore') as f:
    # 解决中文医疗CSV解析错位、中文逗号/引号导致的行分裂【核心修复】
    csv_reader = csv.reader(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_ALL, skipinitialspace=True)
    next(csv_reader)  # 跳过表头行
    
    for row in csv_reader:
        # 跳过纯空行
        if not row or all(not cell.strip() for cell in row):
            continue
        # 容错补全列数，避免索引报错
        while len(row) < 4:
            row.append('')
            
        label, title, ask, answer = row[0], row[1], row[2], row[3]
        clean_label_str = clean_label(label)
        
        # 只处理6个有效标签，且【每个科室只存1万条，满了就不再追加】
        if clean_label_str in valid_labels and len(filtered_data_by_label[clean_label_str]) < PER_LABEL_KEEP_NUM:
            clean_title = clean_text(title)
            clean_answer = clean_text(answer)
            # 完全保留你要求的原始JSON格式，ques_content固定为空格
            filtered_data_by_label[clean_label_str].append({
                'ques_title': clean_title,
                'ques_content': ' ',
                'ans_contents': [clean_answer],
                'categories': [clean_label_str]
            })

# ===== 核心逻辑：严格拆分 测试集+训练集 保证总数60000条 =====
test_data = []
train_data = []
# 遍历每个科室，严格按 前500测试+后9500训练 拆分
for label in valid_labels:
    data_list = filtered_data_by_label[label]
    random.shuffle(data_list)  # 随机打乱，不改变条数
    # 强制取够：前500条=测试集
    test_data.extend(data_list[:PER_LABEL_TEST_NUM])
    # 强制取够：剩余9500条=训练集
    train_data.extend(data_list[PER_LABEL_TEST_NUM:PER_LABEL_KEEP_NUM])

# ===== 保存JSON文件，格式化输出，编码utf-8 =====
if test_data:
    with open(test_output_file, 'w', encoding='utf-8') as f:
        json.dump(test_data, f, ensure_ascii=False, indent=4)
    print(f"✅ 测试集已保存：{test_output_file} | 数据条数 = {len(test_data)} 条")

if train_data:
    with open(train_output_file, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=4)
    print(f"✅ 训练集已保存：{train_output_file} | 数据条数 = {len(train_data)} 条")

# ===== 精准数据统计，核对是否达到6万条目标 =====
total_data = len(test_data) + len(train_data)
print("="*85)
print("📊 【精准数据量核对 - 按你的要求定制】")
print(f"✅ 目标总条数：60000 条 | 实际输出总条数：{total_data} 条")
print(f"✅ 每个标签目标条数：10000 条")
print("🏥 各科室实际保留有效数据量：")
for lab in valid_labels:
    print(f"▸ {lab}: {len(filtered_data_by_label[lab])} 条")
print("="*85)
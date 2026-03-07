import re
import torch
from transformers import BertTokenizer, BertModel
import numpy as np
import pickle
from tqdm import tqdm
import os


def parse_file(filename):
    pattern = re.compile(r'"(\d+)":\s*"<s>(.*?)Answer:\s*(.*?)"')
    fallback_pattern = re.compile(r'"(\d+)":\s*(NaN|null|None)', re.IGNORECASE)
    number_pattern = re.compile(r'^\d+\.\s*')
    data = []

    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            match = pattern.search(line)
            if match:
                number = int(match.group(1))
                answer_text = match.group(3).strip()
                if number_pattern.match(answer_text):
                    answer_text = number_pattern.sub('', answer_text)
                data.append((number, answer_text))
            else:
                fallback = fallback_pattern.search(line)
                if fallback:
                    number = int(fallback.group(1))
                    data.append((number, None))  # 用 None 表示 NaN 行

    return sorted(data, key=lambda x: x[0])


# 2. 保存两列数据到文本文件
def save_text_data(data, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for number, text in data:
            f.write(f"{number}\t{text}\n")

# 3. 加载BERT模型
def load_bert_model(model_path):
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertModel.from_pretrained(model_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    return tokenizer, model

# 4. 提取BERT特征
def extract_features(data, tokenizer, model, feature_dim=768):
    device = next(model.parameters()).device
    features = []
    zero_vector = np.zeros((1, feature_dim))

    for number, text in tqdm(data, desc="Extracting features"):
        if text is None:
            print(f"[ID {number}] 文本为 None（NaN），使用零向量填充")
            features.append((number, zero_vector))
            continue

        inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        cls_feature = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        features.append((number, cls_feature))

    return features


# 5. 主程序
def main():
    # 输入文件路径
    input_file = "/home/zhangxiaohan/Picture/med-flamingo/rotated0.txt"  
    model_path = "/home/sharing/disk1/CM/bert-base-uncased"
    feature_output_file = "/home/zhangxiaohan/Picture/med-flamingo/rotated0.pkl"
    
    # 1. 解析文件
    print("Parsing file...")
    data = parse_file(input_file)
    
    # 2. 保存文本数据
    print("Saving text data...")
    
    
    # 3. 加载BERT模型
    print("Loading BERT model...")
    tokenizer, model = load_bert_model(model_path)
    
    # 4. 提取特征
    print("Extracting features...")
    features = extract_features(data, tokenizer, model)
    
    # 5. 保存特征
    with open(feature_output_file, 'wb') as f:
        pickle.dump(features, f)
    
    print(f"Features saved to {feature_output_file}")

if __name__ == "__main__":
    main()



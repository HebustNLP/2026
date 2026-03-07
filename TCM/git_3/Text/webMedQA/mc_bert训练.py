import torch
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments
)
from datasets import Dataset
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
import json
import pandas as pd
import numpy as np
from datetime import datetime
import os
import joblib

# 设备设置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 保留原优质评估指标函数（提升模型评估的全面性）
def compute_metrics(eval_pred):
    """计算分类任务的准确率、加权F1、宏平均F1"""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_weighted": f1_score(labels, predictions, average="weighted"),
        "f1_macro": f1_score(labels, predictions, average="macro")
    }

def run_train(dataset):
    # ========== 核心修改1：mc-bert 输出路径独立，避免和其他模型混叠 ==========
    output_dir = f'/home/zhangxiaohan/Text/webMedQA/zhangxiaohan/results/mc-bert/{dataset}'
    output_file = os.path.join(output_dir, f"{dataset}.json")
    
    # 确保输出目录存在（不存在则创建）
    os.makedirs(output_dir, exist_ok=True)

    # ========== 数据集路径适配（完全复刻你成功代码的路径逻辑，无修改） ==========
    train_file = f'/home/zhangxiaohan/Text/Datasets/webMedQA/train_data_cleaned.json'
    test_file = f'/home/zhangxiaohan/Text/Datasets/webMedQA/test_data_cleaned.json'

    # 检查数据集文件是否存在
    if not os.path.exists(train_file) or not os.path.exists(test_file):
        print(f"❌ 数据集文件不存在：{train_file} 或 {test_file}")
        return

    with open(train_file, 'r', encoding='utf-8') as f:
        train_data = json.load(f)

    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    # 将JSON数据转为DataFrame
    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)

    # ========== 合并文本字段（完全复刻成功代码的合并逻辑，无修改） ==========
    train_df['text'] = train_df['ques_title'] + " " + train_df['ques_content'] + " " + train_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['text'] = test_df['ques_title'] + " " + test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # ========== 标签编码（完全复刻成功代码逻辑，一致的类别提取方式，无修改） ==========
    label_encoder = LabelEncoder()
    train_df['label'] = label_encoder.fit_transform(train_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else ''))
    test_df['label'] = label_encoder.transform(test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else ''))

    print("Classes:", label_encoder.classes_)
    print(f"\n===== 数据集 {dataset} 信息 =====")
    print(f"训练集数量: {len(train_df)}, 测试集数量: {len(test_df)}")
    print(f"类别数: {len(label_encoder.classes_)}")

    # 转换为datasets格式
    train_dataset = Dataset.from_pandas(train_df[['text', 'label']])
    test_dataset = Dataset.from_pandas(test_df[['text', 'label']])

    # ========== 核心修改2：加载指定路径的 mc-bert 模型和Tokenizer 【唯一核心改动】 ==========
    mcbert_model_path = '/home/sharing/disk1/CM/mc-bert'
    tokenizer = AutoTokenizer.from_pretrained(mcbert_model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        mcbert_model_path,
        num_labels=len(label_encoder.classes_),
        ignore_mismatched_sizes=True  # 忽略分类头权重不匹配警告，和成功代码一致
    )

    # ========== mc-bert 关键适配：必加 pad_token 设置（BERT类模型通用） ==========
    # mc-bert大概率无默认pad_token，这里兜底设置，避免训练/推理时报错，重中之重
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.cls_token
        model.config.pad_token_id = tokenizer.pad_token_id
        model.resize_token_embeddings(len(tokenizer)) # 适配tokenizer的词表大小

    model.to(device)  # 将模型移到指定设备

    # ========== 数据预处理函数（完全复刻成功代码逻辑，无修改） ==========
    def preprocess_function(examples):
        return tokenizer(
            examples['text'],
            padding="max_length",
            truncation=True,
            max_length=512
        )

    # 对训练集和测试集进行tokenize
    train_dataset = train_dataset.map(preprocess_function, batched=True)
    test_dataset = test_dataset.map(preprocess_function, batched=True)

    # 设置数据格式（完全复刻成功代码逻辑，无修改）
    train_dataset.set_format(
        type='torch',
        columns=['input_ids', 'attention_mask', 'label']
    )
    test_dataset.set_format(
        type='torch',
        columns=['input_ids', 'attention_mask', 'label']
    )

    # ========== 训练参数 【完全复刻成功代码的参数，一字未改，最稳定版本】 ==========
    training_args = TrainingArguments(
        output_dir=output_dir,          # 输出目录（最终模型会保存在这里）
        num_train_epochs=3,             # 训练周期数（保持一致）
        per_device_train_batch_size=4,  # 显存适配，和MedBERT一致
        per_device_eval_batch_size=8,   # 显存适配，和MedBERT一致
        warmup_steps=500,               # 预热步数（保持一致）
        weight_decay=0.01,              # 权重衰减（防止过拟合）
        logging_dir=os.path.join(output_dir, 'logs'),  # 日志目录规范到数据集目录下
        logging_steps=10,
        evaluation_strategy="epoch",    # 每个周期评估一次
        save_strategy="no",             # 核心：完全不保存checkpoint（解决冲突）
        save_total_limit=None,          # 配合关闭checkpoint保存
        # 完全删除 load_best_model_at_end=True —— 解决核心冲突问题
    )

    # ========== 使用Trainer进行训练（逻辑一致，保留自定义评估指标，无修改） ==========
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics     # 保留优质的多指标评估
    )

    # 训练模型
    print(f"\n🚀 开始训练 {dataset} 数据集的mc-bert模型...")
    trainer.train()

    # 在测试集上评估模型并保存结果
    results = trainer.evaluate(test_dataset)
    print(f"\n✅ {dataset} 评估结果:", results)

    # ========== 保存结构化的评估结果（完全复刻成功代码，无修改） ==========
    results['train_time'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results['num_classes'] = len(label_encoder.classes_)
    results['classes'] = label_encoder.classes_.tolist()
    results['dataset'] = dataset

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    print(f"✅ 评估结果已保存到: {output_file}")

    # ========== 手动保存tokenizer + 最终模型 【完全复刻成功代码，无修改】 ==========
    tokenizer.save_pretrained(output_dir)
    print(f"✅ Tokenizer已保存到: {output_dir}")
    
    model.save_pretrained(output_dir)
    print(f"✅ 最终模型已手动保存到: {output_dir}")

    # ========== 保存标签编码器（复刻成功代码的额外功能，无修改） ==========
    joblib.dump(label_encoder, os.path.join(output_dir, 'label_encoder.pkl'))
    print(f"✅ 标签编码器已保存到: {os.path.join(output_dir, 'label_encoder.pkl')}")

# ========== 批量训练数据集（完全复刻成功代码逻辑，默认只跑webMedQA） ==========
if __name__ == "__main__":
    # 按需注释/取消注释数据集，可直接批量训练4个数据集
    datasets = ['webMedQA']
    # datasets = ['山大数据集', 'CMDD', 'Huatuo-26M', 'webMedQA']
    for dataset in datasets:
        print("="*80)
        print(f"开始处理数据集：{dataset}")
        print("="*80)
        try:
            run_train(dataset)
            print(f"\n🎉 {dataset} 训练完成！\n")
        except Exception as e:
            print(f"\n❌ {dataset} 训练失败: {str(e)}\n")
            continue
    
    print("🎉 所有数据集训练完成！")
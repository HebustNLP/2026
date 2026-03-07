
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from sklearn.preprocessing import LabelEncoder
import json
import pandas as pd
from datetime import datetime
import os
import joblib

# 设备设置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def run_train(dataset):
    # ========== 核心对齐：规范输出路径（按BERT成功代码风格） ==========
    output_dir = f'/home/zhangxiaohan/Text/webMedQA/zhangxiaohan/results/BERT-chinese/{dataset}'
    output_file = os.path.join(output_dir, f"{dataset}.json")  # 规范路径拼接
    
    # 确保输出目录存在（不存在则创建）
    os.makedirs(output_dir, exist_ok=True)

    # ========== 数据集路径适配（多数据集批量训练） ==========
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

    # 合并 Q 和 A（和BERT成功代码逻辑一致）
    train_df['text'] = train_df['ques_title'] + " " + train_df['ques_content'] + " " + train_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['text'] = test_df['ques_title'] + " " + test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # 编码科室信息 C（和BERT成功代码逻辑一致）
    label_encoder = LabelEncoder()
    train_df['label'] = label_encoder.fit_transform(train_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else ''))
    test_df['label'] = label_encoder.transform(test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else ''))  # 使用训练集中的标签编码

    print("Classes:", label_encoder.classes_)

    # 转换为datasets格式
    train_dataset = Dataset.from_pandas(train_df[['text', 'label']])
    test_dataset = Dataset.from_pandas(test_df[['text', 'label']])

    # ========== 加载BART Tokenizer（保留原路径） ==========
    tokenizer = AutoTokenizer.from_pretrained('/home/sharing/disk1/CM/bert-base-chinese')

    # 数据预处理函数（和BERT成功代码逻辑一致）
    def preprocess_function(examples):
        return tokenizer(examples['text'], padding="max_length", truncation=True, max_length=512)

    # 对训练集和测试集进行tokenize
    train_dataset = train_dataset.map(preprocess_function, batched=True)
    test_dataset = test_dataset.map(preprocess_function, batched=True)

    # 设置数据格式（和BERT成功代码逻辑一致）
    train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
    test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

    # ========== 加载BART模型（添加ignore_mismatched_sizes，对齐BERT成功代码） ==========
    model = AutoModelForSequenceClassification.from_pretrained(
        '/home/sharing/disk1/CM/bert-base-chinese', 
        num_labels=len(label_encoder.classes_),
        ignore_mismatched_sizes=True  # 忽略权重不匹配的警告，对齐BERT成功代码
    )
    model.to(device)  # 将模型移到device

    # ========== 核心对齐：训练参数（完全复刻BERT成功代码的参数逻辑） ==========
    training_args = TrainingArguments(
        output_dir=output_dir,          # 输出目录（最终模型会保存在这里）
        num_train_epochs=3,             # 训练周期数（保持一致）
        per_device_train_batch_size=4,  # BART显存需求高，保留原4的批次大小
        per_device_eval_batch_size=8,   # BART显存需求高，保留原8的批次大小
        warmup_steps=500,               # 预热步数（保持一致）
        weight_decay=0.01,              # 权重衰减（保持一致）
        logging_dir=os.path.join(output_dir, 'logs'),  # 日志目录（规范到数据集目录下）
        logging_steps=10,
        evaluation_strategy="epoch",    # 每个周期评估一次
        save_strategy="no",             # 核心：完全不保存checkpoint（对齐BERT成功代码）
        save_total_limit=None,          # 配合关闭checkpoint保存
        # 完全删除 load_best_model_at_end=True —— 解决核心冲突（对齐BERT成功代码）
    )

    # 使用Trainer进行训练（逻辑一致）
    trainer = Trainer(
        model=model,                         # BART模型
        args=training_args,                  # 对齐后的训练参数
        train_dataset=train_dataset,         # 训练集
        eval_dataset=test_dataset,           # 测试集
        tokenizer=tokenizer,                 # BART的Tokenizer
    )

    # 训练模型
    trainer.train()

    # 在测试集上评估模型
    results = trainer.evaluate(test_dataset)
    print("Evaluation results:", results)

    # ========== 核心对齐：保存结构化的评估结果（复刻BERT成功代码） ==========
    results['train_time'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results['num_classes'] = len(label_encoder.classes_)
    results['classes'] = label_encoder.classes_.tolist()  # 保存类别映射

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    print(f"评估结果已保存到: {output_file}")

    # ========== 核心对齐：手动保存tokenizer（复刻BERT成功代码） ==========
    tokenizer.save_pretrained(output_dir)
    print(f"Tokenizer已保存到: {output_dir}")

    # ========== 核心对齐：强制手动保存最终模型（复刻BERT成功代码） ==========
    model.save_pretrained(output_dir)
    print(f"✅ 最终模型已手动保存到: {output_dir}")

    # 额外：保存标签编码器（保留原功能）
    joblib.dump(label_encoder, os.path.join(output_dir, 'label_encoder.pkl'))
    print(f"标签编码器已保存到: {os.path.join(output_dir, 'label_encoder.pkl')}")


# ========== 批量训练数据集（保留原逻辑） ==========
if __name__ == "__main__":
    # 按需注释/取消注释数据集
    datasets = ['webMedQA']
    for dataset in datasets:
        print("="*80)
        print(f"开始处理数据集：{dataset}")
        print("="*80)
        run_train(dataset)
    
    print("\n🎉 所有数据集训练完成！")
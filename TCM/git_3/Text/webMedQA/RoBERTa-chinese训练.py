import torch
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
import json
import pandas as pd
import numpy as np
from datetime import datetime
import os
import joblib  # 新增，和成功代码一致保存标签编码器

# 设备设置 【完全对齐成功代码】
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 评估指标函数 【完全保留你的优质函数，一字未改】
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_weighted": f1_score(labels, predictions, average="weighted"),
        "f1_macro": f1_score(labels, predictions, average="macro")
    }

def run_train(dataset):
    # ========== 1. 规范路径设置 【核心对齐成功代码，每个数据集独立目录】 ==========
    output_dir = f'/home/zhangxiaohan/Text/webMedQA/zhangxiaohan/results/RoBERTa-chinese/{dataset}'
    output_file = os.path.join(output_dir, f"{dataset}.json")
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # ========== 2. 加载数据集 【完全对齐成功代码路径+异常检查】 ==========
    train_file = f'/home/zhangxiaohan/Text/Datasets/{dataset}/train_data_cleaned.json'
    test_file = f'/home/zhangxiaohan/Text/Datasets/{dataset}/test_data_cleaned.json'

    # 检查数据集文件是否存在，新增异常处理
    if not os.path.exists(train_file) or not os.path.exists(test_file):
        print(f"❌ 数据集文件不存在：{train_file} 或 {test_file}")
        return

    with open(train_file, 'r', encoding='utf-8') as f:
        train_data = json.load(f)

    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    # ========== 3. 数据预处理 【完全复刻成功代码逻辑，无改动】 ==========
    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)

    # 合并 Q 和 A 文本，逻辑完全一致
    train_df['text'] = train_df['ques_title'] + " " + train_df['ques_content'] + " " + train_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['text'] = test_df['ques_title'] + " " + test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # 标签编码，逻辑完全一致
    label_encoder = LabelEncoder()
    train_df['label'] = label_encoder.fit_transform(train_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else ''))
    test_df['label'] = label_encoder.transform(test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else ''))

    # 打印数据集信息 【对齐成功代码的打印格式】
    print("="*80)
    print(f"\n===== 数据集 {dataset} 信息 =====")
    print(f"类别列表: {label_encoder.classes_}")
    print(f"训练集数量: {len(train_df)}, 测试集数量: {len(test_df)}")
    print(f"类别数: {len(label_encoder.classes_)}")
    print("="*80)

    # 转换为datasets格式
    train_dataset = Dataset.from_pandas(train_df[['text', 'label']])
    test_dataset = Dataset.from_pandas(test_df[['text', 'label']])

    # ========== 4. 加载RoBERTa中文Tokenizer和模型 【保留你的原配置+优化兜底】 ==========
    roberta_model_path = '/home/sharing/disk1/CM/chinese-roberta-wwm-ext'
    tokenizer = BertTokenizer.from_pretrained(roberta_model_path)
    tokenizer.padding_side = "right"  # 保留你的优化，避免训练警告
    
    # pad_token兜底设置（保险起见，和成功代码一致）
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 加载RoBERTa模型，保留你的核心配置
    model = BertForSequenceClassification.from_pretrained(
        roberta_model_path,
        num_labels=len(label_encoder.classes_),
        ignore_mismatched_sizes=True  # 忽略分类头权重不匹配警告
    )
    model.to(device)  # 移到指定设备，和成功代码一致

    # ========== 5. 数据预处理函数 【完全保留你的配置，无改动】 ==========
    def preprocess_function(examples):
        return tokenizer(
            examples['text'], 
            padding="max_length", 
            truncation=True, 
            max_length=512,
            return_attention_mask=True
        )

    # 对训练集和测试集进行tokenize
    train_dataset = train_dataset.map(preprocess_function, batched=True, batch_size=32)
    test_dataset = test_dataset.map(preprocess_function, batched=True, batch_size=32)

    # 设置数据格式 【完全一致】
    train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
    test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

    # ========== 6. 定义训练参数 【核心修改，完全对齐成功代码，解决冲突问题】 ==========
    training_args = TrainingArguments(
        output_dir=output_dir,          # 每个数据集独立输出目录
        num_train_epochs=3,             # 保持3轮训练，一致
        per_device_train_batch_size=4,  # 对齐成功代码，显存适配，避免OOM
        per_device_eval_batch_size=8,   # 对齐成功代码，显存适配
        warmup_steps=500,               # 预热步数一致
        weight_decay=0.01,              # 权重衰减一致
        logging_dir=os.path.join(output_dir, 'logs'),  # 日志目录规范到数据集目录下
        logging_steps=10,
        evaluation_strategy="epoch",    # 每个epoch评估一次
        save_strategy="no",             # ✅核心修改：关闭checkpoint保存，解决冲突
        save_total_limit=None,          # ✅配合关闭保存，删除限制
        fp16=True if torch.cuda.is_available() else False,  # ✅对齐成功代码，GPU才开混合精度
        remove_unused_columns=False,    # ✅保留数据列，避免丢失
        report_to="none"                # ✅不使用额外日志工具，简化训练
        # ✅删除 load_best_model_at_end=True，彻底解决核心冲突问题
    )

    # ========== 7. 初始化Trainer并训练 【逻辑一致，无改动】 ==========
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )

    # 训练模型
    print(f"\n🚀 开始训练 {dataset} 数据集的RoBERTa中文模型...")
    trainer.train()

    # ========== 8. 评估并保存结果 【完全复刻成功代码，全部对齐】 ==========
    results = trainer.evaluate(test_dataset)
    print(f"\n✅ {dataset} 评估结果:", results)

    # 补充结果信息，和成功代码一致
    results['train_time'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results['num_classes'] = len(label_encoder.classes_)
    results['classes'] = label_encoder.classes_.tolist()
    results['dataset'] = dataset

    # 保存评估结果到JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    print(f"✅ 评估结果已保存到: {output_file}")

    # 保存最终模型、tokenizer
    tokenizer.save_pretrained(output_dir)
    model.save_pretrained(output_dir)
    print(f"✅ Tokenizer已保存到: {output_dir}")
    print(f"✅ 最终RoBERTa模型已保存到: {output_dir}")

    # ✅新增：保存标签编码器，和成功代码功能一致
    joblib.dump(label_encoder, os.path.join(output_dir, 'label_encoder.pkl'))
    print(f"✅ 标签编码器已保存到: {os.path.join(output_dir, 'label_encoder.pkl')}")

# ========== 主函数 【完全对齐成功代码的批量运行逻辑】 ==========
if __name__ == "__main__":
    # 按需修改数据集列表，默认只跑webMedQA
    datasets = ['webMedQA']
    for ds in datasets:
        print("\n" + "="*80)
        print(f"开始处理数据集：{ds}")
        print("="*80)
        try:
            run_train(ds)
            print(f"\n🎉 {ds} 训练完成！\n")
        except Exception as e:
            print(f"\n❌ {ds} 训练失败: {str(e)}\n")
            continue
    
    print("🎉 所有数据集训练完成！")
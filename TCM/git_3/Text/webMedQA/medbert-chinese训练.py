# import torch
# from transformers import (
#     AutoTokenizer, AutoModelForSequenceClassification,
#     Trainer, TrainingArguments
# )
# from datasets import Dataset
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, f1_score
# import json
# import pandas as pd
# import numpy as np
# from datetime import datetime
# import os

# # 设备设置
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")

# # 新增评估指标函数（提升模型评估的全面性）
# def compute_metrics(eval_pred):
#     """计算分类任务的准确率、加权F1、宏平均F1"""
#     logits, labels = eval_pred
#     predictions = np.argmax(logits, axis=-1)
#     return {
#         "accuracy": accuracy_score(labels, predictions),
#         "f1_weighted": f1_score(labels, predictions, average="weighted"),
#         "f1_macro": f1_score(labels, predictions, average="macro")
#     }

# def run_train(dataset):
#     # 1. 规范路径设置（统一路径风格，避免拼接错误）
#     base_output_dir = '个性化分类任务/结果/MedBERT'
#     checkpoint_dir = f'./checkpoint-{dataset}-MedBERT'
#     output_file = os.path.join(base_output_dir, f"{dataset}.json")
    
#     # 确保输出目录存在
#     os.makedirs(base_output_dir, exist_ok=True)

#     # 2. 加载数据集（JSON格式）
#     train_file = os.path.join('个性化分类任务/数据集', dataset, 'train_data_cleaned.json')
#     test_file = os.path.join('个性化分类任务/数据集', dataset, 'test_data_cleaned.json')

#     # 异常处理：检查文件是否存在
#     for file_path in [train_file, test_file]:
#         if not os.path.exists(file_path):
#             raise FileNotFoundError(f"数据集文件不存在: {file_path}")

#     with open(train_file, 'r', encoding='utf-8') as f:
#         train_data = json.load(f)

#     with open(test_file, 'r', encoding='utf-8') as f:
#         test_data = json.load(f)

#     # 3. 数据预处理
#     # 将JSON数据转为DataFrame
#     train_df = pd.DataFrame(train_data)
#     test_df = pd.DataFrame(test_data)

#     # 合并 Q 和 A（处理空值，避免拼接错误）
#     def merge_text(row):
#         title = row.get('ques_title', '') or ''
#         content = row.get('ques_content', '') or ''
#         ans = row.get('ans_contents', [])
#         ans_str = ans[0] if isinstance(ans, list) and len(ans) > 0 else ''
#         return f"{title} {content} {ans_str}".strip()
    
#     train_df['text'] = train_df.apply(merge_text, axis=1)
#     test_df['text'] = test_df.apply(merge_text, axis=1)

#     # 编码科室信息 C（处理空类别）
#     label_encoder = LabelEncoder()
#     # 提取类别并处理空值
#     train_categories = train_df['categories'].apply(lambda x: x[0] if isinstance(x, list) and len(x) > 0 else '未知')
#     test_categories = test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) and len(x) > 0 else '未知')
    
#     train_df['label'] = label_encoder.fit_transform(train_categories)
#     test_df['label'] = label_encoder.transform(test_categories)  # 使用训练集中的标签编码

#     # 打印数据集信息（调试用）
#     print(f"\n===== 数据集 {dataset} 信息 =====")
#     print(f"类别列表: {label_encoder.classes_}")
#     print(f"训练集数量: {len(train_df)}, 测试集数量: {len(test_df)}")
#     print(f"类别数: {len(label_encoder.classes_)}")

#     # 转换为datasets格式
#     train_dataset = Dataset.from_pandas(train_df[['text', 'label']])
#     test_dataset = Dataset.from_pandas(test_df[['text', 'label']])

#     # 4. 加载MedBERT模型和Tokenizer
#     # 方式1：从Hugging Face仓库加载（推荐）
#     # tokenizer = AutoTokenizer.from_pretrained("NCBI-Hackathons/MedBERT-base-Chinese")
#     # model = AutoModelForSequenceClassification.from_pretrained(
#     #     "NCBI-Hackathons/MedBERT-base-Chinese",
#     #     num_labels=len(label_encoder.classes_)
#     # )

#     # 方式2：从本地路径加载（如果已下载模型到本地）
#     # 请将下面的路径替换为你本地MedBERT模型的实际路径
#     medbert_model_path = '个性化分类任务/模型/medbert-base-chinese'
#     tokenizer = AutoTokenizer.from_pretrained(medbert_model_path)
#     model = AutoModelForSequenceClassification.from_pretrained(
#         medbert_model_path,
#         num_labels=len(label_encoder.classes_),
#         ignore_mismatched_sizes=True  # 忽略分类头权重不匹配的警告
#     )

#     # 设置模型pad_token（MedBERT默认有pad_token，保险起见显式设置）
#     if tokenizer.pad_token is None:
#         tokenizer.pad_token = tokenizer.eos_token
#         model.config.pad_token_id = tokenizer.pad_token_id

#     model.to(device)  # 将模型移到指定设备

#     # 5. 数据预处理函数
#     def preprocess_function(examples):
#         return tokenizer(
#             examples['text'],
#             padding="max_length",
#             truncation=True,
#             max_length=512,
#             return_attention_mask=True  # 显式返回attention_mask
#         )

#     # 对训练集和测试集进行tokenize（设置batch_size提升效率）
#     train_dataset = train_dataset.map(preprocess_function, batched=True, batch_size=32)
#     test_dataset = test_dataset.map(preprocess_function, batched=True, batch_size=32)

#     # 设置数据格式
#     train_dataset.set_format(
#         type='torch',
#         columns=['input_ids', 'attention_mask', 'label']
#     )
#     test_dataset.set_format(
#         type='torch',
#         columns=['input_ids', 'attention_mask', 'label']
#     )

#     # 6. 定义训练参数（适配MedBERT特性）
#     training_args = TrainingArguments(
#         output_dir=checkpoint_dir,          # 模型 checkpoint 保存目录
#         num_train_epochs=3,                 # 训练周期数
#         per_device_train_batch_size=8,      # 每个设备的训练批次大小（MedBERT显存占用适中）
#         per_device_eval_batch_size=16,      # 每个设备的评估批次大小
#         warmup_steps=500,                   # 预热步数
#         weight_decay=0.01,                  # 权重衰减（防止过拟合）
#         logging_dir='./logs/MedBERT',       # 日志目录（按模型分类）
#         logging_steps=10,
#         evaluation_strategy="epoch",        # 每个epoch结束后评估
#         save_strategy="epoch",              # 每个epoch结束后保存模型
#         save_total_limit=3,                 # 最多保存3个checkpoint（避免占满磁盘）
#         load_best_model_at_end=True,        # 训练结束后加载最优模型
#         metric_for_best_model="f1_weighted",# 以加权F1作为最优模型判断标准
#         fp16=True if torch.cuda.is_available() else False,  # GPU环境下开启混合精度训练
#         remove_unused_columns=False,        # 保留所有列，避免数据丢失
#         report_to="none"                    # 不使用wandb等日志工具（简化训练）
#     )

#     # 7. 使用Trainer进行训练
#     trainer = Trainer(
#         model=model,
#         args=training_args,
#         train_dataset=train_dataset,
#         eval_dataset=test_dataset,
#         tokenizer=tokenizer,
#         compute_metrics=compute_metrics     # 加入自定义评估指标
#     )

#     # 8. 训练模型
#     print(f"\n🚀 开始训练 {dataset} 数据集的MedBERT模型...")
#     trainer.train()

#     # 9. 在测试集上评估模型并保存结果
#     results = trainer.evaluate(test_dataset)
#     print(f"\n✅ {dataset} 评估结果:", results)

#     # 补充结果信息
#     results['train_time'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#     results['num_classes'] = len(label_encoder.classes_)
#     results['classes'] = label_encoder.classes_.tolist()
#     results['dataset'] = dataset

#     # 保存评估结果到JSON文件
#     with open(output_file, 'w', encoding='utf-8') as f:
#         json.dump(results, f, ensure_ascii=False, indent=4)
#     print(f"✅ 评估结果已保存到: {output_file}")

#     # 保存最终模型和tokenizer到结果目录
#     final_model_dir = os.path.join(base_output_dir, f"final_model_{dataset}")
#     os.makedirs(final_model_dir, exist_ok=True)
#     model.save_pretrained(final_model_dir)
#     tokenizer.save_pretrained(final_model_dir)
#     print(f"✅ 最终模型已保存到: {final_model_dir}")

# # 批量训练多个数据集
# if __name__ == "__main__":
#     datasets = ['山大数据集', 'CMDD', 'Huatuo-26M', 'webMedQA']
#     for ds in datasets:
#         try:
#             run_train(ds)
#             print(f"\n==================== {ds} 训练完成 ====================\n")
#         except Exception as e:
#             print(f"\n❌ {ds} 训练失败: {str(e)}")
#             continue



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
    # ========== 核心对齐：规范输出路径（完全复刻成功代码的路径风格） ==========
    output_dir = f'/home/zhangxiaohan/Text/webMedQA/zhangxiaohan/results/MedBERT-chinese/{dataset}'
    output_file = os.path.join(output_dir, f"{dataset}.json")
    
    # 确保输出目录存在（不存在则创建）
    os.makedirs(output_dir, exist_ok=True)

    # ========== 数据集路径适配（完全复刻成功代码的路径逻辑） ==========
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

    # ========== 合并文本字段（完全复刻成功代码的合并逻辑，无多余空值判断） ==========
    train_df['text'] = train_df['ques_title'] + " " + train_df['ques_content'] + " " + train_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['text'] = test_df['ques_title'] + " " + test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # ========== 标签编码（完全复刻成功代码逻辑，一致的类别提取方式） ==========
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

    # ========== 核心修改1：加载指定路径的MedBERT模型和Tokenizer ==========
    medbert_model_path = '/home/sharing/disk1/CM/medbert-base-chinese'
    tokenizer = AutoTokenizer.from_pretrained(medbert_model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        medbert_model_path,
        num_labels=len(label_encoder.classes_),
        ignore_mismatched_sizes=True  # 完全对齐成功代码，忽略分类头权重不匹配警告
    )

    # pad_token兜底设置（MedBERT原生有pad_token，保险起见保留）
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id

    model.to(device)  # 将模型移到指定设备

    # ========== 数据预处理函数（完全复刻成功代码逻辑） ==========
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

    # 设置数据格式（完全复刻成功代码逻辑）
    train_dataset.set_format(
        type='torch',
        columns=['input_ids', 'attention_mask', 'label']
    )
    test_dataset.set_format(
        type='torch',
        columns=['input_ids', 'attention_mask', 'label']
    )

    # ========== 核心对齐：训练参数 【完全复刻成功代码的参数，一字未改】 ==========
    training_args = TrainingArguments(
        output_dir=output_dir,          # 输出目录（最终模型会保存在这里）
        num_train_epochs=3,             # 训练周期数（保持一致）
        per_device_train_batch_size=4,  # 对齐成功代码，显存适配
        per_device_eval_batch_size=8,   # 对齐成功代码，显存适配
        warmup_steps=500,               # 预热步数（保持一致）
        weight_decay=0.01,              # 权重衰减（保持一致）
        logging_dir=os.path.join(output_dir, 'logs'),  # 日志目录规范到数据集目录下
        logging_steps=10,
        evaluation_strategy="epoch",    # 每个周期评估一次
        save_strategy="no",             # 核心：完全不保存checkpoint（解决原代码核心冲突）
        save_total_limit=None,          # 配合关闭checkpoint保存
        # 完全删除 load_best_model_at_end=True —— 解决原代码的核心冲突问题
    )

    # ========== 使用Trainer进行训练（逻辑一致，保留自定义评估指标） ==========
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics     # 保留优质的多指标评估
    )

    # 训练模型
    print(f"\n🚀 开始训练 {dataset} 数据集的MedBERT模型...")
    trainer.train()

    # 在测试集上评估模型并保存结果
    results = trainer.evaluate(test_dataset)
    print(f"\n✅ {dataset} 评估结果:", results)

    # ========== 核心对齐：保存结构化的评估结果（完全复刻成功代码） ==========
    results['train_time'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results['num_classes'] = len(label_encoder.classes_)
    results['classes'] = label_encoder.classes_.tolist()
    results['dataset'] = dataset

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    print(f"✅ 评估结果已保存到: {output_file}")

    # ========== 核心对齐：手动保存tokenizer + 最终模型 【完全复刻成功代码】 ==========
    tokenizer.save_pretrained(output_dir)
    print(f"✅ Tokenizer已保存到: {output_dir}")
    
    model.save_pretrained(output_dir)
    print(f"✅ 最终模型已手动保存到: {output_dir}")

    # ========== 新增：保存标签编码器（复刻成功代码的额外功能） ==========
    joblib.dump(label_encoder, os.path.join(output_dir, 'label_encoder.pkl'))
    print(f"✅ 标签编码器已保存到: {os.path.join(output_dir, 'label_encoder.pkl')}")

# ========== 批量训练数据集（完全复刻成功代码逻辑，默认只跑webMedQA） ==========
if __name__ == "__main__":
    # 按需注释/取消注释数据集
    datasets = ['webMedQA']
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
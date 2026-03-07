import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from sklearn.preprocessing import LabelEncoder
# ========== 新增：补齐成功代码里的评估指标依赖包 ==========
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import json
import pandas as pd
from datetime import datetime
import os
import joblib  

# 设备设置 完全不变
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ========== 核心补齐：完全复刻成功代码的优质评估指标函数（准确率+加权F1+宏平均F1） ==========
def compute_metrics(eval_pred):
    """计算分类任务的准确率、加权F1、宏平均F1，评估更全面"""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_weighted": f1_score(labels, predictions, average="weighted"),
        "f1_macro": f1_score(labels, predictions, average="macro")
    }

def run_train(dataset):
    # ========== 1. 输出路径 - 对标可用代码，修改为 bert-base 独立路径，避免和mc-bert混叠，规范路径命名 ==========
    output_dir = f'/home/zhangxiaohan/Text/MedDialogue/result/bert-base/{dataset}'
    output_file = os.path.join(output_dir, f"{dataset}.json")
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # ========== 2. 数据集路径 + 文件存在性校验 - 完全不变 ==========
    train_file = f'/home/zhangxiaohan/Text/Datasets/MedDialogue/train_data_cleaned.json'
    test_file = f'/home/zhangxiaohan/Text/Datasets/MedDialogue/test_data_cleaned.json'

    # 检查数据集文件是否存在，防止路径错误崩溃
    if not os.path.exists(train_file) or not os.path.exists(test_file):
        print(f"❌ 数据集文件不存在：{train_file} 或 {test_file}")
        return

    with open(train_file, 'r', encoding='utf-8') as f:
        train_data = json.load(f)

    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    # ========== 3. 数据预处理逻辑 - 完全不变 ==========
    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)

    # 合并 Q 和 A 文本，逻辑完全一致
    train_df['text'] = train_df['ques_title'] + " " + train_df['ques_content'] + " " + train_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['text'] = test_df['ques_title'] + " " + test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # 编码科室标签，全局统一逻辑
    label_encoder = LabelEncoder()
    train_df['label'] = label_encoder.fit_transform(train_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else ''))
    test_df['label'] = label_encoder.transform(test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else ''))

    # ========== 新增：复刻成功代码的数据集信息打印，方便查看训练信息 ==========
    print("Classes:", label_encoder.classes_)
    print(f"\n===== 数据集 {dataset} 信息 =====")
    print(f"训练集数量: {len(train_df)}, 测试集数量: {len(test_df)}")
    print(f"类别数: {len(label_encoder.classes_)}")

    # 转换为huggingface datasets格式
    train_dataset = Dataset.from_pandas(train_df[['text', 'label']])
    test_dataset = Dataset.from_pandas(test_df[['text', 'label']])

    # ========== 4. 加载 bert-base tokenizer ==========
    bert_model_path = '/home/sharing/disk1/CM/bert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(bert_model_path)

    # ========== 核心新增：BERT必加！pad_token兜底配置（和mc-bert一致的关键适配逻辑，防止报错） ==========
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.cls_token
        model.config.pad_token_id = tokenizer.pad_token_id
        model.resize_token_embeddings(len(tokenizer)) # 适配tokenizer的词表大小

    # 数据预处理函数 完全不变，BERT原生适配
    def preprocess_function(examples):
        return tokenizer(examples['text'], padding="max_length", truncation=True, max_length=512)

    # 批量tokenize
    train_dataset = train_dataset.map(preprocess_function, batched=True)
    test_dataset = test_dataset.map(preprocess_function, batched=True)

    # 设置tensor格式 完全不变
    train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
    test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

    # ========== 5. 加载 bert-base 分类模型 ==========
    model = AutoModelForSequenceClassification.from_pretrained(
        bert_model_path, 
        num_labels=len(label_encoder.classes_),
        ignore_mismatched_sizes=True  # 保留，忽略分类头权重不匹配警告
    )
    model.to(device)  # 模型移至指定设备

    # ========== 6. 训练参数 - ✅ 一字未改！完全复用你的最优稳定参数，无任何冲突 ==========
    training_args = TrainingArguments(
        output_dir=output_dir,          
        num_train_epochs=3,             
        per_device_train_batch_size=4,  # 对齐可用代码，显存友好，避免OOM
        per_device_eval_batch_size=8,   # 对齐可用代码
        warmup_steps=500,               
        weight_decay=0.01,              
        logging_dir=os.path.join(output_dir, 'logs'),
        logging_steps=10,
        evaluation_strategy="epoch",    
        save_strategy="no",             # 核心：不保存checkpoint，无冲突最稳定
        save_total_limit=None,          
    )

    # ========== 7. Trainer训练器 - 核心修改：补齐compute_metrics评估指标 + 完全复刻成功代码逻辑 ==========
    trainer = Trainer(
        model=model,                         
        args=training_args,                  
        train_dataset=train_dataset,         
        eval_dataset=test_dataset,           
        tokenizer=tokenizer,
        compute_metrics=compute_metrics      # 新增：加入多维度评估指标，和mc-bert一致
    )

    # ========== 新增：复刻成功代码的训练日志打印 ==========
    print(f"\n🚀 开始训练 {dataset} 数据集的bert-base模型...")
    # 训练模型
    trainer.train()

    # 测试集评估
    results = trainer.evaluate(test_dataset)
    print(f"\n✅ {dataset} 评估结果:", results)

    # ========== 8. 评估结果保存 - 核心修改：补齐dataset字段，和mc-bert的json结果格式完全一致 ==========
    results['train_time'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results['num_classes'] = len(label_encoder.classes_)
    results['classes'] = label_encoder.classes_.tolist()
    results['dataset'] = dataset  # 新增：补齐数据集名称字段，结构化统一

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    print(f"✅ 评估结果已保存到: {output_file}")

    # ========== 9. 完整保存 模型+Tokenizer+标签编码器 ==========
    tokenizer.save_pretrained(output_dir)
    print(f"✅ Tokenizer已保存到: {output_dir}")

    model.save_pretrained(output_dir)
    print(f"✅ 最终模型已手动保存到: {output_dir}")

    joblib.dump(label_encoder, os.path.join(output_dir, 'label_encoder.pkl'))
    print(f"✅ 标签编码器已保存到: {os.path.join(output_dir, 'label_encoder.pkl')}")


# ========== 批量训练主函数 - 新增异常捕获逻辑（和你的mc-bert成功代码完全一致，防止单数据集报错中断） ==========
if __name__ == "__main__":
    datasets = ['MedDialogue']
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
import torch
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from sklearn.preprocessing import LabelEncoder
import json
import pandas as pd
from datetime import datetime
import os
import joblib
import numpy as np  # ✅ 必加：修复dtype报错核心依赖

# 设备设置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ✅ 【核心修复1】6个科室类别，必须转为numpy数组，解决dtype报错
TRAIN_ALL_CLASSES = np.array(['儿科', '妇产科', '男科', '内科', '外科', '肿瘤科'])

def run_train(dataset):
    # ========== 路径配置 ==========
    output_dir = '/home/zhangxiaohan/Text/MedDialogue/result/BioBERT'
    output_file = os.path.join(output_dir, f"{dataset}.json")
    os.makedirs(output_dir, exist_ok=True)

    # 加载数据集
    train_file = '/home/zhangxiaohan/Text/Datasets/MedDialogue/train_data_cleaned.json'
    test_file = '/home/zhangxiaohan/Text/Datasets/MedDialogue/test_data_cleaned.json'

    with open(train_file, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)

    # 文本拼接 Q标题+Q内容+A内容
    train_df['text'] = train_df['ques_title'] + " " + train_df['ques_content'] + " " + train_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['text'] = test_df['ques_title'] + " " + test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # ✅ 【核心修复2 - 重中之重】正确设置LabelEncoder类别，解决AttributeError
    label_encoder = LabelEncoder()
    # 关键：赋值的是numpy数组，不是python list，带dtype属性，完美适配sklearn底层
    label_encoder.classes_ = TRAIN_ALL_CLASSES
    
    # 提取标签文本+过滤异常标签
    train_df['label_text'] = train_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['label_text'] = test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else '')
    # 异常标签填充为内科，防止transform报错
    train_df['label_text'] = train_df['label_text'].apply(lambda x: x if x in TRAIN_ALL_CLASSES else '内科')
    test_df['label_text'] = test_df['label_text'].apply(lambda x: x if x in TRAIN_ALL_CLASSES else '内科')

    # ✅ 现在transform执行无任何报错
    train_df['label'] = label_encoder.transform(train_df['label_text'])
    test_df['label'] = label_encoder.transform(test_df['label_text'])

    # 打印类别确认
    print("✅ 训练类别列表(共6类)：", label_encoder.classes_)
    print("✅ 类别数量：", len(label_encoder.classes_))

    # 转换为datasets格式
    train_dataset = Dataset.from_pandas(train_df[['text', 'label']])
    test_dataset = Dataset.from_pandas(test_df[['text', 'label']])

    # 加载BioBERT模型和分词器
    biobert_model_path = '/home/sharing/disk1/CM/biobert-v1.1'
    tokenizer = BertTokenizer.from_pretrained(biobert_model_path)

    # 数据预处理函数
    def preprocess_function(examples):
        return tokenizer(examples['text'], padding="max_length", truncation=True, max_length=512)

    train_dataset = train_dataset.map(preprocess_function, batched=True)
    test_dataset = test_dataset.map(preprocess_function, batched=True)

    # 设置tensor格式
    train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
    test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

    # 加载分类模型
    model = BertForSequenceClassification.from_pretrained(
        biobert_model_path, 
        num_labels=len(label_encoder.classes_),
        ignore_mismatched_sizes=True
    )
    model.to(device)

    # 训练参数（无冲突、最优配置）
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir=os.path.join(output_dir, 'logs'),
        logging_steps=10,
        evaluation_strategy="epoch",
        save_strategy="no",
        save_total_limit=None,
        metric_for_best_model=None,
        load_best_model_at_end=False,
        fp16=True if torch.cuda.is_available() else False,
    )

    # 初始化训练器
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=tokenizer,
    )

    # 训练+评估
    print("✅ 开始训练BioBERT 6分类模型...")
    trainer.train()
    results = trainer.evaluate(test_dataset)
    print("\n✅ 评估结果:", results)

    # 保存评估结果
    results['train_time'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results['num_classes'] = len(label_encoder.classes_)
    results['classes'] = label_encoder.classes_.tolist()
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    # 保存编码器+分词器+模型
    le_save_path = os.path.join(output_dir, "label_encoder.joblib")
    joblib.dump(label_encoder, le_save_path)
    tokenizer.save_pretrained(output_dir)
    model.save_pretrained(output_dir)

    print(f"✅ LabelEncoder已保存到: {le_save_path}")
    print(f"✅ Tokenizer已保存到: {output_dir}")
    print(f"✅ BioBERT 6分类模型已手动保存到: {output_dir}")
    print(f"\n🎉 训练完成！训练的6个类别为: {TRAIN_ALL_CLASSES.tolist()}")

# 执行训练
dataset = 'MedDialogue'
run_train(dataset)
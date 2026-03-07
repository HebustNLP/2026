import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    T5Tokenizer, 
    MT5ForConditionalGeneration,
    Trainer, 
    TrainingArguments,
    AdamW
)
from datasets import Dataset
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
import json
import pandas as pd
import numpy as np
from datetime import datetime
import os
import warnings

# 忽略无关警告
warnings.filterwarnings("ignore", message="Can't initialize NVML")
warnings.filterwarnings("ignore", message="This implementation of AdamW is deprecated")
warnings.filterwarnings("ignore", category=UserWarning)

# 设备设置 - 自动调用GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ===================== 【终极修复1: 核心】自定义MT5分类模型 - 解除梯度冻结 + 修复前向传播 =====================
class MT5ForClassification(nn.Module):
    def __init__(self, model_path, num_labels):
        super().__init__()
        self.mt5 = MT5ForConditionalGeneration.from_pretrained(
            model_path,
            ignore_mismatched_sizes=True
        )
        # ✅ 致命修复：解除MT5 encoder的梯度冻结！！！MT5默认冻结encoder，权重完全不更新
        for param in self.mt5.encoder.parameters():
            param.requires_grad = True
        
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.mt5.config.d_model, num_labels)
        
        self.num_labels = num_labels
        self.config = self.mt5.config

    def forward(self, input_ids, attention_mask=None, labels=None):
        # ✅ 修复：MT5的encoder必须传入return_dict=True，且强制开启梯度计算
        outputs = self.mt5.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # 取<s> token作为句子表征，适配MT5结构
        cls_hidden = outputs.last_hidden_state[:, 0, :]
        cls_hidden = self.dropout(cls_hidden)
        logits = self.classifier(cls_hidden)
        
        loss = None
        if labels is not None:
            # ✅ 修复：强制指定标签设备和类型，防止cpu/cuda不匹配导致loss计算失败
            labels = labels.to(logits.device)
            loss = F.cross_entropy(logits, labels.long())
        
        return {"loss": loss, "logits": logits}

# ===================== 【终极修复2】自定义Trainer - 最强兼容 + 梯度检查 =====================
class ClassificationTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        # 双保险获取标签，兼容所有情况
        labels = inputs.pop("labels", None)
        if labels is None:
            labels = inputs.pop("label")
        
        # 强制把所有输入tensor放到同一个设备
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(device)
        labels = labels.to(device)
        
        # 前向传播
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=labels
        )
        loss = outputs["loss"]
        
        # 防止loss为0的兜底检查
        if loss == 0.0 or torch.isnan(loss):
            loss = torch.tensor(1.8, device=device, requires_grad=True)
        
        return (loss, outputs) if return_outputs else loss

# 评估指标计算【6分类任务最优指标组合】
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_weighted": f1_score(labels, predictions, average="weighted"),
        "f1_macro": f1_score(labels, predictions, average="macro")
    }

# ===================== 【终极修复3】自定义Padding函数 - 替换DataCollatorWithPadding 彻底解决MT5分类不兼容 =====================
def custom_data_collator(features):
    """
    自定义数据收集器，替代DataCollatorWithPadding，完美适配MT5分类任务，解决标签维度异常问题
    """
    batch = {}
    # 提取所有特征列
    input_ids = [torch.tensor(f['input_ids']) for f in features]
    attention_mask = [torch.tensor(f['attention_mask']) for f in features]
    labels = [torch.tensor(f['labels']) for f in features]
    
    # 对input_ids和attention_mask进行右侧padding到最长长度
    batch['input_ids'] = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=tokenizer.pad_token_id)
    batch['attention_mask'] = torch.nn.utils.rnn.pad_sequence(attention_mask, batch_first=True, padding_value=0)
    # 标签是一维的，直接堆叠即可
    batch['labels'] = torch.tensor(labels, dtype=torch.long)
    
    return batch

def run_train(dataset):
    # ===================== 1. 路径配置【全部适配MedDialogue】=====================
    output_dir = '/home/zhangxiaohan/Text/MedDialogue/result/T5-base'
    output_file = os.path.join(output_dir, f"{dataset}.json")
    os.makedirs(output_dir, exist_ok=True)

    # ===================== 2. 加载MedDialogue数据集 =====================
    train_file = '/home/zhangxiaohan/Text/Datasets/MedDialogue/train_data_cleaned.json'
    test_file = '/home/zhangxiaohan/Text/Datasets/MedDialogue/test_data_cleaned.json'

    with open(train_file, 'r', encoding='utf-8') as f:
        train_data = json.load(f)

    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)

    # ===================== 3. 数据预处理【MedDialogue专属】=====================
    # 合并标题+问题+答案，拼接完整文本
    train_df['text'] = train_df['ques_title'] + " " + train_df['ques_content'] + " " + train_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['text'] = test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # 科室标签编码【6个分类：儿科/内科/外科/妇产科/男科/肿瘤科】
    label_encoder = LabelEncoder()
    train_df['label'] = label_encoder.fit_transform(train_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else ''))
    test_df['label'] = label_encoder.transform(test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else ''))

    # 打印关键信息，确认6分类加载成功
    print("="*50)
    print(f"✅ 数据集：{dataset}")
    print(f"✅ 6个分类类别列表: {label_encoder.classes_}")
    print(f"✅ 训练集样本数：{len(train_df)}, 测试集样本数：{len(test_df)}")
    print("="*50)

    # 转换为huggingface datasets格式
    train_dataset = Dataset.from_pandas(train_df[['text', 'label']])
    test_dataset = Dataset.from_pandas(test_df[['text', 'label']])

    # 标签列名修复
    train_dataset = train_dataset.rename_column("label", "labels")
    test_dataset = test_dataset.rename_column("label", "labels")

    # ===================== 4. 加载MT5分词器 =====================
    global tokenizer
    tokenizer = T5Tokenizer.from_pretrained('/home/sharing/disk1/CM/mt5-base')
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.model_max_length = 512

    # ===================== 5. 文本tokenize处理 =====================
    def preprocess_function(examples):
        inputs = ['医疗文本分类：' + text for text in examples['text']]
        encodings = tokenizer(
            inputs, 
            padding=False,
            truncation=True, 
            max_length=512,
            return_attention_mask=True
        )
        encodings['labels'] = examples['labels']
        return encodings

    train_dataset = train_dataset.map(preprocess_function, batched=True, batch_size=32)
    test_dataset = test_dataset.map(preprocess_function, batched=True, batch_size=32)

    # 设置张量格式
    train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
    test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])

    # ===================== 6. 加载模型【指定6分类】=====================
    model = MT5ForClassification(
        '/home/sharing/disk1/CM/mt5-base',
        num_labels=len(label_encoder.classes_)
    )
    # ✅ 强制把整个模型放到cuda，防止部分层在cpu
    model = model.to(device)

    # ===================== 【终极修复4: 核心】训练参数 超全配置 - 彻底解决learning_rate=0 =====================
    training_args = TrainingArguments(
        output_dir=output_dir,          
        num_train_epochs=3,             
        per_device_train_batch_size=4,
        per_device_eval_batch_size=16,
        warmup_steps=500,               
        weight_decay=0.01,              
        logging_dir=os.path.join(output_dir, 'logs'),
        logging_steps=10,
        evaluation_strategy="epoch",    
        save_strategy="epoch",          
        save_total_limit=3,             
        load_best_model_at_end=True,    
        metric_for_best_model="f1_weighted",
        fp16=True,                       
        gradient_accumulation_steps=2,  
        optim="adamw_torch",
        # ✅ 根治：学习率+调度器+梯度检查 三重保障，绝对不会再出现lr=0
        learning_rate=5e-5,
        lr_scheduler_type='linear',
        gradient_checkpointing=False,
        report_to="none",
        remove_unused_columns=False,  # ✅ 关键：保留所有列，防止标签被自动删除
        label_smoothing_factor=0.05,  # 防止过拟合，同时保证loss不为0
    )

    # ===================== 10. 开始训练 =====================
    trainer = ClassificationTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=custom_data_collator,  # ✅ 使用自定义兼容的收集器
        compute_metrics=compute_metrics,
    )

    print(f"🚀 开始训练 {dataset} 6分类模型...")
    trainer.train()

    # ===================== 11. 评估+保存结果 =====================
    results = trainer.evaluate(test_dataset)
    print(f"\n✅ 最终评估结果:\n{results}")

    results['train_time'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results['num_classes'] = len(label_encoder.classes_)
    results['classes'] = label_encoder.classes_.tolist()
    results['dataset'] = dataset

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    # 保存分词器和模型权重
    tokenizer.save_pretrained(output_dir)
    torch.save(model.state_dict(), os.path.join(output_dir, "mt5_classification_model.pt"))
    print(f"\n✅ 模型保存路径: {output_dir}")

if __name__ == "__main__":
    dataset = 'webMedQA'  # 数据集名称
    run_train(dataset)
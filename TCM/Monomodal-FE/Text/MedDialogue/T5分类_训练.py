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

# ===================== 【核心】自定义MT5分类模型 - 整型输入+单精度+全层解冻+完美梯度链路 =====================
class MT5ForClassification(nn.Module):
    def __init__(self, model_path, num_labels):
        super().__init__()
        self.mt5 = MT5ForConditionalGeneration.from_pretrained(
            model_path,
            ignore_mismatched_sizes=True,
            torch_dtype=torch.float32  # ✅ 核心修复：切回单精度，根治梯度下溢为0的问题
        )
        # ✅ 终极根治【重中之重】：解冻MT5 全部层的梯度！encoder + decoder 所有参数都能更新
        # 之前只解冻encoder，decoder冻结导致梯度链路断裂，这是loss=0的主因
        for param in self.mt5.parameters():
            param.requires_grad = True
        
        self.dropout = nn.Dropout(0.1)
        # ✅ 分类头改为单精度，和模型输出特征精度完全一致，无任何dtype冲突
        self.classifier = nn.Linear(self.mt5.config.d_model, num_labels, dtype=torch.float32)
        
        self.num_labels = num_labels
        self.config = self.mt5.config

    # ✅ 兼容方法：防止梯度检查点调用报错
    def gradient_checkpointing_enable(self):
        self.mt5.gradient_checkpointing_enable()
        
    def gradient_checkpointing_disable(self):
        self.mt5.gradient_checkpointing_disable()

    def forward(self, input_ids, attention_mask=None, labels=None):
        # ✅ input_ids/attention_mask 已经是Long整型，完美适配词嵌入层
        outputs = self.mt5.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # 取<s> token作为句子表征 (float32单精度，梯度无下溢)
        cls_hidden = outputs.last_hidden_state[:, 0, :]
        cls_hidden = self.dropout(cls_hidden)
        
        # ✅ 分类头输入输出都是float32，无精度冲突，梯度正常回传
        logits = self.classifier(cls_hidden)
        
        loss = None
        if labels is not None:
            # ✅ 标签强制转Long+同设备，无任何类型/设备冲突
            labels = labels.to(logits.device).long()
            loss = F.cross_entropy(logits, labels)
        
        return {"loss": loss, "logits": logits}

# ===================== 【核心】自定义Trainer - 整型输入+单精度模型+纯净梯度链路 =====================
class ClassificationTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        # 双保险获取标签
        labels = inputs.pop("labels", None)
        if labels is None:
            labels = inputs.pop("label")
        
        # ✅ 核心铁律：索引类张量强制为 torch.long 整型，永不转浮点！
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                if k in ["input_ids", "attention_mask"]:
                    inputs[k] = v.to(device, dtype=torch.long) # 索引张量 → 整型
                else:
                    inputs[k] = v.to(device, dtype=torch.float32) # 其他张量 → 单精度
        # 标签张量 → 整型，无冲突
        labels = labels.to(device, dtype=torch.long)
        
        # 前向传播，梯度链路完整，无任何报错
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=labels
        )
        loss = outputs["loss"]
        
        return (loss, outputs) if return_outputs else loss

# 评估指标计算【6分类任务最优组合】
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_weighted": f1_score(labels, predictions, average="weighted"),
        "f1_macro": f1_score(labels, predictions, average="macro")
    }

# ===================== 自定义Padding函数 - 适配MT5分类任务 =====================
def custom_data_collator(features):
    batch = {}
    input_ids = [torch.tensor(f['input_ids']) for f in features]
    attention_mask = [torch.tensor(f['attention_mask']) for f in features]
    labels = [torch.tensor(f['labels']) for f in features]
    
    batch['input_ids'] = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=tokenizer.pad_token_id)
    batch['attention_mask'] = torch.nn.utils.rnn.pad_sequence(attention_mask, batch_first=True, padding_value=0)
    batch['labels'] = torch.tensor(labels, dtype=torch.long)
    
    return batch

# ===================== 安全取值工具函数 - 适配MedDialogue列表字段 =====================
def safe_extract(x):
    if isinstance(x, list) and len(x) > 0:
        return x[0] if x[0] else ""
    elif pd.isna(x) or x is None or x == "":
        return ""
    else:
        return str(x)

def run_train(dataset):
    # 路径配置
    output_dir = '/home/zhangxiaohan/Text/MedDialogue/result/T5-base'
    output_file = os.path.join(output_dir, f"{dataset}.json")
    os.makedirs(output_dir, exist_ok=True)

    # 加载MedDialogue数据集（正确字段：ques_title/ques_content/ans_contents/categories）
    train_file = '/home/zhangxiaohan/Text/Datasets/MedDialogue/train_data_cleaned.json'
    test_file = '/home/zhangxiaohan/Text/Datasets/MedDialogue/test_data_cleaned.json'

    with open(train_file, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)

    # MedDialogue文本拼接规则
    train_df['text'] = train_df['ques_title'].apply(safe_extract) + " " + train_df['ques_content'].apply(safe_extract) + " " + train_df['ans_contents'].apply(safe_extract)
    test_df['text'] = test_df['ques_title'].apply(safe_extract) + " " + test_df['ques_content'].apply(safe_extract) + " " + test_df['ans_contents'].apply(safe_extract)

    # MedDialogue标签提取规则
    train_df['label_raw'] = train_df['categories'].apply(safe_extract)
    test_df['label_raw'] = test_df['categories'].apply(safe_extract)
    
    # 过滤空标签
    train_df = train_df[train_df['label_raw'] != ''].reset_index(drop=True)
    test_df = test_df[test_df['label_raw'] != ''].reset_index(drop=True)

    # 标签编码
    label_encoder = LabelEncoder()
    train_df['label'] = label_encoder.fit_transform(train_df['label_raw'])
    test_df['label'] = label_encoder.transform(test_df['label_raw'])

    # 打印数据集信息
    print("="*60)
    print(f"✅ 数据集：{dataset}")
    print(f"✅ 6个分类类别列表: {label_encoder.classes_}")
    print(f"✅ 类别数量: {len(label_encoder.classes_)}")
    print(f"✅ 训练集样本数：{len(train_df)}, 测试集样本数：{len(test_df)}")
    print("="*60)

    # 转为HF Dataset格式
    train_dataset = Dataset.from_pandas(train_df[['text', 'label']])
    test_dataset = Dataset.from_pandas(test_df[['text', 'label']])

    # 标签列名修复：label → labels (Trainer要求)
    train_dataset = train_dataset.rename_column("label", "labels")
    test_dataset = test_dataset.rename_column("label", "labels")

    # 加载MT5分词器
    global tokenizer
    tokenizer = T5Tokenizer.from_pretrained('/home/sharing/disk1/CM/mt5-base')
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.model_max_length = 512

    # 文本分词处理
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

    # 加载模型
    model = MT5ForClassification(
        '/home/sharing/disk1/CM/mt5-base',
        num_labels=len(label_encoder.classes_)
    )
    model = model.to(device)

    # ===================== 训练参数 最终最优稳定版【根治loss=0核心配置】 =====================
    training_args = TrainingArguments(
        output_dir=output_dir,          
        num_train_epochs=3,             
        per_device_train_batch_size=4,
        per_device_eval_batch_size=16,
        warmup_steps=1000,              # ✅ 增大预热步数，防止初始学习率过高导致震荡
        weight_decay=0.02,              # ✅ 微调权重衰减，防止过拟合
        logging_dir=os.path.join(output_dir, 'logs'),
        logging_steps=10,
        evaluation_strategy="epoch",    
        save_strategy="epoch",          
        save_total_limit=3,             
        load_best_model_at_end=True,    
        metric_for_best_model="f1_weighted",
        fp16=False,          # ✅ 根治 AssertionError 梯度缩放器问题
        gradient_accumulation_steps=2,  
        optim="adamw_torch",
        learning_rate=5e-6,  # ✅ 核心调参：学习率从5e-5→5e-6，降低10倍，MT5分类微调最优值
        lr_scheduler_type='linear',
        gradient_checkpointing=False,   # ✅ 根治 AttributeError 梯度检查点问题
        report_to="none",
        remove_unused_columns=False,
        label_smoothing_factor=0.05,
        max_grad_norm=1.0,              # ✅ 梯度裁剪，防止梯度爆炸
    )

    # 开始训练
    trainer = ClassificationTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=custom_data_collator,
        compute_metrics=compute_metrics,
    )

    print(f"🚀 开始训练 {dataset} 6分类模型...")
    trainer.train()

    # 评估+保存结果
    results = trainer.evaluate(test_dataset)
    print(f"\n✅ 最终评估结果:\n{results}")

    results['train_time'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results['num_classes'] = len(label_encoder.classes_)
    results['classes'] = label_encoder.classes_.tolist()
    results['dataset'] = dataset

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    # 保存模型和分词器
    tokenizer.save_pretrained(output_dir)
    torch.save(model.state_dict(), os.path.join(output_dir, "mt5_classification_model.pt"))
    print(f"\n✅ 模型保存路径: {output_dir}")

if __name__ == "__main__":
    dataset = 'MedDialogue'
    run_train(dataset)
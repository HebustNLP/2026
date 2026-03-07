import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pandas as pd
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import warnings
warnings.filterwarnings('ignore')

# ========== 全局配置（适配你的webMedQA数据集格式） ==========
CONFIG = {
    "train_data_path": "/home/zhangxiaohan/Text/Datasets/webMedQA/train_data_cleaned.json",
    "test_data_path": "/home/zhangxiaohan/Text/Datasets/webMedQA/test_data_cleaned.json",
    "base_model_path": "/home/sharing/disk1/CM/mc-bert",
    "finetuned_model_path": "./mc_bert_finetuned_webMedQA",
    "class_mapping": {"儿科":0, "内科":1, "外科":2, "妇产科":3},
    "train_batch_size": 25,
    "num_train_epochs": 2,
    "sample_train_num": 2000,
    "sample_test_num": 1000,
    "confusion_matrix_title": "混淆矩阵 - webMedQA（3000条测试数据）",
    "confusion_matrix_save_path": "./confusion_matrix_webMedQA.png",
    "gradient_accumulation_steps": 2,
    "max_seq_length": 256,
    "chinese_font_path": "/home/zhangxiaohan/Text/SIMKAI.TTF"
}

# ========== 1. 基础配置（保留中文显示逻辑） ==========
def setup_chinese_font():
    plt.rcParams['axes.unicode_minus'] = False
    import matplotlib.font_manager as fm
    font_path = CONFIG["chinese_font_path"]
    
    plt.rcParams['font.size'] = 12        # 全局默认
    plt.rcParams['axes.titlesize'] = 18   # 标题
    plt.rcParams['axes.labelsize'] = 16   # 轴标签
    plt.rcParams['xtick.labelsize'] = 14  # X轴刻度
    plt.rcParams['ytick.labelsize'] = 14  # Y轴刻度
    
    try:
        font_prop = fm.FontProperties(fname=font_path)
        font_name = font_prop.get_name()
        plt.rcParams['font.family'] = ['sans-serif']
        plt.rcParams['font.sans-serif'] = [font_name]
        print(f"✅ 成功加载指定字体：{font_name} ({font_path})")
        global font_prop_global
        font_prop_global = font_prop
    except Exception as e:
        print(f"⚠️  指定字体加载失败：{e}")
        import platform
        system = platform.system()
        if system == "Linux":
            plt.rcParams['font.family'] = ['WenQuanYi Micro Hei']
        elif system == "Windows":
            plt.rcParams['font.family'] = ['SimHei', 'Microsoft YaHei']
        elif system == "Darwin":
            plt.rcParams['font.family'] = ['PingFang SC', 'Heiti SC']
        else:
            plt.rcParams['font.family'] = ['SimHei', 'Arial Unicode MS']
        font_prop_global = fm.FontProperties(family=plt.rcParams['font.family'][0])
    plt.rcParams['axes.unicode_minus'] = False

# ========== 2. 样本加载（完全适配你的数据集格式） ==========
def load_full_dataset(data_path, class_mapping):
    import os
    if not os.path.exists(data_path):
        print(f"❌ 数据集文件不存在：{data_path}")
        return [], []
    
    try:
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"❌ JSON格式错误：{e}")
        return [], []
    except Exception as e:
        print(f"❌ 加载数据集失败：{e}")
        return [], []
    
    if len(data) == 0:
        print(f"❌ 数据集文件为空：{data_path}")
        return [], []
    
    df = pd.DataFrame(data)
    print(f"\n🔍 原始数据集信息：")
    print(f"   总样本数：{len(df)}")
    print(f"   所有字段：{df.columns.tolist()}")
    
    # 适配你的数据集：类别字段是`categories`（数组）
    def get_category(row):
        cate = row.get('categories', [])
        return cate[0] if isinstance(cate, list) and len(cate) > 0 else '未知'
    
    df['category'] = df.apply(get_category, axis=1)
    print(f"📊 原始类别分布：")
    print(df['category'].value_counts())
    
    # 映射标签并过滤
    df['label'] = df['category'].map(class_mapping).fillna(-1).astype(int)
    valid_df = df[df['label'] != -1]
    
    if len(valid_df) == 0:
        print(f"❌ 无匹配{class_mapping.keys()}的样本，所有样本被过滤")
        return [], []
    print(f"✅ 有效样本数（匹配类别）：{len(valid_df)}")
    
    # 适配你的数据集：文本字段是`ques_title`、`ques_content`、`ans_contents`
    def get_text(row):
        text_parts = []
        # 问题标题
        if 'ques_title' in row and row['ques_title']:
            text_parts.append(str(row['ques_title']))
        # 问题内容
        if 'ques_content' in row and row['ques_content']:
            text_parts.append(str(row['ques_content']))
        # 回答内容
        if 'ans_contents' in row and row['ans_contents']:
            ans = row['ans_contents'][0] if isinstance(row['ans_contents'], list) else row['ans_contents']
            text_parts.append(str(ans))
        return " ".join(text_parts).strip()
    
    valid_df['text'] = valid_df.apply(get_text, axis=1)
    valid_df = valid_df[valid_df['text'].str.strip() != ""]
    print(f"✅ 非空文本样本数：{len(valid_df)}")
    
    # 安全采样
    target_num = CONFIG['sample_train_num'] if 'train' in data_path else CONFIG['sample_test_num']
    if len(valid_df) <= target_num:
        final_df = valid_df
        print(f"⚠️  可用样本数({len(final_df)}) ≤ 目标采样数({target_num})，使用全部样本")
    else:
        sample_per_class = target_num // len(class_mapping)
        df_sampled = []
        for cate in class_mapping.keys():
            cate_df = valid_df[valid_df['category'] == cate]
            if len(cate_df) == 0:
                print(f"⚠️  类别【{cate}】无可用样本，跳过")
                continue
            sample_num = min(sample_per_class, len(cate_df))
            df_sampled.append(cate_df.sample(sample_num, random_state=42))
        
        final_df = pd.concat(df_sampled).reset_index(drop=True)
        remaining = target_num - len(final_df)
        if remaining > 0 and len(final_df) > 0:
            df_supplement = final_df.sample(remaining, random_state=42, replace=False)
            final_df = pd.concat([final_df, df_supplement]).reset_index(drop=True)
    
    texts = final_df['text'].tolist()
    labels = final_df['label'].values
    
    print(f"\n📈 {data_path.split('/')[-1]} 最终样本统计：")
    print(f"   采样后样本数：{len(texts)}")
    print(f"   类别分布：{final_df['category'].value_counts().to_dict()}")
    
    return texts, labels

# ========== 3. 模型微调（增加空数据校验） ==========
def finetune_full_model():
    train_texts, train_labels = load_full_dataset(
        CONFIG["train_data_path"],
        CONFIG["class_mapping"]
    )
    
    if len(train_texts) == 0 or len(train_labels) == 0:
        print(f"❌ 无有效训练数据，无法进行模型微调")
        return None, None
    
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model_path"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token else tokenizer.cls_token
    
    model = AutoModelForSequenceClassification.from_pretrained(
        CONFIG["base_model_path"],
        num_labels=len(CONFIG["class_mapping"]),
        ignore_mismatched_sizes=True
    )
    
    class MedDataset(torch.utils.data.Dataset):
        def __init__(self, texts, labels, tokenizer):
            self.tokenizer = tokenizer
            self.texts = texts
            self.labels = labels
        def __getitem__(self, idx):
            encoding = self.tokenizer(
                self.texts[idx],
                truncation=True,
                padding='max_length',
                max_length=CONFIG["max_seq_length"],
                return_tensors='pt'
            )
            return {
                'input_ids': encoding['input_ids'].flatten(),
                'attention_mask': encoding['attention_mask'].flatten(),
                'labels': torch.tensor(self.labels[idx], dtype=torch.long)
            }
        def __len__(self):
            return len(self.labels)
    
    train_dataset = MedDataset(train_texts, train_labels, tokenizer)
    
    training_args = TrainingArguments(
        output_dir=CONFIG["finetuned_model_path"],
        per_device_train_batch_size=CONFIG["train_batch_size"],
        gradient_accumulation_steps=CONFIG["gradient_accumulation_steps"],
        num_train_epochs=CONFIG["num_train_epochs"],
        logging_dir="./logs_webMedQA",
        logging_steps=20,
        learning_rate=1e-5,
        weight_decay=0.01,
        fp16=True if torch.cuda.is_available() else False,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        dataloader_pin_memory=False,
        dataloader_num_workers=2,
        max_steps=-1,
        disable_tqdm=True,
    )
    
    print("\n🚀 开始webMedQA数据集模型微调...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )
    trainer.train()
    
    model.save_pretrained(CONFIG["finetuned_model_path"])
    tokenizer.save_pretrained(CONFIG["finetuned_model_path"])
    print(f"\n✅ 模型微调完成！保存至：{CONFIG['finetuned_model_path']}")
    return model, tokenizer

# ========== 4. 测试集预测（增加空数据校验） ==========
def predict_full_testset(model, tokenizer):
    if model is None or tokenizer is None:
        print(f"❌ 模型未加载，无法进行预测")
        return np.array([]), np.array([])
    
    test_texts, y_true = load_full_dataset(
        CONFIG["test_data_path"],
        CONFIG["class_mapping"]
    )
    
    if len(test_texts) == 0 or len(y_true) == 0:
        print(f"❌ 无有效测试数据，无法进行预测")
        return np.array([]), np.array([])
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    y_pred = []
    batch_size = 16
    total_batches = len(test_texts) // batch_size + 1
    print(f"\n🔍 开始webMedQA测试集预测（共{total_batches}批次）...")
    
    with torch.no_grad():
        for i in range(0, len(test_texts), batch_size):
            batch_texts = test_texts[i:i+batch_size]
            encodings = tokenizer(
                batch_texts,
                truncation=True,
                padding='max_length',
                max_length=CONFIG["max_seq_length"],
                return_tensors='pt'
            ).to(device)
            
            outputs = model(**encodings)
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            y_pred.extend(preds)
            
            if (i//batch_size + 1) % 10 == 0:
                print(f"   已完成 {i//batch_size + 1}/{total_batches} 批次")
    
    return np.array(y_true), np.array(y_pred)

# ========== 5. 绘制混淆矩阵（增加空数据校验） ==========
def plot_full_confusion_matrix(y_true, y_pred):
    if len(y_true) == 0 or len(y_pred) == 0:
        print(f"❌ 无有效预测结果，无法绘制混淆矩阵")
        return
    
    class_names = [k for k, v in sorted(CONFIG["class_mapping"].items(), key=lambda x: x[1])]
    cm = confusion_matrix(y_true, y_pred)
    
    print(f"\n📊 webMedQA混淆矩阵统计：")
    print(f"   测试集总样本数：{cm.sum()}")
    print(f"   整体准确率：{np.trace(cm)/cm.sum():.4f}")
    
    n_classes = len(class_names)
    plt.figure(figsize=(n_classes*2.5, n_classes*2.2), dpi=150)
    
    ax = sns.heatmap(cm,
                annot=True, 
                fmt='d', 
                cmap=sns.color_palette("Blues", as_cmap=True),
                xticklabels=class_names, 
                yticklabels=class_names,
                linewidths=1.5, 
                linecolor='white', 
                cbar=True,
                cbar_kws={
                    'shrink': 0.85,
                    'pad': 0.02,
                    'orientation': 'vertical'
                },
                vmin=0,
                vmax=cm.max(),
                annot_kws={
                    'size': 18,       
                    'fontproperties': font_prop_global,
                    'color': 'black',
                    'weight': 'bold'
                }
    )
    
    cbar = ax.collections[0].colorbar
    cbar.set_label('样本数', fontproperties=font_prop_global, fontsize=16, fontweight='bold', rotation=270, labelpad=15)
    
    plt.title(CONFIG["confusion_matrix_title"], fontproperties=font_prop_global, fontsize=22, fontweight='bold', pad=20)
    plt.xlabel('预测类别', fontproperties=font_prop_global, fontsize=18, fontweight='bold', labelpad=15)
    plt.ylabel('实际类别', fontproperties=font_prop_global, fontsize=18, fontweight='bold', labelpad=15)
    plt.xticks(rotation=45, ha='right', fontproperties=font_prop_global, fontsize=16)
    plt.yticks(rotation=0, fontproperties=font_prop_global, fontsize=16)
    
    plt.tight_layout(pad=3.0)
    
    plt.savefig(
        CONFIG["confusion_matrix_save_path"],
        dpi=300,
        bbox_inches='tight',
        facecolor='white'
    )
    plt.close()
    print(f"\n✅ webMedQA混淆矩阵已保存至：{CONFIG['confusion_matrix_save_path']}")

# ========== 主执行流程 ==========
if __name__ == '__main__':
    setup_chinese_font()
    model, tokenizer = finetune_full_model()
    y_true, y_pred = predict_full_testset(model, tokenizer)
    plot_full_confusion_matrix(y_true, y_pred)
    
    if len(y_true) > 0 and len(y_pred) > 0:
        final_cm = confusion_matrix(y_true, y_pred)
        accuracy = np.trace(final_cm) / final_cm.sum()
        print("\n🎉 webMedQA数据集测试流程全部完成！")
        print(f"📌 模型路径：{CONFIG['finetuned_model_path']}")
        print(f"📌 混淆矩阵图片：{CONFIG['confusion_matrix_save_path']}")
        print(f"📌 最终测试准确率：{accuracy:.4f}")
    else:
        print("\n❌ 流程终止：无有效数据完成训练/预测")
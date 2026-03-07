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

# ========== 全局配置（3000条样本） ==========
CONFIG = {
    "train_data_path": "/home/zhangxiaohan/Text/Datasets/MedDialogue/train_data_cleaned.json",
    "test_data_path": "/home/zhangxiaohan/Text/Datasets/MedDialogue/test_data_cleaned.json",
    "base_model_path": "/home/sharing/disk1/CM/mc-bert",
    "finetuned_model_path": "./mc_bert_finetuned_test_3000",
    "class_mapping": {"儿科":0, "内科":1, "外科":2, "妇产科":3, "肿瘤科":4, "男科":5},
    "train_batch_size": 25,
    "num_train_epochs": 2,
    "sample_train_num": 2000,
    "sample_test_num": 1000,
    "confusion_matrix_title": "混淆矩阵 - MedDialogue（3000条测试数据）",
    "confusion_matrix_save_path": "./confusion_matrix_final.png",
    "gradient_accumulation_steps": 2,
    "max_seq_length": 256,
    "chinese_font_path": "/home/zhangxiaohan/Text/SIMKAI.TTF"
}

# ========== 1. 基础配置（恢复能正常显示中文的字体设置） ==========
def setup_chinese_font():
    plt.rcParams['axes.unicode_minus'] = False
    import matplotlib.font_manager as fm
    font_path = CONFIG["chinese_font_path"]
    
    # 恢复基础字体大小（避免过大导致渲染异常）
    plt.rcParams['font.size'] = 12        # 全局默认
    plt.rcParams['axes.titlesize'] = 18   # 标题
    plt.rcParams['axes.labelsize'] = 16   # 轴标签
    plt.rcParams['xtick.labelsize'] = 14  # X轴刻度
    plt.rcParams['ytick.labelsize'] = 14  # Y轴刻度
    
    try:
        # 加载字体并设置为局部使用（避免全局冲突）
        font_prop = fm.FontProperties(fname=font_path)
        font_name = font_prop.get_name()
        # 仅设置基础字体族，保留局部指定fontproperties的方式（之前能正常显示的逻辑）
        plt.rcParams['font.family'] = ['sans-serif']
        plt.rcParams['font.sans-serif'] = [font_name]
        print(f"✅ 成功加载指定字体：{font_name} ({font_path})")
        # 保存字体属性供后续使用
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
        # 生成系统默认的字体属性
        font_prop_global = fm.FontProperties(family=plt.rcParams['font.family'][0])
    plt.rcParams['axes.unicode_minus'] = False

# ========== 2. 样本加载（无修改） ==========
def load_full_dataset(data_path, class_mapping):
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    def get_category(row):
        cate = row.get('categories', [])
        return cate[0] if isinstance(cate, list) and len(cate) > 0 else '未知'
    df['category'] = df.apply(get_category, axis=1)
    df['label'] = df['category'].map(class_mapping).fillna(-1).astype(int)
    df['text'] = df['ques_title'] + " " + df['ques_content'] + " " + df['ans_contents'].apply(
        lambda x: x[0] if isinstance(x, list) and len(x)>0 else ''
    )
    df = df[df['label'] != -1]
    if 'train' in data_path and CONFIG['sample_train_num'] is not None:
        sample_per_class = CONFIG['sample_train_num'] // len(class_mapping)
        df_sampled = []
        for cate in class_mapping.keys():
            cate_df = df[df['category'] == cate]
            sample_num = min(sample_per_class, len(cate_df))
            df_sampled.append(cate_df.sample(sample_num, random_state=42))
        df = pd.concat(df_sampled).reset_index(drop=True)
        if len(df) < CONFIG['sample_train_num']:
            remaining = CONFIG['sample_train_num'] - len(df)
            df_supplement = df.sample(remaining, random_state=42)
            df = pd.concat([df, df_supplement]).reset_index(drop=True)
    elif 'test' in data_path and CONFIG['sample_test_num'] is not None:
        sample_per_class = CONFIG['sample_test_num'] // len(class_mapping)
        df_sampled = []
        for cate in class_mapping.keys():
            cate_df = df[df['category'] == cate]
            sample_num = min(sample_per_class, len(cate_df))
            df_sampled.append(cate_df.sample(sample_num, random_state=42))
        df = pd.concat(df_sampled).reset_index(drop=True)
        if len(df) < CONFIG['sample_test_num']:
            remaining = CONFIG['sample_test_num'] - len(df)
            df_supplement = df.sample(remaining, random_state=42)
            df = pd.concat([df, df_supplement]).reset_index(drop=True)
    texts = df['text'].tolist()
    labels = df['label'].values
    print(f"\n📈 {data_path.split('/')[-1]} 样本统计：")
    print(f"   采样后样本数：{len(texts)}")
    print(f"   类别分布：{df['category'].value_counts().to_dict()}")
    return texts, labels

# ========== 3. 模型微调（无修改） ==========
def finetune_full_model():
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model_path"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token else tokenizer.cls_token
    model = AutoModelForSequenceClassification.from_pretrained(
        CONFIG["base_model_path"],
        num_labels=len(CONFIG["class_mapping"]),
        ignore_mismatched_sizes=True
    )
    train_texts, train_labels = load_full_dataset(
        CONFIG["train_data_path"],
        CONFIG["class_mapping"]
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
        logging_dir="./logs_test_3000",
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
    print("\n🚀 开始3000条样本微调模型...")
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

# ========== 4. 测试集预测（无修改） ==========
def predict_full_testset(model, tokenizer):
    test_texts, y_true = load_full_dataset(
        CONFIG["test_data_path"],
        CONFIG["class_mapping"]
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    y_pred = []
    batch_size = 16
    total_batches = len(test_texts) // batch_size + 1
    print(f"\n🔍 开始1000条测试集预测（共{total_batches}批次）...")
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

# ========== 5. 绘制混淆矩阵（核心：恢复能显示中文的逻辑，适度放大字体） ==========
def plot_full_confusion_matrix(y_true, y_pred):
    class_names = [k for k, v in sorted(CONFIG["class_mapping"].items(), key=lambda x: x[1])]
    cm = confusion_matrix(y_true, y_pred)
    print(f"\n📊 3000条样本混淆矩阵统计：")
    print(f"   测试集总样本数：{cm.sum()}")
    print(f"   整体准确率：{np.trace(cm)/cm.sum():.4f}")
    
    n_classes = len(class_names)
    # 画布尺寸适中，避免过大/过小
    plt.figure(figsize=(n_classes*2.5, n_classes*2.2), dpi=150)
    
    # 绘制热力图（恢复局部指定fontproperties，之前能正常显示的方式）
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
                    'size': 18,       # 矩阵内数字（适度放大，清晰但不超限）
                    'fontproperties': font_prop_global,
                    'color': 'black',
                    'weight': 'bold'
                }
    )
    
    # 设置颜色条标签（局部指定字体，确保中文显示）
    cbar = ax.collections[0].colorbar
    cbar.set_label('样本数', fontproperties=font_prop_global, fontsize=16, fontweight='bold', rotation=270, labelpad=15)
    
    # 标题（恢复局部fontproperties，字体大小适度放大）
    plt.title(CONFIG["confusion_matrix_title"], fontproperties=font_prop_global, fontsize=22, fontweight='bold', pad=20)
    # 轴标签（适度放大，局部指定字体）
    plt.xlabel('预测类别', fontproperties=font_prop_global, fontsize=18, fontweight='bold', labelpad=15)
    plt.ylabel('实际类别', fontproperties=font_prop_global, fontsize=18, fontweight='bold', labelpad=15)
    # 刻度标签（适度放大，局部指定字体）
    plt.xticks(rotation=45, ha='right', fontproperties=font_prop_global, fontsize=16)
    plt.yticks(rotation=0, fontproperties=font_prop_global, fontsize=16)
    
    # 布局调整（适度内边距，避免截断）
    plt.tight_layout(pad=3.0)
    
    # 保存图片（确保中文嵌入）
    plt.savefig(
        CONFIG["confusion_matrix_save_path"],
        dpi=300,
        bbox_inches='tight',
        facecolor='white'
    )
    plt.close()
    print(f"\n✅ 混淆矩阵已保存至：{CONFIG['confusion_matrix_save_path']}")

# ========== 主执行流程 ==========
if __name__ == '__main__':
    # 初始化字体（必须最先执行）
    setup_chinese_font()
    # 微调模型
    model, tokenizer = finetune_full_model()
    # 测试集预测
    y_true, y_pred = predict_full_testset(model, tokenizer)
    # 绘制混淆矩阵
    plot_full_confusion_matrix(y_true, y_pred)
    # 输出最终结果
    final_cm = confusion_matrix(y_true, y_pred)
    accuracy = np.trace(final_cm) / final_cm.sum()
    print("\n🎉 所有流程执行完成！")
    print(f"📌 模型保存路径：{CONFIG['finetuned_model_path']}")
    print(f"📌 混淆矩阵图片：{CONFIG['confusion_matrix_save_path']}")
    print(f"📌 最终测试准确率：{accuracy:.4f}")
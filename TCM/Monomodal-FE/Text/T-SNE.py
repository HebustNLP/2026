
import os
import warnings
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from transformers import AutoTokenizer, AutoModel
import torch
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import pandas as pd
import json

# ========== 【核心修复】彻底屏蔽所有字体相关警告 ==========
# 屏蔽Matplotlib的字体加载警告
warnings.filterwarnings('ignore', category=UserWarning, message="findfont: Font family.*not found")
warnings.filterwarnings('ignore', category=UserWarning, message="Glyph.*missing from current font")
# 屏蔽其他无关警告
warnings.filterwarnings('ignore', category=UserWarning, message="Can't initialize NVML")
warnings.filterwarnings('ignore', category=UserWarning, message="Some weights of .* were not used")
warnings.filterwarnings('ignore', category=UserWarning, message="Some weights of .* were not initialized")

# ========== 加载本地楷体字体 ==========
FONT_PATH = "SIMKAI.TTF"
if os.path.exists(FONT_PATH):
    font_prop = fm.FontProperties(fname=FONT_PATH)
    # 直接用字体文件，不依赖字体名称
    plt.rcParams['font.family'] = ['sans-serif']
    plt.rcParams['font.sans-serif'] = [font_prop.get_name()]
    print(f"✅ 成功加载本地字体：{FONT_PATH}")
else:
    plt.rcParams['font.family'] = ['DejaVu Sans', 'sans-serif']
    print(f"⚠️  未找到字体文件 {FONT_PATH}，使用系统默认字体")

# ========== 配置项 ==========
MODEL_PATHS = {
    "Bert-chinese": "/home/sharing/disk1/CM/bert-base-chinese",
    "mc_bert": "/home/sharing/disk1/CM/mc-bert",
    "Bert":"/home/sharing/disk1/CM/bert-base-uncased",
    "Bio_Clinicalbert":"/home/sharing/disk1/CM/Bio_ClinicalBERT",
    "roberta":"/home/sharing/disk1/CM/chinese-roberta-wwm-ext",
    "medbert":"/home/sharing/disk1/CM/medbert-base-chinese",
    "mt5-base":"/home/sharing/disk1/CM/mt5-base",
    "biobert":"/home/sharing/disk1/CM/biobert-v1.1"

}
DATASET_PATHS = {
    "WebMedQA": "/home/zhangxiaohan/Text/Datasets/webMedQA/train_data_cleaned.json",
    "MedDialogue": "/home/zhangxiaohan/Text/Datasets/MedDialogue/train_data_cleaned.json"
}
SAVE_DIR = "/home/zhangxiaohan/Text/result"
BATCH_SIZE = 16
os.makedirs(SAVE_DIR, exist_ok=True)

# ========== 基础配置 ==========
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 16
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ========== 加载模型+Tokenizer ==========
def load_model_and_tokenizer(model_name):
    model_path = MODEL_PATHS[model_name]
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    if tokenizer.pad_token is None:
        if tokenizer.eos_token:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.cls_token:
            tokenizer.pad_token = tokenizer.cls_token
        else:
            tokenizer.pad_token = tokenizer.unk_token
    
    model = AutoModel.from_pretrained(model_path, ignore_mismatched_sizes=True)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)
    model.eval()
    return tokenizer, model

# ========== 获取文本特征向量 ==========
def get_text_features(texts, tokenizer, model, batch_size=BATCH_SIZE):
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        inputs = tokenizer(
            batch_texts,
            return_tensors='pt',
            truncation=True,
            padding=True,
            max_length=512,
            return_token_type_ids=False,
            return_attention_mask=True
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
            cls_emb = outputs.hidden_states[-1][:, 0, :].cpu().numpy()
            all_embeddings.append(cls_emb)
            
        del inputs, outputs, cls_emb
        torch.cuda.empty_cache()
    
    embeddings = np.concatenate(all_embeddings, axis=0)
    return embeddings.reshape(len(texts), -1)

# ========== 读取数据集文本+标签 ==========
def load_dataset_texts_and_labels(dataset_name):
    data_path = DATASET_PATHS[dataset_name]
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    df['text'] = df['ques_title'] + " " + df['ques_content'] + " " + df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    
    def get_category(row):
        cate = row.get('categories', [])
        return cate[0] if isinstance(cate, list) and len(cate) > 0 else '未知'
    df['label'] = df.apply(get_category, axis=1)
    df_sample = df.sample(n=500, random_state=42)
    return df_sample['text'].tolist(), df_sample['label'].tolist()

# ========== 绘制TSNE图 ==========
def plot_tsne(model_name, dataset_name, texts, labels, features):
    pca = PCA(n_components=50, random_state=42)
    pca_feat = pca.fit_transform(features)
    
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate=200,
        random_state=42,
        init='pca'
    )
    tsne_feat = tsne.fit_transform(pca_feat)
    
    plt.figure(figsize=(12, 9), dpi=100)
    unique_labels = sorted(list(set(labels)))
    colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F1C40F', '#9B59B6', '#1ABC9C']
    
    for i, label in enumerate(unique_labels):
        if i >= len(colors):
            i = i % len(colors)
        idx = [j for j, l in enumerate(labels) if l == label]
        plt.scatter(
            tsne_feat[idx, 0], 
            tsne_feat[idx, 1],
            label=label, 
            color=colors[i], 
            alpha=0.8, 
            s=50,
            edgecolors='white',
            linewidths=0.5
        )
    
    # 图例强制使用本地楷体
    legend_props = fm.FontProperties(fname=FONT_PATH, size=12) if os.path.exists(FONT_PATH) else None
    plt.legend(
        fontsize=12, 
        bbox_to_anchor=(1.03, 1), 
        loc='upper left', 
        frameon=True, 
        shadow=True,
        prop=legend_props
    )
    plt.xlabel('t-SNE Dimension 1', fontsize=16, fontweight='bold')
    plt.ylabel('t-SNE Dimension 2', fontsize=16, fontweight='bold')
    plt.title(f'{model_name} Feature Distribution on {dataset_name}', fontsize=18, fontweight='bold', pad=20)
    plt.grid(True, alpha=0.2, linestyle='--')
    plt.tight_layout()
    
    save_path = os.path.join(SAVE_DIR, f"tsne_{model_name}_{dataset_name}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ 成功保存TSNE图：{save_path}")

# ========== 主函数 ==========
if __name__ == '__main__':
    for model_name in ["mc_bert","Bert-chinese","Bert","Bio_Clinicalbert","roberta","medbert","biobert"]:
        for dataset_name in ["MedDialogue"]:
            print(f"\n=================================================")
            print(f"正在处理：{model_name} --- {dataset_name}")
            print(f"=================================================")
            tokenizer, model = load_model_and_tokenizer(model_name)
            texts, labels = load_dataset_texts_and_labels(dataset_name)
            features = get_text_features(texts, tokenizer, model)
            plot_tsne(model_name, dataset_name, texts, labels, features)
            del tokenizer, model
            torch.cuda.empty_cache()

    print("\n🎉 所有TSNE图生成完成！")
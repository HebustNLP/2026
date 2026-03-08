import torch
from transformers import BertTokenizer, BertForSequenceClassification
import json
import pandas as pd
import os
import numpy as np
from sklearn.preprocessing import LabelEncoder
# ========== 修复1：补全所有缺失的导入，解决NameError ==========
from sklearn.metrics import accuracy_score, f1_score, classification_report, precision_recall_fscore_support, precision_score, recall_score
from tqdm import tqdm
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')

# 设备设置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def predict(dataset_name, model_name):
    # 路径完全沿用你的配置
    test_file = '/home/zhangxiaohan/Text/Datasets/webMedQA/test_data_cleaned.json'
    train_file = '/home/zhangxiaohan/Text/Datasets/webMedQA/train_data_cleaned.json'
    model_dir = f'/home/zhangxiaohan/Text/webMedQA/zhangxiaohan/results/{model_name}'
    output_file = os.path.join(model_dir, f"{dataset_name}_predictions_with_metrics.json")

    # 检查文件
    if not os.path.exists(test_file) or not os.path.exists(train_file):
        print(f"❌ 文件不存在: {test_file} or {train_file}")
        return

    # 加载数据
    with open(train_file, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)

    # 文本拼接 和训练完全一致
    train_df['text'] = train_df['ques_title'] + " " + train_df['ques_content'] + " " + train_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['text'] = test_df['ques_title'] + " " + test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    train_df['label_text'] = train_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['label_text'] = test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # 标签编码 和训练完全一致，保证映射无偏差
    label_encoder = LabelEncoder()
    label_encoder.fit(train_df['label_text'])
    class_names = label_encoder.classes_.tolist()
    test_df['label_text'] = test_df['label_text'].apply(lambda x: x if x in class_names else class_names[0])
    true_label_ids = label_encoder.transform(test_df['label_text']).tolist()
    test_texts = test_df['text'].tolist()

    print(f"✅ 加载模型: {model_dir}")
    print(f"✅ 类别数: {len(class_names)}, 类别列表: {class_names}")
    print(f"✅ 测试样本总数: {len(test_df)}")

    # 加载模型和tokenizer，和训练配置完全对齐
    tokenizer = BertTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = BertForSequenceClassification.from_pretrained(
        model_dir,
        num_labels=len(class_names),
        local_files_only=True,
        ignore_mismatched_sizes=True
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)
    model.eval()

    # 批量预测 防OOM+高准确率
    def predict_texts(texts):
        predictions = []
        pred_label_ids = []
        batch_size = 16
        for start_idx in tqdm(range(0, len(texts), batch_size), desc="BioBERT Predicting", unit="batch"):
            end_idx = min(start_idx + batch_size, len(texts))
            batch_texts = texts[start_idx:end_idx]
            try:
                inputs = tokenizer(
                    batch_texts, 
                    padding="max_length", 
                    truncation=True, 
                    return_tensors='pt', 
                    max_length=512,
                    return_attention_mask=True
                ).to(device)
                with torch.no_grad():
                    outputs = model(**inputs)
                    logits = outputs.logits
                    predicted_label_ids = torch.argmax(logits, dim=-1).cpu().numpy()
                predicted_labels = label_encoder.inverse_transform(predicted_label_ids)
                predictions.extend(predicted_labels.tolist())
                pred_label_ids.extend(predicted_label_ids.tolist())
            except Exception as e:
                print(f"\n⚠️ 批量预测失败，降级单样本: {str(e)}")
                for text in batch_texts:
                    inputs = tokenizer(text, padding="max_length", truncation=True, return_tensors='pt', max_length=512).to(device)
                    with torch.no_grad():
                        pred_id = torch.argmax(model(**inputs).logits, dim=-1).item()
                    predictions.append(label_encoder.inverse_transform([pred_id])[0])
                    pred_label_ids.append(pred_id)
        return predictions, pred_label_ids

    # 执行预测
    predictions, pred_label_ids = predict_texts(test_texts)
    valid_indices = [i for i, pid in enumerate(pred_label_ids) if pid != -1]
    valid_true = [true_label_ids[i] for i in valid_indices]
    valid_pred = [pred_label_ids[i] for i in valid_indices]

    # 计算完整指标
    accuracy = accuracy_score(valid_true, valid_pred)
    f1_weighted = f1_score(valid_true, valid_pred, average="weighted", zero_division=0)
    f1_macro = f1_score(valid_true, valid_pred, average="macro", zero_division=0)
    precision = precision_score(valid_true, valid_pred, average="weighted", zero_division=0)
    recall = recall_score(valid_true, valid_pred, average="weighted", zero_division=0)

    # 打印核心指标
    print("\n" + "="*60)
    print(f"📊 BioBERT 最终预测核心指标 | 数据集: {dataset_name}")
    print("="*60)
    print(f"准确率 (Accuracy): {accuracy:.4f}")
    print(f"加权F1值 (F1-Weighted): {f1_weighted:.4f}")
    print(f"宏平均F1值 (F1-Macro): {f1_macro:.4f}")
    print(f"精确率 (Precision): {precision:.4f}")
    print(f"召回率 (Recall): {recall:.4f}")
    print("="*60)

    # 保存结果
    output_data = {
        "model_path": model_dir,
        # ========== 修复2：pd.Timestamp替换为datetime，兼容性更强，无报错 ==========
        "predict_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_samples": len(test_texts),
        "valid_samples": len(valid_true),
        "invalid_samples": len(test_texts)-len(valid_true),
        "overall_metrics": {
            "accuracy": round(accuracy,4),
            "f1_weighted": round(f1_weighted,4),
            "f1_macro": round(f1_macro,4),
            "precision": round(precision,4),
            "recall": round(recall,4)
        },
        "predictions": predictions,
        "true_labels": test_df['label_text'].tolist(),
        "classes": class_names
    }
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=4)
    print(f"\n✅ 预测结果已保存至: {output_file}")

# 运行预测
if __name__ == "__main__":
    predict('webMedQA', 'BioBERT')
    print("\n🎉 BioBERT 预测任务完成！")
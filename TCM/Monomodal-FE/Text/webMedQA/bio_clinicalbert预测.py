import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import json
import pandas as pd
import os
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report, precision_recall_fscore_support
from tqdm import tqdm
import joblib
import warnings
warnings.filterwarnings('ignore')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_weighted": f1_score(labels, predictions, average="weighted", zero_division=0),
        "f1_macro": f1_score(labels, predictions, average="macro", zero_division=0),
    }

def predict(dataset_name, model_name):
    test_file = f'/home/zhangxiaohan/Text/Datasets/webMedQA/test_data_cleaned.json'
    train_file = '/home/zhangxiaohan/Text/Datasets/webMedQA/train_data_cleaned.json'
    model_dir = f'/home/zhangxiaohan/Text/webMedQA/zhangxiaohan/results/{model_name}'
    output_file = os.path.join(model_dir, f"{dataset_name}_predictions_with_metrics.json")

    if not os.path.exists(test_file) or not os.path.exists(train_file):
        print(f"❌ 文件不存在: {test_file} or {train_file}")
        return

    with open(train_file, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)

    train_df['text'] = train_df['ques_title'] + " " + train_df['ques_content'] + " " + train_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['text'] = test_df['ques_title'] + " " + test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    train_df['label_text'] = train_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['label_text'] = test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # 加载训练好的label_encoder，保证标签完全对齐
    label_encoder = joblib.load(os.path.join(model_dir, 'label_encoder.pkl'))
    class_names = label_encoder.classes_.tolist()
    test_df['label_text'] = test_df['label_text'].apply(lambda x: x if x in class_names else class_names[0])
    true_label_ids = label_encoder.transform(test_df['label_text']).tolist()
    test_texts = test_df['text'].tolist()

    print(f"✅ 加载模型: {model_dir}")
    print(f"✅ 类别数: {len(class_names)}, 类别: {class_names}")
    print(f"✅ 测试样本数: {len(test_df)}")

    # 加载模型和tokenizer，和训练一致
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        num_labels=len(class_names),
        local_files_only=True,
        ignore_mismatched_sizes=True
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)
    model.eval()

    # 批量预测
    def predict_texts(texts):
        predictions = []
        pred_label_ids = []
        batch_size = 8
        for start_idx in tqdm(range(0, len(texts), batch_size), desc="Predicting", unit="batch"):
            end_idx = min(start_idx + batch_size, len(texts))
            batch_texts = texts[start_idx:end_idx]
            try:
                inputs = tokenizer(
                    batch_texts, padding="max_length", truncation=True, return_tensors='pt', 
                    max_length=512, return_attention_mask=True
                ).to(device)
                with torch.no_grad():
                    outputs = model(**inputs)
                    logits = outputs.logits
                    predicted_label_ids = torch.argmax(logits, dim=-1).cpu().numpy()
                predicted_labels = label_encoder.inverse_transform(predicted_label_ids)
                predictions.extend(predicted_labels.tolist())
                pred_label_ids.extend(predicted_label_ids.tolist())
            except Exception as e:
                print(f"\n⚠️ 批量预测失败: {e}")
                for text in batch_texts:
                    inputs = tokenizer(text, padding="max_length", truncation=True, return_tensors='pt', max_length=512).to(device)
                    with torch.no_grad():
                        outputs = model(**inputs)
                        pred_id = torch.argmax(outputs.logits, dim=-1).item()
                    predictions.append(label_encoder.inverse_transform([pred_id])[0])
                    pred_label_ids.append(pred_id)
        return predictions, pred_label_ids

    predictions, pred_label_ids = predict_texts(test_texts)
    valid_indices = [i for i, pid in enumerate(pred_label_ids) if pid != -1]
    valid_true = [true_label_ids[i] for i in valid_indices]
    valid_pred = [pred_label_ids[i] for i in valid_indices]

    accuracy = accuracy_score(valid_true, valid_pred)
    f1_w = f1_score(valid_true, valid_pred, average="weighted", zero_division=0)
    f1_m = f1_score(valid_true, valid_pred, average="macro", zero_division=0)

    print("\n" + "="*50)
    print(f"📊 最终预测指标 | Acc: {accuracy:.4f} | F1-加权: {f1_w:.4f} | F1-宏: {f1_m:.4f}")
    print("="*50)

    output_data = {
        "model_path": model_dir,
        "predict_time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "accuracy": round(accuracy,4),
        "f1_weighted": round(f1_w,4),
        "f1_macro": round(f1_m,4),
        "predictions": predictions,
        "true_labels": test_df['label_text'].tolist(),
        "classes": class_names
    }
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=4)
    print(f"✅ 预测结果保存至: {output_file}")

if __name__ == "__main__":
    predict('webMedQA', 'Bio_ClinicalBERT')
    print("\n🎉 预测完成！")
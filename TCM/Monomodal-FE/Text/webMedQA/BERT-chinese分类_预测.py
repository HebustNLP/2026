import torch
from transformers import BertTokenizer, BertForSequenceClassification
from datasets import Dataset
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, precision_recall_fscore_support
import json
import pandas as pd
import os
import joblib
import numpy as np
from tqdm import tqdm


# 设备设置（全局统一，避免重复定义）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def predict(dataset_name, model_name):
    # ========== 1. 路径配置（根据实际目录修改） ==========
    test_file = f'/home/zhangxiaohan/Text/Datasets/webMedQA/test_data_cleaned.json'
    # 关键修改：模型目录直接指向results/BERT-chinese（无checkpoint子目录）
    model_dir = f'/home/zhangxiaohan/Text/webMedQA/zhangxiaohan/results/{model_name}'
    # 关键修改：label_encoder文件名是label_encoder.pkl（不是joblib）
    label_encoder_path = os.path.join(model_dir, "label_encoder.pkl")
    # 输出文件保存到模型目录下
    output_file = os.path.join(model_dir, f"{dataset_name}_BERT-chinese_predictions_with_metrics.json")

    # ========== 2. 加载测试数据 ==========
    if not os.path.exists(test_file):
        print(f"❌ 测试集文件不存在：{test_file}")
        return
    
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    test_df = pd.DataFrame(test_data)

    # ========== 3. 文本拼接 ==========
    test_df['text'] = test_df['ques_title'] + " " + test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['label_text'] = test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # ========== 4. 加载/初始化LabelEncoder（适配pkl文件） ==========
    if os.path.exists(label_encoder_path):
        # 关键修改：用joblib加载pkl文件（兼容）
        label_encoder = joblib.load(label_encoder_path)
        print("✅ Loaded LabelEncoder from training (label_encoder.pkl)")
        print("Classes:", label_encoder.classes_)
    else:
        print("⚠️ Warning: LabelEncoder file not found, using manual class order")
        label_encoder = LabelEncoder()
        classes = np.array(['儿科', '内科', '外科', '妇产科'])
        label_encoder.classes_ = classes
        print("Manual classes set:", label_encoder.classes_)

    # 过滤异常标签
    test_df['label_text'] = test_df['label_text'].apply(
        lambda x: x if x in label_encoder.classes_ else '内科'
    )
    true_label_ids = label_encoder.transform(test_df['label_text']).tolist()
    class_names = label_encoder.classes_.tolist()

    # ========== 5. 加载Tokenizer和模型（适配实际目录） ==========
    try:
        tokenizer = BertTokenizer.from_pretrained(model_dir)
        model = BertForSequenceClassification.from_pretrained(
            model_dir, 
            num_labels=len(label_encoder.classes_)
        )
        model.to(device)
        model.eval()
        print("✅ Loaded BERT-chinese model and tokenizer successfully")
    except Exception as e:
        print(f"❌ Failed to load BERT-chinese model/tokenizer: {e}")
        return

    # ========== 6. 预测函数 ==========
    def predict_texts(texts):
        predictions = []
        pred_label_ids = []
        for idx, text in tqdm(enumerate(texts), desc="Predicting (BERT-chinese)", total=len(texts), unit="sample"):
            try:
                inputs = tokenizer(
                    text, 
                    padding="max_length", 
                    truncation=True, 
                    return_tensors='pt', 
                    max_length=512
                ).to(device)
                
                with torch.no_grad():
                    outputs = model(**inputs)
                    logits = outputs.logits
                    predicted_label_id = torch.argmax(logits, dim=-1).item()
                    predicted_label_text = label_encoder.inverse_transform([predicted_label_id])[0]
                    
                    predictions.append(predicted_label_text)
                    pred_label_ids.append(predicted_label_id)
            except Exception as e:
                print(f"\n❌ Error predicting sample {idx} (BERT-chinese): {e}")
                predictions.append("未知")
                pred_label_ids.append(-1)
        
        return predictions, pred_label_ids

    # ========== 7. 执行预测 ==========
    test_texts = test_df['text'].tolist()
    predictions, pred_label_ids = predict_texts(test_texts)

    # ========== 8. 过滤异常样本 ==========
    valid_indices = [i for i, pid in enumerate(pred_label_ids) if pid != -1]
    if not valid_indices:
        print("❌ No valid predictions to calculate metrics (BERT-chinese)")
        return
    
    valid_true_ids = [true_label_ids[i] for i in valid_indices]
    valid_pred_ids = [pred_label_ids[i] for i in valid_indices]

    # ========== 9. 计算评估指标 ==========
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        valid_true_ids, valid_pred_ids, average='macro', zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        valid_true_ids, valid_pred_ids, average='weighted', zero_division=0
    )
    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
        valid_true_ids, valid_pred_ids, average='micro', zero_division=0
    )
    
    class_metrics = precision_recall_fscore_support(
        valid_true_ids, valid_pred_ids, average=None, zero_division=0
    )
    class_detail = {}
    for i, cls in enumerate(class_names):
        class_detail[cls] = {
            "precision": round(class_metrics[0][i], 4),
            "recall": round(class_metrics[1][i], 4),
            "f1": round(class_metrics[2][i], 4),
            "support": int(class_metrics[3][i])
        }
    
    correct = sum([1 for t, p in zip(valid_true_ids, valid_pred_ids) if t == p])
    accuracy = correct / len(valid_true_ids) if len(valid_true_ids) > 0 else 0

    cls_report = classification_report(
        valid_true_ids, 
        valid_pred_ids, 
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )

    # ========== 10. 整理结果 ==========
    output_data = {
        "model_path": model_dir,
        "model_type": "BERT-chinese",
        "predict_time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_samples": len(test_texts),
        "valid_samples": len(valid_true_ids),
        "invalid_samples": len(test_texts) - len(valid_true_ids),
        "overall_metrics": {
            "accuracy": round(accuracy, 4),
            "precision_macro": round(precision_macro, 4),
            "recall_macro": round(recall_macro, 4),
            "f1_macro": round(f1_macro, 4),
            "precision_weighted": round(precision_weighted, 4),
            "recall_weighted": round(recall_weighted, 4),
            "f1_weighted": round(f1_weighted, 4),
            "precision_micro": round(precision_micro, 4),
            "recall_micro": round(recall_micro, 4),
            "f1_micro": round(f1_micro, 4)
        },
        "class_detail_metrics": class_detail,
        "classification_report": cls_report,
        "predictions": predictions,
        "true_labels": test_df['label_text'].tolist(),
        "predicted_label_ids": pred_label_ids,
        "true_label_ids": true_label_ids,
        "classes": class_names,
        "raw_texts": test_texts[:100]
    }

    # ========== 11. 保存结果 ==========
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=4)
        print(f"\n✅ BERT-chinese Predictions saved to: {output_file}")
    except Exception as e:
        print(f"❌ Failed to save BERT-chinese predictions: {e}")
        return

    # ========== 12. 打印指标 ==========
    print("\n" + "="*50)
    print("📊 BERT-chinese 核心评估指标（整体）")
    print("="*50)
    print(f"准确率 (Accuracy): {accuracy:.4f}")
    print(f"宏平均精确率 (Precision Macro): {precision_macro:.4f}")
    print(f"宏平均召回率 (Recall Macro): {recall_macro:.4f}")
    print(f"宏平均F1值 (F1 Macro): {f1_macro:.4f}")
    print(f"加权平均F1值 (F1 Weighted): {f1_weighted:.4f}")

    print("\n" + "="*50)
    print("📈 BERT-chinese 各科室详细指标")
    print("="*50)
    for cls, metrics in class_detail.items():
        print(f"\n【{cls}】")
        print(f"  样本数 (Support): {metrics['support']}")
        print(f"  精确率 (Precision): {metrics['precision']}")
        print(f"  召回率 (Recall): {metrics['recall']}")
        print(f"  F1值 (F1): {metrics['f1']}")


# ========== 执行预测 ==========
if __name__ == "__main__":
    prediction_tasks = [('webMedQA', 'BERT-chinese')]
    
    for dataset_name, model_name in prediction_tasks:
        print("\n" + "="*80)
        print(f"开始预测数据集：{dataset_name} | 模型：{model_name}")
        print("="*80)
        predict(dataset_name, model_name)
    
    print("\n🎉 BERT-chinese 所有数据集预测完成！")
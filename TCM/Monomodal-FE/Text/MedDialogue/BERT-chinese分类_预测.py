import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, precision_recall_fscore_support
import json
import pandas as pd
import os
import joblib
import numpy as np
from tqdm import tqdm

# 设备设置 - 和训练代码完全一致
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def predict(dataset_name, model_name):
    # ========== 1. 路径配置 严格和训练代码一致 双层目录+文件命名 ==========
    test_file = f'/home/zhangxiaohan/Text/Datasets/MedDialogue/test_data_cleaned.json'
    model_dir = f'/home/zhangxiaohan/Text/MedDialogue/result/{model_name}/{dataset_name}'
    label_encoder_path = os.path.join(model_dir, "label_encoder.pkl")  # 训练保存的是pkl格式
    output_file = os.path.join(model_dir, f"{dataset_name}_predictions_with_metrics.json")

    # 文件存在性校验
    if not os.path.exists(test_file):
        print(f"❌ Test file not found: {test_file}")
        return
    if not os.path.exists(model_dir):
        print(f"❌ Model directory not found: {model_dir}")
        return

    # ========== 2. 加载测试集数据 ==========
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    test_df = pd.DataFrame(test_data)

    # ========== 3. 文本拼接规则 一字不差和训练代码一致 ==========
    test_df['text'] = test_df['ques_title'] + " " + test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['label_text'] = test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # ========== 4. 标签编码器加载 - 适配训练的自动6分类，无需手动写死 ==========
    if os.path.exists(label_encoder_path):
        label_encoder = joblib.load(label_encoder_path)
        print(f"✅ Loaded LabelEncoder from {label_encoder_path}")
        print(f"✅ Current classes: {label_encoder.classes_}")
    else:
        print(f"⚠️ LabelEncoder file not found, use default 6 classes")
        label_encoder = LabelEncoder()
        label_encoder.classes_ = np.array(['儿科', '妇产科', '男科', '内科', '外科', '肿瘤科'])
        print(f"✅ Manual classes set: {label_encoder.classes_}")

    # 过滤异常标签，防止报错
    test_df['label_text'] = test_df['label_text'].apply(lambda x: x if x in label_encoder.classes_ else '内科')
    true_label_ids = label_encoder.transform(test_df['label_text']).tolist()
    class_names = label_encoder.classes_.tolist()

    # ========== 5. 模型+分词器加载 - 和训练代码完全一致的方式 ==========
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            num_labels=len(label_encoder.classes_),
            ignore_mismatched_sizes=True,
            local_files_only=True
        )
        model.to(device)
        model.eval()  # 评估模式，和训练后评估逻辑一致
        print(f"✅ Loaded {model_name} model successfully")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return

    # ========== 6. 预测函数 - 逐样本预测+进度条+异常处理 ==========
    def predict_texts(texts):
        predictions = []
        pred_label_ids = []
        for idx, text in tqdm(enumerate(texts), desc=f"Predicting {dataset_name}", total=len(texts), unit="sample"):
            try:
                # 分词参数 和训练代码完全一致
                inputs = tokenizer(
                    text,
                    padding="max_length",
                    truncation=True,
                    return_tensors='pt',
                    max_length=512
                ).to(device)

                with torch.no_grad():  # 关闭梯度，节省显存，和训练评估一致
                    outputs = model(**inputs)
                    logits = outputs.logits
                    predicted_label_id = torch.argmax(logits, dim=-1).item()
                    predicted_label_text = label_encoder.inverse_transform([predicted_label_id])[0]

                    predictions.append(predicted_label_text)
                    pred_label_ids.append(predicted_label_id)
            except Exception as e:
                print(f"\n❌ Error on sample {idx}: {e}")
                predictions.append("未知")
                pred_label_ids.append(-1)
        return predictions, pred_label_ids

    # ========== 7. 执行预测 ==========
    test_texts = test_df['text'].tolist()
    predictions, pred_label_ids = predict_texts(test_texts)

    # ========== 8. 过滤无效预测，计算评估指标 ==========
    valid_indices = [i for i, pid in enumerate(pred_label_ids) if pid != -1]
    if not valid_indices:
        print(f"❌ No valid predictions for metrics calculation")
        return
    
    valid_true_ids = [true_label_ids[i] for i in valid_indices]
    valid_pred_ids = [pred_label_ids[i] for i in valid_indices]

    # 计算全量评估指标，和训练评估逻辑匹配
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(valid_true_ids, valid_pred_ids, average='macro', zero_division=0)
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(valid_true_ids, valid_pred_ids, average='weighted', zero_division=0)
    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(valid_true_ids, valid_pred_ids, average='micro', zero_division=0)
    
    class_metrics = precision_recall_fscore_support(valid_true_ids, valid_pred_ids, average=None, zero_division=0)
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
    cls_report = classification_report(valid_true_ids, valid_pred_ids, target_names=class_names, zero_division=0, output_dict=True)

    # ========== 9. 保存预测结果 ==========
    output_data = {
        "dataset_name": dataset_name,
        "model_name": model_name,
        "model_path": model_dir,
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
        "true_labels_text": test_df['label_text'].tolist(),
        "true_labels_id": true_label_ids,
        "predicted_labels_id": pred_label_ids,
        "classes": class_names,
        "raw_texts_sample": test_texts[:50]
    }

    os.makedirs(model_dir, exist_ok=True)
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=4)
        print(f"\n✅ Predict results saved to: {output_file}")
    except Exception as e:
        print(f"❌ Failed to save results: {e}")
        return

    # ========== 10. 打印评估指标 ==========
    print("\n" + "="*60)
    print(f"📊 {dataset_name} - {model_name} 核心评估指标")
    print("="*60)
    print(f"准确率 (Accuracy): {accuracy:.4f}")
    print(f"宏平均精确率 (Precision Macro): {precision_macro:.4f}")
    print(f"宏平均召回率 (Recall Macro): {recall_macro:.4f}")
    print(f"宏平均F1值 (F1 Macro): {f1_macro:.4f}")
    print(f"加权平均F1值 (F1 Weighted): {f1_weighted:.4f}")

    print("\n" + "="*60)
    print(f"📈 6分类标签详细指标")
    print("="*60)
    for cls, metrics in class_detail.items():
        print(f"\n【{cls}】")
        print(f"  样本数: {metrics['support']} | 精确率: {metrics['precision']} | 召回率: {metrics['recall']} | F1值: {metrics['f1']}")
    print("\n" + "-"*60 + "\n")

# ========== 执行预测 ==========
if __name__ == "__main__":
    datasets = ['MedDialogue']
    model_name = 'BERT-chinese'  # 和训练代码的模型名称完全一致
    
    for dataset_name in datasets:
        print(f"\n{'='*80}")
        print(f"开始预测数据集: {dataset_name} | 模型: {model_name}")
        print(f"{'='*80}")
        predict(dataset_name, model_name)
        # 清理显存，防止溢出
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n🎉 All prediction tasks completed!")
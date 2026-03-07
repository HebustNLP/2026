import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import Dataset
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, precision_recall_fscore_support
import json
import pandas as pd
import os
import joblib
import numpy as np
from tqdm import tqdm


# 设备设置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def predict(dataset_name, model_name):
    # ========== 1. 路径配置【核心修改：适配MedBERT的结果路径】==========
    test_file = f'/home/zhangxiaohan/Text/Datasets/webMedQA/test_data_cleaned.json'
    train_file = f'/home/zhangxiaohan/Text/Datasets/webMedQA/train_data_cleaned.json'
    # 你的MedBERT训练结果路径（和你之前训练代码的输出路径一致）
    model_dir = f'/home/zhangxiaohan/Text/webMedQA/zhangxiaohan/results/{model_name}'
    label_encoder_path = os.path.join(model_dir, "label_encoder.pkl")
    output_file = os.path.join(model_dir, f"{dataset_name}_predictions_with_metrics.json")

    # ========== 2. 加载测试数据 ==========
    if not os.path.exists(test_file):
        print(f"❌ 测试集文件不存在：{test_file}")
        return
    
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    test_df = pd.DataFrame(test_data)

    # 加载训练数据
    if os.path.exists(train_file):
        with open(train_file, 'r', encoding='utf-8') as f:
            train_data = json.load(f)
        train_df = pd.DataFrame(train_data)
    else:
        train_df = test_df

    # ========== 3. 文本拼接【完全不变，复用成功逻辑】==========
    test_df['text'] = test_df['ques_title'] + " " + test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['label_text'] = test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else '')
    train_df['text'] = train_df['ques_title'] + " " + train_df['ques_content'] + " " + train_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    train_df['label_text'] = train_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # ========== 4. LabelEncoder处理【完全不变，复用成功逻辑】==========
    if os.path.exists(label_encoder_path):
        label_encoder = joblib.load(label_encoder_path)
        print("✅ Loaded LabelEncoder from training")
        print("Classes:", label_encoder.classes_)
    else:
        print("⚠️ Warning: LabelEncoder file not found, training from train data")
        label_encoder = LabelEncoder()
        label_encoder.fit(train_df['label_text'])
        print("Auto-trained classes set:", label_encoder.classes_)

    # 过滤异常标签
    test_df['label_text'] = test_df['label_text'].apply(
        lambda x: x if x in label_encoder.classes_ else label_encoder.classes_[0] if len(label_encoder.classes_) > 0 else '未知'
    )
    true_label_ids = label_encoder.transform(test_df['label_text']).tolist()
    class_names = label_encoder.classes_.tolist()

    # ========== 5. 加载【MedBERT】模型和Tokenizer 【核心适配MedBERT】==========
    try:
        # MedBERT专属加载配置 - BERT类模型的标准加载方式
        tokenizer = AutoTokenizer.from_pretrained(
            model_dir,
            use_fast=False,
            add_prefix_space=False
        )
        # 关键：MedBERT需要手动设置pad_token（训练时的逻辑保持一致）
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, 
            num_labels=len(label_encoder.classes_),
            ignore_mismatched_sizes=True
        )
        # 同步设置模型的pad_token_id，防止推理时报错
        model.config.pad_token_id = tokenizer.pad_token_id
        
        model.to(device)
        model.eval()
        print("✅ Loaded MedBERT model and tokenizer successfully")
    except Exception as e:
        print(f"❌ Failed to load model/tokenizer: {e}")
        return

    # ========== 6. 核心预测函数 【适配MedBERT，最优逻辑，保留批量预测】==========
    def predict_texts(texts):
        predictions = []
        pred_label_ids = []
        
        # 批量预测（MedBERT显存占用适中，batch_size可以给到8，和BART一致）
        batch_size = 8
        for start_idx in tqdm(range(0, len(texts), batch_size), desc="Predicting", unit="batch"):
            end_idx = min(start_idx + batch_size, len(texts))
            batch_texts = texts[start_idx:end_idx]
            
            try:
                # Tokenize批量文本 - MedBERT标准入参
                inputs = tokenizer(
                    batch_texts, 
                    padding="max_length", 
                    truncation=True, 
                    return_tensors='pt', 
                    max_length=512,
                    return_attention_mask=True  # BERT类模型必须的参数，显式声明
                ).to(device)
                
                # ========== MedBERT核心适配 ==========
                # BERT类模型会自动生成token_type_ids，这里**不需要删除**，保留即可
                # BART需要删除，MedBERT需要保留，这是两者最核心的差异点
                
                # 推理预测 - 无梯度计算
                with torch.no_grad():
                    outputs = model(**inputs)
                    logits = outputs.logits
                    predicted_label_ids = torch.argmax(logits, dim=-1).cpu().numpy()
                
                # 转回文本标签
                predicted_labels = label_encoder.inverse_transform(predicted_label_ids)
                
                # 保存结果
                predictions.extend(predicted_labels.tolist())
                pred_label_ids.extend(predicted_label_ids.tolist())
                
            except Exception as e:
                print(f"\n❌ Error predicting batch {start_idx//batch_size}: {e}")
                # 批量失败时降级为单样本预测
                for idx, text in enumerate(batch_texts):
                    try:
                        inputs = tokenizer(
                            text, 
                            padding="max_length", 
                            truncation=True, 
                            return_tensors='pt', 
                            max_length=512,
                            return_attention_mask=True
                        ).to(device)
                        
                        with torch.no_grad():
                            outputs = model(**inputs)
                            logits = outputs.logits
                            predicted_label_id = torch.argmax(logits, dim=-1).item()
                            predicted_label_text = label_encoder.inverse_transform([predicted_label_id])[0]
                        
                        predictions.append(predicted_label_text)
                        pred_label_ids.append(predicted_label_id)
                    except Exception as e2:
                        print(f"  ❌ Error predicting sample {start_idx+idx}: {e2}")
                        predictions.append("未知")
                        pred_label_ids.append(-1)
        
        return predictions, pred_label_ids

    # ========== 7. 执行预测 ==========
    test_texts = test_df['text'].tolist()
    predictions, pred_label_ids = predict_texts(test_texts)

    # ========== 8. 过滤异常样本 ==========
    valid_indices = [i for i, pid in enumerate(pred_label_ids) if pid != -1]
    if not valid_indices:
        print("❌ No valid predictions to calculate metrics")
        output_data = {
            "model_path": model_dir,
            "predict_time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_samples": len(test_texts),
            "valid_samples": 0,
            "invalid_samples": len(test_texts),
            "error": "No valid predictions",
            "predictions": predictions,
            "true_labels": test_df['label_text'].tolist()
        }
        os.makedirs(model_dir, exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=4)
        return
    
    # 筛选有效数据
    valid_true_ids = [true_label_ids[i] for i in valid_indices]
    valid_pred_ids = [pred_label_ids[i] for i in valid_indices]

    # ========== 9. 计算评估指标【完全不变，复用全部指标】==========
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
        if i < len(class_metrics[0]):
            class_detail[cls] = {
                "precision": round(class_metrics[0][i], 4),
                "recall": round(class_metrics[1][i], 4),
                "f1": round(class_metrics[2][i], 4),
                "support": int(class_metrics[3][i])
            }
        else:
            class_detail[cls] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
    
    correct = sum([1 for t, p in zip(valid_true_ids, valid_pred_ids) if t == p])
    accuracy = correct / len(valid_true_ids) if len(valid_true_ids) > 0 else 0

    cls_report = classification_report(
        valid_true_ids, 
        valid_pred_ids, 
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )

    # ========== 10. 整理并保存结果【完全不变】==========
    output_data = {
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
        "true_labels": test_df['label_text'].tolist(),
        "predicted_label_ids": pred_label_ids,
        "true_label_ids": true_label_ids,
        "classes": class_names,
        "raw_texts": test_texts[:100]
    }

    try:
        os.makedirs(model_dir, exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=4)
        print(f"\n✅ Predictions with metrics saved to: {output_file}")
    except Exception as e:
        print(f"❌ Failed to save predictions: {e}")
        return

    # ========== 11. 打印关键指标【完全不变，日志友好】==========
    print("\n" + "="*50)
    print("📊 核心评估指标（整体）")
    print("="*50)
    print(f"准确率 (Accuracy): {accuracy:.4f}")
    print(f"宏平均精确率 (Precision Macro): {precision_macro:.4f}")
    print(f"宏平均召回率 (Recall Macro): {recall_macro:.4f}")
    print(f"宏平均F1值 (F1 Macro): {f1_macro:.4f}")
    print(f"加权平均F1值 (F1 Weighted): {f1_weighted:.4f}")

    print("\n" + "="*50)
    print("📈 各科室详细指标")
    print("="*50)
    for cls, metrics in class_detail.items():
        print(f"\n【{cls}】")
        print(f"  样本数 (Support): {metrics['support']}")
        print(f"  精确率 (Precision): {metrics['precision']}")
        print(f"  召回率 (Recall): {metrics['recall']}")
        print(f"  F1值 (F1): {metrics['f1']}")


# ========== 执行预测【核心修改：改成MedBERT的模型名】==========
if __name__ == "__main__":
    # 这里修改成你的 MedBERT 训练结果文件夹名称
    prediction_tasks = [('webMedQA', 'MedBERT-chinese')]
    
    for dataset_name, model_name in prediction_tasks:
        print("\n" + "="*80)
        print(f"开始预测数据集：{dataset_name} | 模型：{model_name}")
        print("="*80)
        predict(dataset_name, model_name)
    
    print("\n🎉 所有数据集预测完成！")
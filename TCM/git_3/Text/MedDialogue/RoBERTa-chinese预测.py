import torch
from transformers import BertTokenizer, BertForSequenceClassification
import json
import pandas as pd
import os
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report, precision_recall_fscore_support
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# 设备设置 【和训练/MedBERT预测代码完全一致】
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def predict(dataset_name, model_name):
    # ========== 1. 路径配置 【核心修改：使用你提供的最新路径】 ==========
    test_file = f'/home/zhangxiaohan/Text/Datasets/MedDialogue/test_data_cleaned.json'
    train_file = '/home/zhangxiaohan/Text/Datasets/MedDialogue/train_data_cleaned.json'
    # 🔴 关键修改：模型路径更新为你提供的最新路径
    model_dir = f'/home/zhangxiaohan/Text/MedDialogue/result/{model_name}'
    output_file = os.path.join(model_dir, f"{dataset_name}_predictions_with_metrics.json")

    # ========== 2. 加载训练/测试数据 【保留原逻辑，无改动】 ==========
    if not os.path.exists(test_file) or not os.path.exists(train_file):
        print(f"❌ 数据集文件不存在：{test_file} 或 {train_file}")
        return
    
    with open(train_file, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    # 将JSON数据转为DataFrame
    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)

    # ========== 3. 文本拼接 【和训练代码完全一致】 ==========
    train_df['text'] = train_df['ques_title'] + " " + train_df['ques_content'] + " " + train_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['text'] = test_df['ques_title'] + " " + test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    
    # 提取文本标签，用于后续指标计算
    train_df['label_text'] = train_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else '')
    test_df['label_text'] = test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # ========== 4. LabelEncoder处理 【核心优点：用训练集重新fit，标签映射100%一致】 ==========
    label_encoder = LabelEncoder()
    label_encoder.fit(train_df['label_text'])
    class_names = label_encoder.classes_.tolist()
    num_labels = len(class_names)

    # 过滤测试集异常标签
    test_df['label_text'] = test_df['label_text'].apply(
        lambda x: x if x in class_names else class_names[0] if len(class_names) > 0 else '未知'
    )
    
    # 标签编码转换
    true_label_ids = label_encoder.transform(test_df['label_text']).tolist()
    test_texts = test_df['text'].tolist()

    print("="*80)
    print(f"✅ 数据集 {dataset_name} 信息")
    print(f"类别总数: {num_labels}, 类别列表: {class_names}")
    print(f"测试集样本数量: {len(test_df)}")
    print(f"✅ 模型加载路径: {model_dir}")
    print("="*80)

    # ========== 5. 加载RoBERTa模型和Tokenizer 【保留原生加载逻辑+优化兜底】 ==========
    try:
        tokenizer = BertTokenizer.from_pretrained(model_dir, local_files_only=True)
        tokenizer.padding_side = "right"  # 消除训练警告
        # pad_token兜底配置
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = BertForSequenceClassification.from_pretrained(
            model_dir,
            num_labels=num_labels,
            local_files_only=True,
            ignore_mismatched_sizes=True
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        model.to(device)
        model.eval()
        print("✅ RoBERTa模型和Tokenizer加载成功！")
    except Exception as e:
        print(f"❌ 模型/Tokenizer加载失败: {str(e)}")
        return

    # ========== 6. 核心预测函数 【批量预测+单样本兜底】 ==========
    def predict_texts(texts):
        predictions = []
        pred_label_ids = []
        batch_size = 8
        
        for start_idx in tqdm(range(0, len(texts), batch_size), desc="RoBERTa Predicting", unit="batch"):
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
                print(f"\n⚠️ 批量{start_idx//batch_size}预测失败，降级为单样本预测: {str(e)}")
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
                        print(f"  ❌ 样本{start_idx+idx}预测失败，标记为未知")
                        predictions.append("未知")
                        pred_label_ids.append(-1)
        
        return predictions, pred_label_ids

    # ========== 7. 执行预测 ==========
    predictions, pred_label_ids = predict_texts(test_texts)

    # ========== 8. 过滤异常样本 + 计算完整指标 ==========
    valid_indices = [i for i, pid in enumerate(pred_label_ids) if pid != -1]
    if not valid_indices:
        print("❌ 无有效预测结果，无法计算指标")
        return
    
    valid_true_ids = [true_label_ids[i] for i in valid_indices]
    valid_pred_ids = [pred_label_ids[i] for i in valid_indices]

    # 计算宏/微/加权指标
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        valid_true_ids, valid_pred_ids, average='macro', zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        valid_true_ids, valid_pred_ids, average='weighted', zero_division=0
    )
    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
        valid_true_ids, valid_pred_ids, average='micro', zero_division=0
    )
    
    # 每个类别的详细指标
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
    
    # 准确率计算
    correct = sum([1 for t, p in zip(valid_true_ids, valid_pred_ids) if t == p])
    accuracy = correct / len(valid_true_ids) if len(valid_true_ids) > 0 else 0

    # 完整分类报告
    cls_report = classification_report(
        valid_true_ids, 
        valid_pred_ids, 
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )

    # ========== 9. 整理并保存结果 ==========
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

    # 保存结果到JSON
    os.makedirs(model_dir, exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=4)
    print(f"\n✅ 预测结果已保存至: {output_file}")

    # ========== 10. 打印关键指标 ==========
    print("\n" + "="*50)
    print("📊 RoBERTa 核心评估指标（整体）")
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

# ========== 运行预测 ==========
if __name__ == "__main__":
    dataset_name = 'MedDialogue'
    model_name = 'RoBERTa-chinese'  # 模型文件夹名称
    predict(dataset_name, model_name)
    print("\n🎉 RoBERTa 预测任务完成！")
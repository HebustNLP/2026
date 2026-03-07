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


# 设备设置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def predict(dataset_name, model_name):
    # 1. ✅【核心对齐】路径配置 完全匹配BERT训练代码的路径规范
    test_file = f'/home/zhangxiaohan/Text/Datasets/MedDialogue/test_data_cleaned.json'
    model_dir = f'/home/zhangxiaohan/Text/MedDialogue/result/{model_name}/{dataset_name}'  # 关键：训练代码是双层目录
    label_encoder_path = os.path.join(model_dir, "label_encoder.pkl")  # 关键：训练保存的是.pkl 不是.joblib
    output_file = os.path.join(model_dir, f"{dataset_name}_predictions_with_metrics.json")

    # 检查测试文件是否存在
    if not os.path.exists(test_file):
        print(f"❌ Test file not found: {test_file}")
        return
    if not os.path.exists(model_dir):
        print(f"❌ Model directory not found: {model_dir}")
        return

    # 2. 加载测试数据
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    test_df = pd.DataFrame(test_data)

    # 3. ✅【完全一致】文本拼接规则 和训练代码一模一样
    test_df['text'] = test_df['ques_title'] + " " + test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    # 提取原始标签文本
    test_df['label_text'] = test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # ✅【核心修正】你的真实6个科室类别 儿科/妇产科/男科/内科/外科/肿瘤科 (训练数据实际类别)
    TRAIN_ALL_CLASSES = ['儿科', '妇产科', '男科', '内科', '外科', '肿瘤科']

    # 4. 加载/初始化LabelEncoder（适配训练代码的.pkl文件+自动适配类别）
    if os.path.exists(label_encoder_path):
        label_encoder = joblib.load(label_encoder_path)
        print(f"✅ Loaded LabelEncoder from {label_encoder_path}")
        print(f"Classes for {dataset_name}: {label_encoder.classes_}")
    else:
        print(f"⚠️ Warning: LabelEncoder file not found for {dataset_name}, using manual class order")
        label_encoder = LabelEncoder()
        label_encoder.classes_ = np.array(TRAIN_ALL_CLASSES)
        print(f"Manual classes set for {dataset_name}: {label_encoder.classes_}")

    # 过滤异常标签（避免transform报错）
    test_df['label_text'] = test_df['label_text'].apply(
        lambda x: x if x in label_encoder.classes_ else '内科'  # 异常标签默认映射到内科
    )
    # 转换为数字标签（用于计算指标）
    true_label_ids = label_encoder.transform(test_df['label_text']).tolist()
    class_names = label_encoder.classes_.tolist()

    # 5. ✅【重中之重】加载BERT模型+分词器 完全匹配训练代码的Auto系列加载方式
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, 
            num_labels=len(label_encoder.classes_),
            ignore_mismatched_sizes=True,
            local_files_only=True
        )
        model.to(device)
        model.eval()  # 设置评估模式，关闭Dropout等训练层
        print(f"✅ Loaded BERT-base-chinese model and tokenizer for {dataset_name} successfully")
    except Exception as e:
        print(f"❌ Failed to load model/tokenizer for {dataset_name}: {e}")
        return

    # 6. 预测函数（逐样本预测+进度条+异常处理+显存优化）
    def predict_texts(texts):
        predictions = []
        pred_label_ids = []
        for idx, text in tqdm(enumerate(texts), desc=f"Predicting {dataset_name}", total=len(texts), unit="sample"):
            try:
                # 分词参数 和训练代码完全一致 max_length=512
                inputs = tokenizer(
                    text, 
                    padding="max_length", 
                    truncation=True, 
                    return_tensors='pt', 
                    max_length=512
                ).to(device)
                
                with torch.no_grad():  # 关闭梯度，节省显存
                    outputs = model(**inputs)
                    logits = outputs.logits
                    predicted_label_id = torch.argmax(logits, dim=-1).item()
                    predicted_label_text = label_encoder.inverse_transform([predicted_label_id])[0]
                    
                    predictions.append(predicted_label_text)
                    pred_label_ids.append(predicted_label_id)
            except Exception as e:
                print(f"\n❌ Error predicting sample {idx} for {dataset_name}: {e}")
                predictions.append("未知")
                pred_label_ids.append(-1)
        
        return predictions, pred_label_ids

    # 7. 执行预测
    test_texts = test_df['text'].tolist()
    predictions, pred_label_ids = predict_texts(test_texts)

    # 8. 过滤异常样本（仅计算有效预测的指标）
    valid_indices = [i for i, pid in enumerate(pred_label_ids) if pid != -1]
    if not valid_indices:
        print(f"❌ No valid predictions for {dataset_name}, skip metrics calculation")
        return
    
    valid_true_ids = [true_label_ids[i] for i in valid_indices]
    valid_pred_ids = [pred_label_ids[i] for i in valid_indices]

    # 9. 计算完整评估指标（acc/pre/recall/f1）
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

    # 10. 生成sklearn官方分类报告
    cls_report = classification_report(valid_true_ids, valid_pred_ids, target_names=class_names, zero_division=0, output_dict=True)

    # 11. 整理结果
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

    # 12. 保存预测结果
    os.makedirs(model_dir, exist_ok=True)
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=4)
        print(f"\n✅ Predictions for {dataset_name} saved to: {output_file}")
    except Exception as e:
        print(f"❌ Failed to save predictions for {dataset_name}: {e}")
        return

    # 13. 打印关键指标
    print("\n" + "="*60)
    print(f"📊 {dataset_name} - {model_name} 核心评估指标")
    print("="*60)
    print(f"准确率 (Accuracy): {accuracy:.4f}")
    print(f"宏平均精确率 (Precision Macro): {precision_macro:.4f}")
    print(f"宏平均召回率 (Recall Macro): {recall_macro:.4f}")
    print(f"宏平均F1值 (F1 Macro): {f1_macro:.4f}")
    print(f"加权平均F1值 (F1 Weighted): {f1_weighted:.4f}")

    print("\n" + "="*60)
    print(f"📈 {dataset_name} 各科室详细指标")
    print("="*60)
    for cls, metrics in class_detail.items():
        print(f"\n【{cls}】")
        print(f"  样本数 (Support): {metrics['support']}")
        print(f"  精确率 (Precision): {metrics['precision']}")
        print(f"  召回率 (Recall): {metrics['recall']}")
        print(f"  F1值 (F1): {metrics['f1']}")
    print("\n" + "-"*60 + "\n")


# 批量预测
if __name__ == "__main__":
    datasets = ['MedDialogue']
    model_name = 'BERT-chinese'  # ✅ 必须和训练代码的模型目录名一致
    
    for dataset_name in datasets:
        print(f"\n{'='*80}")
        print(f"开始预测数据集: {dataset_name}")
        print(f"{'='*80}")
        predict(dataset_name, model_name)
        # 清理显存，防止溢出
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    print("\n🎉 所有数据集预测完成！")
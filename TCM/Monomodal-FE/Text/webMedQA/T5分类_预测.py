import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5Tokenizer, MT5ForConditionalGeneration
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

# 自定义MT5分类模型（和训练代码保持一致）
class MT5ForClassification(nn.Module):
    def __init__(self, model_path, num_labels):
        super().__init__()
        # 加载MT5基础模型
        self.mt5 = MT5ForConditionalGeneration.from_pretrained(
            model_path,
            ignore_mismatched_sizes=True
        )
        
        # 自定义分类头
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.mt5.config.d_model, num_labels)
        
        # 保存配置
        self.num_labels = num_labels
        self.config = self.mt5.config

    def forward(self, input_ids, attention_mask=None, labels=None):
        # 获取MT5编码器的最后一层隐藏状态
        outputs = self.mt5.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # 取<s> token（MT5的bos_token）的隐藏状态作为句子表征
        cls_hidden = outputs.last_hidden_state[:, 0, :]
        cls_hidden = self.dropout(cls_hidden)
        
        # 分类预测
        logits = self.classifier(cls_hidden)
        
        # 计算损失（预测时用不到，保留以兼容训练逻辑）
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)
        
        return {"loss": loss, "logits": logits}


def predict(dataset_name, model_name):
    # 1. 路径配置（完全适配训练代码的路径规范）
    # 数据集根路径（和训练代码一致）
    test_file = f'/home/zhangxiaohan/Text/Datasets/{dataset_name}/test_data_cleaned.json'
    # T5模型保存路径（和训练代码输出目录一致）
    model_dir = f'/home/zhangxiaohan/Text/webMedQA/zhangxiaohan/results/{model_name}'
    label_encoder_path = os.path.join(model_dir, "label_encoder.joblib")
    # 预测结果输出路径（按数据集分类保存）
    output_file = os.path.join(model_dir, f"{dataset_name}_predictions_with_metrics.json")

    # 检查测试文件是否存在
    if not os.path.exists(test_file):
        print(f"❌ Test file not found: {test_file}")
        return

    # 2. 加载测试数据
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    test_df = pd.DataFrame(test_data)

    # 3. 文本拼接（和训练时保持完全一致）
    test_df['text'] = test_df['ques_title'] + " " + test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')
    # 提取原始标签文本（避免重新fit LabelEncoder）
    test_df['label_text'] = test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # 4. 加载/初始化LabelEncoder（核心：复用训练时的编码器）
    if os.path.exists(label_encoder_path):
        label_encoder = joblib.load(label_encoder_path)
        print(f"✅ Loaded LabelEncoder from {label_encoder_path}")
        print(f"Classes for {dataset_name}: {label_encoder.classes_}")
    else:
        print(f"⚠️ Warning: LabelEncoder file not found for {dataset_name}, using manual class order")
        label_encoder = LabelEncoder()
        # 手动指定类别（必须和训练时一致）
        classes = np.array(['儿科', '内科', '外科', '妇产科'])
        label_encoder.classes_ = classes
        print(f"Manual classes set for {dataset_name}: {label_encoder.classes_}")

    # 过滤异常标签（避免transform报错）
    test_df['label_text'] = test_df['label_text'].apply(
        lambda x: x if x in label_encoder.classes_ else '内科'  # 异常标签默认映射到内科
    )
    # 转换为数字标签（用于计算指标）
    true_label_ids = label_encoder.transform(test_df['label_text']).tolist()
    class_names = label_encoder.classes_.tolist()
    num_labels = len(class_names)

    # 5. 加载MT5 Tokenizer和自定义分类模型（核心适配）
    try:
        # 加载Tokenizer（和训练时参数一致）
        tokenizer = T5Tokenizer.from_pretrained(model_dir)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        tokenizer.model_max_length = 512
        
        # 加载自定义MT5分类模型
        model = MT5ForClassification(
            '/home/sharing/disk1/CM/mt5-base',  # 基础模型路径（和训练一致）
            num_labels=num_labels
        )
        # 加载训练好的模型权重
        model_weight_path = os.path.join(model_dir, "mt5_classification_model.pt")
        if os.path.exists(model_weight_path):
            model.load_state_dict(torch.load(model_weight_path, map_location=device))
            print(f"✅ Loaded MT5 model weights from {model_weight_path}")
        else:
            print(f"❌ MT5 model weights not found at {model_weight_path}")
            return
        
        model.to(device)
        model.eval()  # 设置评估模式
        print(f"✅ Loaded MT5 model and tokenizer for {dataset_name} successfully")
    except Exception as e:
        print(f"❌ Failed to load model/tokenizer for {dataset_name}: {e}")
        return

    # 6. 预测函数（逐样本预测+进度条+异常处理）
    def predict_texts(texts):
        predictions = []
        pred_label_ids = []  # 保存数字标签用于指标计算
        for idx, text in tqdm(enumerate(texts), desc=f"Predicting {dataset_name}", total=len(texts), unit="sample"):
            try:
                # 分词（和训练时参数完全一致）
                inputs = ['医疗文本分类：' + text]  # 保持训练时的提示词
                encodings = tokenizer(
                    inputs, 
                    padding="max_length", 
                    truncation=True, 
                    return_tensors='pt', 
                    max_length=512
                ).to(device)
                
                with torch.no_grad():  # 关闭梯度，节省显存
                    outputs = model(
                        input_ids=encodings['input_ids'],
                        attention_mask=encodings['attention_mask']
                    )
                    logits = outputs["logits"]
                    predicted_label_id = torch.argmax(logits, dim=-1).item()
                    # 转回标签文本
                    predicted_label_text = label_encoder.inverse_transform([predicted_label_id])[0]
                    
                    predictions.append(predicted_label_text)
                    pred_label_ids.append(predicted_label_id)
            except Exception as e:
                print(f"\n❌ Error predicting sample {idx} for {dataset_name}: {e}")
                predictions.append("未知")
                pred_label_ids.append(-1)  # 异常样本标记
        
        return predictions, pred_label_ids

    # 7. 执行预测
    test_texts = test_df['text'].tolist()
    predictions, pred_label_ids = predict_texts(test_texts)

    # 8. 过滤异常样本（仅计算有效预测的指标）
    valid_indices = [i for i, pid in enumerate(pred_label_ids) if pid != -1]
    if not valid_indices:
        print(f"❌ No valid predictions for {dataset_name}, skip metrics calculation")
        return
    
    # 筛选有效数据
    valid_true_ids = [true_label_ids[i] for i in valid_indices]
    valid_pred_ids = [pred_label_ids[i] for i in valid_indices]

    # 9. 计算完整评估指标（acc/pre/recall/f1）
    # 9.1 整体指标（宏平均/微平均/加权平均）
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        valid_true_ids, valid_pred_ids, average='macro', zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        valid_true_ids, valid_pred_ids, average='weighted', zero_division=0
    )
    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
        valid_true_ids, valid_pred_ids, average='micro', zero_division=0
    )
    
    # 9.2 每个类别的详细指标
    class_metrics = precision_recall_fscore_support(
        valid_true_ids, valid_pred_ids, average=None, zero_division=0
    )
    class_detail = {}
    for i, cls in enumerate(class_names):
        class_detail[cls] = {
            "precision": round(class_metrics[0][i], 4),
            "recall": round(class_metrics[1][i], 4),
            "f1": round(class_metrics[2][i], 4),
            "support": int(class_metrics[3][i])  # 该类别样本数
        }
    
    # 9.3 准确率
    correct = sum([1 for t, p in zip(valid_true_ids, valid_pred_ids) if t == p])
    accuracy = correct / len(valid_true_ids) if len(valid_true_ids) > 0 else 0

    # 10. 生成sklearn官方分类报告
    cls_report = classification_report(
        valid_true_ids, 
        valid_pred_ids, 
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )

    # 11. 整理结果（包含所有关键信息）
    output_data = {
        "dataset_name": dataset_name,
        "model_name": model_name,
        "model_path": model_dir,
        "predict_time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_samples": len(test_texts),
        "valid_samples": len(valid_true_ids),
        "invalid_samples": len(test_texts) - len(valid_true_ids),
        # 整体核心指标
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
        # 每个类别的详细指标
        "class_detail_metrics": class_detail,
        # sklearn完整分类报告
        "classification_report": cls_report,
        # 原始预测结果
        "predictions": predictions,
        "true_labels_text": test_df['label_text'].tolist(),
        "true_labels_id": true_label_ids,
        "predicted_labels_id": pred_label_ids,
        "classes": class_names,
        "raw_texts_sample": test_texts[:50]  # 保存前50条文本，避免文件过大
    }

    # 12. 保存预测结果（确保目录存在）
    os.makedirs(model_dir, exist_ok=True)
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=4)
        print(f"\n✅ Predictions for {dataset_name} saved to: {output_file}")
    except Exception as e:
        print(f"❌ Failed to save predictions for {dataset_name}: {e}")
        return

    # 13. 打印关键指标（直观展示）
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


# 批量预测数据集
if __name__ == "__main__":
    # 数据集列表（按需调整）
    datasets = ['webMedQA']  # 可添加'山大数据集'
    model_name = 'T5-base'  # 必须和训练代码的模型目录名一致
    
    # 逐个预测每个数据集
    for dataset_name in datasets:
        print(f"\n{'='*80}")
        print(f"开始预测数据集: {dataset_name}")
        print(f"{'='*80}")
        predict(dataset_name, model_name)
    
    print("\n🎉 所有数据集预测完成！")
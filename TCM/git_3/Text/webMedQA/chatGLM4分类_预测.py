import json
import pandas as pd
import os
import numpy as np
from tqdm import tqdm
from zhipuai import ZhipuAI
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, precision_recall_fscore_support, accuracy_score

# 设备设置
client = ZhipuAI(api_key="0ddb2d3daa584559b7c7583d1ddf4b80.E0Y3A9ONDOe0nEzQ")  # 你的APIKey

def predict_with_chatglm_api(dataset_name, model_name):
    # ========== 1. 路径配置【优化】生成 metrics 格式文件 ==========
    test_file = os.path.join('/home/zhangxiaohan/Text/Datasets/webMedQA/test_data_cleaned.json')
    output_dir = os.path.join('/home/zhangxiaohan/Text/webMedQA/zhangxiaohan/results', model_name)
    output_file = os.path.join(output_dir, f"{dataset_name}_predictions_with_metrics.json")

    os.makedirs(output_dir, exist_ok=True)

    # ========== 2. 加载数据+文本拼接【完全对齐本地模型】 ==========
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    test_df = pd.DataFrame(test_data)
    test_df['text'] = test_df['ques_title'] + " " + test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # ========== 3. 真实标签处理【和本地模型100%一致】 ==========
    test_df['label_text'] = test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else x)
    labels = sorted(test_df['label_text'].unique().tolist())
    class_names = labels  # 标准标签列表

    # 标签编码（用于计算指标）
    label_encoder = LabelEncoder()
    true_label_ids = label_encoder.fit_transform(test_df['label_text']).tolist()

    # ========== 4. 预测函数【保留原优化】 ==========
    def predict(texts):
        predictions = []
        pred_label_ids = []  # 新增：存储编码后的预测标签ID
        labels_str = ", ".join(labels)

        for text in tqdm(texts, desc="Predicting", unit="text"):
            prompt = f"""任务要求：根据以下医疗问题与医生的回答，依据症状、诊断、治疗建议，选择最合适的科室。
约束规则：1.必须从以下{len(labels)}个科室中选择唯一答案，无其他选项；2.输出内容只能是科室名称本身，无任何多余文字、标点、空格；3.严禁解释、严禁补充说明、严禁输出无关内容。
可选科室列表：{labels_str}
医疗文本内容：{text}
你的最终答案："""

            try:
                response = client.chat.completions.create(
                    model="glm-4-plus",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.01,
                    max_tokens=10,
                )
                predicted_text = response.choices[0].message.content
                predicted_label = predicted_text.strip()
                
                # 严格校验+兜底策略
                if predicted_label not in labels:
                    predicted_label = "其他" if "其他" in labels else labels[0]
                
                # 编码预测标签 + 修复点1：强制转Python原生int，解决numpy.int64问题
                predicted_label_id = int(label_encoder.transform([predicted_label])[0])

                predictions.append(predicted_label)
                pred_label_ids.append(predicted_label_id)
            except Exception as e:
                print(f"\n⚠️ API 调用失败: {e}")
                # 异常情况：标签编码为 -1，文本标签为 "其他"
                predictions.append("其他")
                pred_label_ids.append(-1)

        return predictions, pred_label_ids

    # ========== 5. 执行预测 ==========
    test_texts = test_df['text'].tolist()
    predictions, pred_label_ids = predict(test_texts)

    # ========== 6. 过滤异常样本（和本地模型一致） ==========
    valid_indices = [i for i, pid in enumerate(pred_label_ids) if pid != -1]
    if not valid_indices:
        print("❌ No valid predictions to calculate metrics")
        output_data = {
            "model_path": "ChatGLM-API (glm-4-plus)",
            "predict_time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_samples": len(test_texts),
            "valid_samples": 0,
            "invalid_samples": len(test_texts),
            "error": "No valid predictions",
            "predictions": predictions,
            "true_labels": test_df['label_text'].tolist(),
            "labels": class_names
        }
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=4)
        print(f"✅ Predictions saved to: {output_file}")
        return

    # 筛选有效数据
    valid_true_ids = [true_label_ids[i] for i in valid_indices]
    valid_pred_ids = [pred_label_ids[i] for i in valid_indices]

    # ========== 7. 核心新增：计算完整评估指标 ==========
    # 整体指标
    accuracy = accuracy_score(valid_true_ids, valid_pred_ids)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        valid_true_ids, valid_pred_ids, average='macro', zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        valid_true_ids, valid_pred_ids, average='weighted', zero_division=0
    )
    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
        valid_true_ids, valid_pred_ids, average='micro', zero_division=0
    )

    # 各科室详细指标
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
                "support": int(class_metrics[3][i])  # 修复点2：强制转Python原生int
            }
        else:
            class_detail[cls] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}

    # 完整分类报告 + 修复点3：对classification_report的int64全部转原生int
    cls_report = classification_report(
        valid_true_ids, valid_pred_ids, target_names=class_names,
        zero_division=0, output_dict=True
    )
    # 递归处理classification_report里的numpy类型，全部转为Python原生类型
    def convert_numpy_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_numpy_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(v) for v in obj]
        else:
            return obj
    cls_report = convert_numpy_types(cls_report)

    # ========== 8. 保存结果【修复点4：true_label_ids/pred_label_ids 确保都是原生int】 ==========
    output_data = {
        "model_path": "ChatGLM-API (glm-4-plus)",
        "predict_time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_samples": len(test_texts),
        "valid_samples": len(valid_true_ids),
        "invalid_samples": len(test_texts) - len(valid_true_ids),
        # 整体指标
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
        # 各科室详细指标
        "class_detail_metrics": class_detail,
        "classification_report": cls_report,
        # 基础结果
        "predictions": predictions,
        "true_labels": test_df['label_text'].tolist(),
        "predicted_label_ids": [int(x) for x in pred_label_ids],  # 全量转原生int
        "true_label_ids": [int(x) for x in true_label_ids],      # 全量转原生int
        "classes": class_names,
        "raw_texts": test_texts[:100]  # 保存前100条原始文本（便于调试）
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=4)

    # ========== 9. 打印关键指标 ==========
    print(f"\n✅ Predictions with metrics saved to: {output_file}")
    print("\n" + "="*50)
    print("📊 ChatGLM-API 核心评估指标（整体）")
    print("="*50)
    print(f"准确率 (Accuracy): {accuracy:.4f}")
    print(f"宏平均精确率 (Precision Macro): {precision_macro:.4f}")
    print(f"宏平均召回率 (Recall Macro): {recall_macro:.4f}")
    print(f"宏平均F1值 (F1 Macro): {f1_macro:.4f}")
    print(f"加权平均F1值 (F1 Weighted): {f1_weighted:.4f}")

    print("\n" + "="*50)
    print("📈 各科室详细指标（前10个科室）")
    print("="*50)
    for i, (cls, metrics) in enumerate(list(class_detail.items())[:10]):
        print(f"\n【{cls}】")
        print(f"  样本数 (Support): {metrics['support']}")
        print(f"  精确率 (Precision): {metrics['precision']}")
        print(f"  召回率 (Recall): {metrics['recall']}")
        print(f"  F1值 (F1): {metrics['f1']}")

# ========== 批量执行预测 ==========
if __name__ == "__main__":
    datasets = ['webMedQA']
    model_name = 'chatGLM-API'

    for dataset in datasets:
        print(f"\n{'='*80}\n开始预测数据集：{dataset} | 模型：{model_name}")
        print('='*80)
        predict_with_chatglm_api(dataset, model_name)

print("\n🎉 所有数据集预测完成！")
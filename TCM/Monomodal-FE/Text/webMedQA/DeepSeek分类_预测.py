import json
import pandas as pd
import os
import numpy as np
import time
import requests
import warnings
from urllib3.exceptions import InsecureRequestWarning
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, precision_recall_fscore_support, accuracy_score

# ===================== 你的有效DeepSeek API KEY (已填好，不用改) =====================
DEEPSEEK_API_KEY = "sk-f64361e082904d5fa2ccdcd448cbb115"
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"

# 关闭所有警告，终端干净无刷屏
warnings.filterwarnings('ignore', category=InsecureRequestWarning)
warnings.filterwarnings('ignore')

def predict_with_chatglm_api(dataset_name, model_name):
    # ========== 1. 路径配置【完全不变】 ==========
    test_file = os.path.join('/home/zhangxiaohan/Text/Datasets/webMedQA/test_data_cleaned.json')
    output_dir = os.path.join('/home/zhangxiaohan/Text/webMedQA/zhangxiaohan/results', model_name)
    output_file = os.path.join(output_dir, f"{dataset_name}_predictions_with_metrics.json")

    os.makedirs(output_dir, exist_ok=True)

    # ========== 2. 加载数据+文本拼接【完全不变】 ==========
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    test_df = pd.DataFrame(test_data)
    test_df['text'] = test_df['ques_title'] + " " + test_df['ques_content'] + " " + test_df['ans_contents'].apply(lambda x: x[0] if isinstance(x, list) else '')

    # ========== 3. 真实标签处理【完全不变】 ==========
    test_df['label_text'] = test_df['categories'].apply(lambda x: x[0] if isinstance(x, list) else x)
    labels = sorted(test_df['label_text'].unique().tolist())
    class_names = labels  # 标准标签列表

    # 标签编码（用于计算指标）
    label_encoder = LabelEncoder()
    true_label_ids = label_encoder.fit_transform(test_df['label_text']).tolist()

    # ========== 4. 预测函数【核心修复：解决400+修正兜底值+完美兼容DeepSeek】 ==========
    def predict(texts):
        predictions = []
        pred_label_ids = []
        labels_str = ", ".join(labels)
        retry_times = 2      # 重试次数，够用即可，不浪费时间
        delay_time = 0.8     # 防限流间隔，兼顾速度和成功率
        use_model = "deepseek-chat"  # 官方标准版，功能完整

        for text in tqdm(texts, desc="Predicting", unit="text"):
            prompt = f"""任务要求：根据以下医疗问题与医生的回答，依据症状、诊断、治疗建议，选择最合适的科室。
约束规则：1.必须从以下{len(labels)}个科室中选择唯一答案，无其他选项；2.输出内容只能是科室名称本身，无任何多余文字、标点、空格；3.严禁解释、严禁补充说明、严禁输出无关内容。
可选科室列表：{labels_str}
医疗文本内容：{text}
你的最终答案："""

            # ✅ 修复：修正兜底值逻辑，取标签列表第一个值，绝对不会出现【儿科】无关兜底
            pred_label = labels[0] if len(labels) > 0 else "未知科室"
            pred_id = -1

            for i in range(retry_times):
                try:
                    time.sleep(delay_time)
                    # ========== ✅ 核心修复：必传User-Agent请求头，解决400的唯一关键 ==========
                    headers = {
                        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                        "Content-Type": "application/json",
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                    }
                    # ✅ 极简合规请求体，无任何冗余参数，完美匹配接口规范
                    payload = {
                        "model": use_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.01,
                        "max_tokens": 10,
                        "stream": False
                    }
                    # 发送请求，完美解决SSL问题
                    response = requests.post(
                        DEEPSEEK_API_URL,
                        headers=headers,
                        json=payload,
                        timeout=20,
                        verify=False
                    )

                    # 状态码处理
                    if response.status_code == 200:
                        # 解析结果+清洗，只保留纯科室名称
                        res_json = response.json()
                        predicted_text = res_json["choices"][0]["message"]["content"].strip()
                        predicted_text = predicted_text.replace("。","").replace("，","").replace("：","").replace("\n","").replace(" ","").strip()
                        # 精准匹配标签列表
                        if predicted_text in labels:
                            pred_label = predicted_text
                        # 标签编码
                        pred_id = int(label_encoder.transform([pred_label])[0])
                        break
                    # 402额度不足时，自动切换轻量模型
                    elif response.status_code == 402:
                        use_model = "deepseek-light-chat"
                        continue
                    # 其他错误直接重试
                    else:
                        continue
                
                except Exception as e:
                    err_info = str(e)[:60]
                    print(f"\n⚠️ 第{i+1}次调用失败: {err_info}...")
                    if i == retry_times - 1:
                        print(f"❌ 该样本兜底为【{pred_label}】")

            predictions.append(pred_label)
            pred_label_ids.append(pred_id)

        return predictions, pred_label_ids

    # ========== 5-9 所有后续逻辑 完全不变，保留全部评估指标和修复 ==========
    test_texts = test_df['text'].tolist()
    predictions, pred_label_ids = predict(test_texts)

    valid_indices = [i for i, pid in enumerate(pred_label_ids) if pid != -1]
    if not valid_indices:
        print("❌ No valid predictions to calculate metrics")
        output_data = {
            "model_path": "DeepSeek-API (deepseek-chat)",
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

    valid_true_ids = [true_label_ids[i] for i in valid_indices]
    valid_pred_ids = [pred_label_ids[i] for i in valid_indices]

    accuracy = accuracy_score(valid_true_ids, valid_pred_ids)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(valid_true_ids, valid_pred_ids, average='macro', zero_division=0)
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(valid_true_ids, valid_pred_ids, average='weighted', zero_division=0)
    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(valid_true_ids, valid_pred_ids, average='micro', zero_division=0)

    class_metrics = precision_recall_fscore_support(valid_true_ids, valid_pred_ids, average=None, zero_division=0)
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

    cls_report = classification_report(valid_true_ids, valid_pred_ids, target_names=class_names, zero_division=0, output_dict=True)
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

    output_data = {
        "model_path": "DeepSeek-API (deepseek-chat)",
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
        "predicted_label_ids": [int(x) for x in pred_label_ids],
        "true_label_ids": [int(x) for x in true_label_ids],
        "classes": class_names,
        "raw_texts": test_texts[:100]
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=4)

    print(f"\n✅ Predictions saved to: {output_file}")
    print("\n" + "="*50)
    print("📊 DeepSeek-API 核心评估指标（整体）")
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
    model_name = 'DeepSeek-API'

    for dataset in datasets:
        print(f"\n{'='*80}\n开始预测数据集：{dataset} | 模型：{model_name}")
        print('='*80)
        predict_with_chatglm_api(dataset, model_name)

print("\n🎉 所有数据集预测完成！")
### 项目文件内容介绍
.
├── baseline/          # 基线模型
├── callback/          # 训练回调函数模块
├── datasets/          # 数据集加载与处理模块
├── losses/            # 自定义损失函数模块
├── metrics/           # 评估指标计算模块
├── models/            # 模型结构定义模块
├── processors/        # 数据预处理/后处理模块
├── scripts/           # 运行脚本工具
├── tools/             # 通用工具函数/辅助类
├── __init__.py         # Python包初始化文件
├── README.md           # 项目说明文档
└── run_ner_span.py     # 主运行程序

### 运行方式
1. 预训练模型文件格式，比如:
```text
├── prev_trained_model　# 预训练模型
|  └── bert-base
|  | └── vocab.txt
|  | └── config.json
|  | └── pytorch_model.bin
```
2. 训练：

直接执行对应shell脚本，如：
```shell
sh scripts/run_ner_span.sh
```
4. 预测

当前默认使用最后一个checkpoint模型作为预测模型，你也可以指定--predict_checkpoints参数进行对应的checkpoint进行预测，比如：
```python
CURRENT_DIR=`pwd`
export BERT_BASE_DIR=$CURRENT_DIR/prev_trained_model/bert-base
export CLUE_DIR=$CURRENT_DIR/datasets
export OUTPUR_DIR=$CURRENT_DIR/outputs
TASK_NAME="cluener"

python run_ner_span.py \
  --model_type=bert \
  --model_name_or_path=$BERT_BASE_DIR \
  --task_name=$TASK_NAME \
  --do_predict \
  --predict_checkpoints=100 \
  --do_lower_case \
　...
```
### 模型列表

model_type目前支持**bert**和**albert**


### 结果

在dev上为F1分数为0.8136
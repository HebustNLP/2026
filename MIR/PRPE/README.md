1. 数据集地址
    https://drive.google.com/drive/folders/1nCkhkz72F6ucseB73XVbqCaDG-pjhpSS
2. 运行代码
    cd PRPE
    pip install -e .
    CUDA_VISIBLE_DEVICES=0 llamafactory-cli train examples/finetune/qwen2_5_omni_mintrec2_infer.yaml
3. 注意
    该框架基于llamafactory框架构建，具体介绍可以参考：https://github.com/hiyouga/LLaMAFactory
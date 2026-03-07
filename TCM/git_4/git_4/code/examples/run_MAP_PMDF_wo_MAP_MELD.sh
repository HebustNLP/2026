#!/usr/bin/bash

# 针对MELD数据集运行MAP_PMDF_wo_MAP方法的脚本（修复换行和参数格式）
for seed in 0 1 2 3 4 5 6 7 8 9
do
    # 简化嵌套循环（原多层循环无实际意义，保留可扩展结构）
    method="map_pmdf_wo_map"
    text_backbone="bert-base-uncased"
    
    # 关键：python命令的所有参数必须在同一行，或用\正确换行（无多余空格/换行）
    python run.py \
    --logger_name "${method}" \
    --dataset "MELD" \
    --method "${method}" \
    --tune \
    --train \
    --save_results \
    --seed "${seed}" \
    --gpu_id "0" \
    --text_backbone "${text_backbone}" \
    --config_file_name "MAP_PMDF_wo_MAP" \
    --results_file_name "results_MAP_PMDF_wo_MAP_MELD.csv"
done
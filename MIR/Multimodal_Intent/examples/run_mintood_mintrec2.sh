#!/usr/bin bash

for dataset in 'MIntRec2.0'
do
    for seed in 0 1 2 3 4
    do
        python run.py \
        --dataset $dataset \
        --logger_name 'mintood' \
        --method 'mintood' \
        --data_mode 'multi-class' \
        --tune \
        --train \
        --save_results \
        --seed $seed \
        --gpu_id '1' \
        --video_feats_path 'swin_roi.pkl' \
        --audio_feats_path 'wavlm_feats.pkl' \
        --text_backbone 'bert-base-uncased' \
        --config_file_name 'mintood_mintrec2' \
        --results_file_name 'results_mintood_mintrec2.csv'
    done
done
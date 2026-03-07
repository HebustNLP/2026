#!/usr/bin bash

for dataset in 'MELD-DA'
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
        --gpu_id '0' \
        --video_feats_path 'swin_feats.pkl' \
        --audio_feats_path 'wavlm_feats.pkl' \
        --text_backbone 'bert-base-uncased' \
        --config_file_name 'mintood_meld_da' \
        --results_file_name 'results_mintood_meld_da.csv'
    done
done
#!/usr/bin/bash

for seed in 0 1 2 3 4
do
    for method in 'mvcl_daf' 
    do
        for text_backbone in 'bert-large-uncased'
        do
            python run.py \
            --dataset 'IEMOCAP-DA' \
            --logger_name ${method} \
            --method ${method} \
            --tune \
            --train \
            --save_results \
            --seed $seed \
            --gpu_id '1' \
            --text_backbone $text_backbone \
            --video_feats_path 'swin_feats.pkl' \
            --audio_feats_path 'wavlm_feats.pkl' \
            --config_file_name mvcl_daf_iemocap_da \
            --results_file_name "results_mvcl_daf_iemocap_da.csv"
        done
    done
done
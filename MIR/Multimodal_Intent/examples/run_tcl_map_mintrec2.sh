#!/usr/bin/bash

for seed in 0 1 2 3 4
do
    for method in 'tcl_map' 
    do
        for text_backbone in 'bert-base-uncased'
        do
            python run.py \
            --dataset 'MIntRec2.0' \
            --logger_name ${method} \
            --method ${method} \
            --tune \
            --train \
            --save_results \
            --seed $seed \
            --gpu_id '0' \
            --text_backbone $text_backbone \
            --video_feats_path "swin_roi.pkl"\
            --audio_feats_path "wavlm_feats.pkl"\
            --config_file_name "tcl_map_mintrec2" \
            --results_file_name "results_tcl_map_mintec2.csv"
        done
    done
done
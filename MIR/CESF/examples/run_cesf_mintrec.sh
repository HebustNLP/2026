#!/usr/bin bash

for dataset in 'MIntRec'
do
    for seed in 0 1 2 3 4
    do
        python run.py \
        --dataset $dataset \
        --logger_name 'cesf' \
        --method 'cesf' \
        --tune \
        --train \
        --save_results \
        --seed $seed \
        --gpu_id '1' \
        --video_feats_path 'video_feats.pkl' \
        --audio_feats_path 'audio_feats.pkl' \
        --text_backbone 'bert-large-uncased' \
        --config_file_name 'cesf_mintrec' \
        --results_file_name 'results_cesf_mintrec.csv'
    done
done
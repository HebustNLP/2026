#!/usr/bin bash

for dataset in 'IEMOCAP-DA'
do
    for seed in 0 1 2 3 4
    do
        python run.py \
        --dataset $dataset \
        --logger_name 'sdif_da' \
        --method 'sdif_da' \
        --data_mode 'multi-class' \
        --tune \
        --train \
        --save_results \
        --seed $seed \
        --gpu_id '0' \
        --video_feats_path 'swin_feats.pkl' \
        --audio_feats_path 'wavlm_feats.pkl' \
        --text_backbone 'bert-base-uncased' \
        --config_file_name 'sdif_da_iemocap_da' \
        --results_file_name 'results_sdif_da_iemocap_da.csv'
    done
done
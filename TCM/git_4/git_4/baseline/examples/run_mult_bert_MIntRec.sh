#!/usr/bin/bash

# dataset: MIntRec
# ood_dataset: TED-OOD MIntRec-OOD
# method: mmood, text, misa, mag_bert, mmim(*)
# ood_detection_method: ma, residual, energy, msp, maxlogit, vim
# texr_backbone: bert-base-uncased

#for seed in 5 6 7 8 9
for seed in 0 1 2 3 4 5 6 7 8 9
do
    for method in 'mult_bert' 
    do
        for text_backbone in 'bert-base-uncased'
        do
            python run.py \
            --dataset 'MIntRec' \
            --logger_name ${method}_${ood_detection_method} \
            --method ${method}\
            --tune \
            --train \
            --save_results \
            --seed $seed \
            --gpu_id '0' \
            --text_backbone $text_backbone \
            --config_file_name $method \
            --results_file_name "results_mult_bert_MIntRec.csv"
        done
    done
done
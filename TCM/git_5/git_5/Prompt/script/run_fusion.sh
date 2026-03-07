for tv in 1111 2222 3333 4444 5555 6666 7777 8888 9999 0000
do
    for seed in 0 1 2 3 4 5 6 7 8 9
    do
        python ../main.py\
        --train_version $tv\
        --seed $seed\
        --result_dir 'result'\
        --fusion_method 'pmdf'\
        --dataset 'meld'
    done
done
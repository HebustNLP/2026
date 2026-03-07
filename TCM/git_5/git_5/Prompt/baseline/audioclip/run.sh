for tv in 1111 2222 5555 7777 9999
do
    for seed in 0 1 2 3 4 5 6 7 8 9
    do
        python main.py\
        --train_version $tv\
        --seed $seed\
        --dataset 'mintrec'\
        --wait_patience 5
    done
done
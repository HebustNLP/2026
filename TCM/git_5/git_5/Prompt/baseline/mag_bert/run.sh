for tv in 2222 5555 6666 7777 8888
do
    for seed in 0 1 2 3 4 5 6 7 8 9
    do
        python main.py\
        --train_version $tv\
        --seed $seed\
        --dataset 'meld'
    done
done
for tv in 1111 2222 3333 4444 7777
do
    for seed in 0 1 2 3 4 5 6 7 8 9
    do
        python main.py\
        --train_version $tv\
        --seed $seed\
        --dataset 'meld'
    done
done
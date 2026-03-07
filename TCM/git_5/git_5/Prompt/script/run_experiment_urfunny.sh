for dataset in urfunny
do   
    for tv in 0 4444 5555 6666 7777 8888 9999
    do
        for seed in 0 1 2 3 4 5 6 7 8 9
        do
            python ../main.py\
            --train_version $tv\
            --seed $seed\
            --result_dir 'result'\
            --no_audio\
            --no_video\
            --dataset $dataset
        done
        for seed in 0 1 2 3 4 5 6 7 8 9
        do
            python ../main.py\
            --train_version $tv\
            --seed $seed\
            --result_dir 'result'\
            --no_audio\
            --dataset $dataset
        done
        for seed in 0 1 2 3 4 5 6 7 8 9
        do
            python ../main.py\
            --train_version $tv\
            --seed $seed\
            --result_dir 'result'\
            --no_video\
            --dataset $dataset
        done
        for seed in 0 1 2 3 4 5 6 7 8 9
        do
            python ../main.py\
            --train_version $tv\
            --seed $seed\
            --result_dir 'result'\
            --dataset $dataset
        done
    done
done
1. 数据集地址
    https://drive.google.com/drive/folders/1nCkhkz72F6ucseB73XVbqCaDG-pjhpSS
2. 运行代码
    cd Multimodal_Intent
    conda create --name intent python=3.9
    conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.7 -c pytorch -c nvidia
    pip install -r requirements.txt
    sh examples/run_mag_bert_mintrec.sh
3. 注意
    该框架基于MIntRec框架，具体介绍可以参考：https://github.com/thuiar/MIntRec
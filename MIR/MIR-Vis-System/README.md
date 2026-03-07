1. 上传视频
    可以选择数据集的测试集视频或自己录制视频上传(目前只支持英文版本)
2. 运行代码
    cd CESF
    conda create --name platform python=3.9
    conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.7 -c pytorch -c nvidia
    pip install -r requirements.txt
    cd backend
    python app.py
    cd fronted
    npm run dev
3. 注意
    由于模型权重太大,目前先删除,可以自己运行代码保存CDPR或CESF等模型权重,放到weights里面即可
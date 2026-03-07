
pretrained_models_path = {
    'bert-base-uncased': '/home/sharing/disk1/models/bert-base-uncased',
    'bert-large-uncased':'/home/sharing/disk1/models/bert-large-uncased',
}

video_feats_map = {
    'video_feats.pkl': 'resnet-50', # mintrec
    'swin_roi.pkl': 'swin-roi',     # mintrec2
    'swin_feats.pkl': 'swin-full',  # iemocap-da meld-da
    'raw_video_features_5.pkl': 'raw_video',
}

audio_feats_map = {
    'wavlm_feats.pkl': 'wavlm',     # mintrec2 iemocap-da meld-da
    'audio_feats.pkl': 'wav2vec2',  # mintrec
    'audio_imagebind.pkl': 'raw_audio', 
}

feat_dims = {
    'text': {
        'bert-base-uncased': 768,
        'bert-large-uncased': 1024
    },
    'video': {
        'resnet-50': 256,
        'swin-roi': 256,
        'swin-full': 1024,
        'raw_video': 768,    
    },
    'audio': {
        'wavlm': 768,
        'wav2vec2': 768,
        'raw_audio': 768,
    }
}
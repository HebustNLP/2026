'''
templates
'''

#mintrec
mintrec_config = {
    'label_list': [
        'Complain', 'Praise', 'Apologise', 'Thank', 'Criticize', 
        'Agree', 'Taunt', 'Flaunt', 
        'Joke', 'Oppose', 
        'Comfort', 'Care', 'Inform', 'Advise', 'Arrange', 'Introduce', 'Leave', 
        'Prevent', 'Greet', 'Ask for help' 
        ],
    'label_map': {
        'Complain': 'Complain', 'Praise': 'Praise', 'Apologise': 'Apologize', 'Thank': 'Thank',
        'Criticize': 'Blame', 
        'Agree': 'Agree', 'Taunt': 'Taunting', 'Flaunt': 'Show', 
        'Joke': 'Joke', 'Oppose': 'Oppose', 
        'Comfort': 'Comfort', 'Care': 'Care', 'Inform': 'Inform',
        'Advise': 'Advise', 'Arrange': 'Arrange', 'Introduce': 'Introduce', 'Leave': 'Leave', 
        'Prevent': 'Prevent', 'Greet': 'Greet', 'Ask for help': 'Appeal' 
    },
    'template_t': {
        'content': ['[CLS] The speaker says: "', '". The speaker is going to [MASK]. [SEP]'],
        'map': [0, 't', 1],
        'length': 16,
        'label_mask': -3
    },
    'template_vt': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is going to [MASK]. [SEP]'],
        'map': [0, 'v', 1, 't', 2],
        'length': 17,
        'label_mask': -3
    },
    'template_at': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is going to [MASK]. [SEP]'],
        'map': [0, 'a', 1, 't', 2],
        'length': 17,
        'label_mask': -3
    },
    'template_avt': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is going to [MASK]. [SEP]'],
        'map':[0, 'v', 'a', 1, 't', 2],
        'length': 17,
        'label_mask': -3
    },
    'template_avt_prompt': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is going to [MASK]. [SEP]'],
        'map':[0, 'p', 'v', 'a', 1, 't', 2],
        'length': 17,
        'label_mask': -3,
        'start_token': 1
    },
    'template_fusion': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is going to [MASK]. [SEP]'],
        'map':[0, 'f', 1, 't', 2],
        'length': 17,
        'label_mask': -3
    },
    'template_fusion_prompt': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is going to [MASK]. [SEP]'],
        'map':[0, 'p', 'f', 1, 't', 2],
        'length': 17,
        'label_mask': -3,
        'start_token': 1 # the index of prompt token in the template
    },
    'max_text_length': 35
}



# mosi
mosi_config = {
    'label_list':['Positive', 'Neutral', 'Negative'],
    'label_map': {
        'Positive': 'Positive', 'Neutral': 'Neutral', 'Negative': 'Negative'
    },
    'template_t': {
        'content': ['[CLS] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 't', 1],
        'length': 14,
        'label_mask': -3
    },
    'template_vt': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The Speaker is [MASK]. [SEP]'],
        'map': [0, 'v', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'template_at': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The Speaker is [MASK]. [SEP]'],
        'map': [0, 'a', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'template_avt': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The Speaker is [MASK]. [SEP]'],
        'map':[0, 'v', 'a', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'template_fusion': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The Speaker is [MASK]. [SEP]'],
        'map': [0, 'f', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'max_text_length': 124
}


# mustard
mustard_config = {
    'label_list': ['sarcastic', 'sincere'],
    'label_map': {'sarcastic': 'sarcastic', 'sincere': 'sincere'},
    'template_t': {
        'content': ['[CLS] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 't', 1],
        'length': 14, 
        'label_mask': -3
    },
    'template_vt': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'v', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'template_at': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'a', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'template_avt': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map':[0, 'v', 'a', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'template_fusion': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'f', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'max_text_length': 95
}


#meld
meld_config = {
    'label_list': ['neutral', 'joy', 'surprise', 'anger', 'sadness', 'disgust', 'fear'],
    'label_map': {
        'neutral': 'neutral', 'joy': 'happy', 'surprise': 'surprised',
        'anger': 'angry', 'sadness': 'sad', 'disgust': 'disgusted', 'fear': 'scared'
    },
    'template_t': {
        'content': ['[CLS] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 't', 1],
        'length': 14,
        'label_mask': -3
    },
    'template_vt': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'v', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'template_at': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'a', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'template_avt': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map':[0, 'v', 'a', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
        'template_fusion': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'f', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'max_text_length': 93
}

#urfunny
urfunny_config = {
    'label_list': ['humorous', 'serious'],
    'label_map': {'humorous': 'humorous', 'serious': 'serious'},
    'template_t': {
        'content': ['[CLS] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 't', 1],
        'length': 14,
        'label_mask': -3
    },
    'template_vt': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'v', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'template_at': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'a', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'template_avt': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map':[0, 'v', 'a', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'template_fusion': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'f', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'max_text_length': 134
}


#mosei
mosei_config = {
    'label_list':['Positive', 'Neutral', 'Negative'],
    'label_map': {
        'Positive': 'Positive', 'Neutral': 'Neutral', 'Negative': 'Negative'
    },
    'template_t': {
        'content': ['[CLS] The speaker says: "', '". The Speaker is [MASK]. [SEP]'],
        'map': [0, 't', 1],
        'length': 14,
        'label_mask': -3
    },
    'template_vt': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The Speaker is [MASK]. [SEP]'],
        'map': [0, 'v', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'template_at': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The Speaker is [MASK]. [SEP]'],
        'map': [0, 'a', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'template_avt': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The Speaker is [MASK]. [SEP]'],
        'map':[0, 'v', 'a', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'template_fusion': {
        'content': ['[CLS]', '[SEP] The speaker says: "', '". The Speaker is [MASK]. [SEP]'],
        'map': [0, 'f', 1, 't', 2],
        'length': 15,
        'label_mask': -3
    },
    'max_text_length': 420
}

configs = {
    'mintrec': mintrec_config,
    'mosi': mosi_config,
    'mustard': mustard_config,
    'meld': meld_config,
    'urfunny': urfunny_config,
    'mosei': mosei_config
}


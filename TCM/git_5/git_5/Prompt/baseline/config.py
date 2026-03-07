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
        'content': ['[CLS] The speaker says: "', '". The speaker is going to ', '. [SEP]'],
        'map': [0, 't', 1, 'l', 2],
        'length': 16,
        'label_mask': -3
    },
    'template_vt': {
        'content': ['[CLS] Video : ', '[SEP] The speaker says: "', '". The speaker is going to [MASK]. [SEP]'],
        'map': [0, 'v', 1, 't', 2],
        'length': 19,
        'label_mask': -3
    },
    'template_at': {
        'content': ['[CLS] Audio : ', '[SEP] The speaker says: "', '". The speaker is going to [MASK]. [SEP]'],
        'map': [0, 'a', 1, 't', 2],
        'length': 19,
        'label_mask': -3
    },
    'template_avt': {
        'content': ['[CLS] Video :', '[SEP] Audio :', '[SEP] The speaker says: "', '". The speaker is going to [MASK]. [SEP]'],
        'map':[0, 'v', 1, 'a', 2, 't', 3],
        'length': 22,
        'label_mask': -3
    },
    'template_fusion': {
        'content': ['[CLS] Fusion: ', '[SEP] The speaker says: "', '". The speaker is going to [MASK]. [SEP]'],
        'map':[0, 'av', 1, 't', 2],
        'length': 19,
        'label_mask': -3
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
        'content': ['[CLS] The speaker says: "', '". Sentiment: ', '. [SEP]'],
        'map': [0, 't', 1, 'l', 2],
        'length': 13,
        'label_mask': -3
    },
    'template_vt': {
        'content': ['[CLS] video : ', '[SEP] The speaker says: "', '". Sentiment: [MASK]. [SEP]'],
        'map': [0, 'v', 1, 't', 2],
        'length': 16,
        'label_mask': -3
    },
    'template_at': {
        'content': ['[CLS] Audio : ', '[SEP] The speaker says: "', '". Sentiment: [MASK]. [SEP]'],
        'map': [0, 'a', 1, 't', 2],
        'length': 16,
        'label_mask': -3
    },
    'template_avt': {
        'content': ['[CLS] Video :', '[SEP] Audio :', '[SEP] The speaker says: "', '". Sentiment: [MASK]. [SEP]'],
        'map':[0, 'v', 1, 'a', 2, 't', 3],
        'length': 19,
        'label_mask': -3
    },
    'template_fusion': {
        'content': ['[CLS] Fusion: ', '[SEP] The speaker says: "', '". Sentiment: [MASK]. [SEP]'],
        'map': [0, 'av', 1, 't', 2],
        'length': 16,
        'label_mask': -3
    },
    'max_text_length': 124
}


# mustrad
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
        'content': ['[CLS] Video : ', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'v', 1, 't', 2],
        'length': 17,
        'label_mask': -3
    },
    'template_at': {
        'content': ['[CLS] Audio : ', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'a', 1, 't', 2],
        'length': 17,
        'label_mask': -3
    },
    'template_avt': {
        'content': ['[CLS] Video :', '[SEP] Audio :', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map':[0, 'v', 1, 'a', 2, 't', 3],
        'length': 20,
        'label_mask': -3
    },
        'template_fusion': {
        'content': ['[CLS] Fusion : ', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'av', 1, 't', 2],
        'length': 17,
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
        'content': ['[CLS] Video : ', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'v', 1, 't', 2],
        'length': 17,
        'label_mask': -3
    },
    'template_at': {
        'content': ['[CLS] Audio : ', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'a', 1, 't', 2],
        'length': 17,
        'label_mask': -3
    },
    'template_avt': {
        'content': ['[CLS] Video :', '[SEP] Audio :', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map':[0, 'v', 1, 'a', 2, 't', 3],
        'length': 20,
        'label_mask': -3
    },
        'template_fusion': {
        'content': ['[CLS] Fusion : ', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'av', 1, 't', 2],
        'length': 17,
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
        'content': ['[CLS] Video : ', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'v', 1, 't', 2],
        'length': 17,
        'label_mask': -3
    },
    'template_at': {
        'content': ['[CLS] Audio : ', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'a', 1, 't', 2],
        'length': 17,
        'label_mask': -3
    },
    'template_avt': {
        'content': ['[CLS] Video :', '[SEP] Audio :', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map':[0, 'v', 1, 'a', 2, 't', 3],
        'length': 20,
        'label_mask': -3
    },
    'template_fusion': {
        'content': ['[CLS] Fusion : ', '[SEP] The speaker says: "', '". The speaker is [MASK]. [SEP]'],
        'map': [0, 'av', 1, 't', 2],
        'length': 17,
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
        'content': ['[CLS] The speaker says: "', '". Sentiment: [MASK]. [SEP]'],
        'map': [0, 't', 1],
        'length': 13,
        'label_mask': -3
    },
    'template_vt': {
        'content': ['[CLS] video : ', '[SEP] The speaker says: "', '". Sentiment: [MASK]. [SEP]'],
        'map': [0, 'v', 1, 't', 2],
        'length': 16,
        'label_mask': -3
    },
    'template_at': {
        'content': ['[CLS] Audio : ', '[SEP] The speaker says: "', '". Sentiment: [MASK]. [SEP]'],
        'map': [0, 'a', 1, 't', 2],
        'length': 16,
        'label_mask': -3
    },
    'template_avt': {
        'content': ['[CLS] Video :', '[SEP] Audio :', '[SEP] The speaker says: "', '". Sentiment: [MASK]. [SEP]'],
        'map':[0, 'v', 1, 'a', 2, 't', 3],
        'length': 19,
        'label_mask': -3
    },
    'template_fusion': {
        'content': ['[CLS] Fusion : ', '[SEP] The speaker says: "', '". Sentiment: [MASK]. [SEP]'],
        'map': [0, 'av', 1, 't', 2],
        'length': 16,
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


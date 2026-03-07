import torch
from torch import nn
import torch.nn.functional as F
from .SubNets.FeatureNets import BERTEncoder, BertCrossEncoder
# from .SubNets.AlignNets import AlignSubNet

class CESF(nn.Module):
    def __init__(self, args):
        super(CESF, self).__init__()
        
        self.text_feats_dim = args.text_feats_dim
        self.video_feats_dim = args.video_feats_dim
        self.audio_feats_dim = args.audio_feats_dim
        self.hidden_feats_dim = args.text_feats_dim

        self.cross_num_heads = args.cross_num_heads
        self.dst_feature_dims = args.dst_feature_dims
        self.cross_dp_rate = args.cross_dp_rate
        self.layers_cross = args.n_levels_cross
        self.layers_self = args.n_levels_self
        self.self_num_heads = args.self_num_heads

        self.weight_hidden_dim = args.weight_hidden_dim
        self.weight_dropout = args.weight_dropout
        self.activation = nn.ReLU()
        self.num_labels = args.num_labels

        self.text_subnet = BERTEncoder(args)

        self.video_hidden_net = nn.Sequential(
            nn.Linear(self.video_feats_dim, self.hidden_feats_dim),
            nn.ReLU()
        )

        self.audio_hidden_net = nn.Sequential(
            nn.Linear(self.audio_feats_dim, self.hidden_feats_dim),
            nn.ReLU()
        )

        self.video_cross = BertCrossEncoder(self.cross_num_heads, self.dst_feature_dims, self.cross_dp_rate, n_layers=self.layers_cross)
        self.audio_cross = BertCrossEncoder(self.cross_num_heads, self.dst_feature_dims, self.cross_dp_rate, n_layers=self.layers_cross)

        self.W_hv = nn.Linear(self.hidden_feats_dim + self.text_feats_dim, self.text_feats_dim)
        self.W_ha = nn.Linear(self.hidden_feats_dim + self.text_feats_dim, self.text_feats_dim)

        self.W_v = nn.Linear(self.hidden_feats_dim, self.text_feats_dim)
        self.W_a = nn.Linear(self.hidden_feats_dim, self.text_feats_dim)

        self.share_net = nn.Sequential(
            nn.Linear(self.text_feats_dim, self.text_feats_dim),
            nn.ReLU()
        )

        encoder_layer = nn.TransformerEncoderLayer(d_model=self.dst_feature_dims, nhead=self.self_num_heads)
        self.self_attention = nn.TransformerEncoder(encoder_layer, num_layers=self.layers_self)

        self.classifier = nn.Sequential()
        self.classifier.add_module('fusion_layer_1', nn.Linear(self.text_feats_dim, self.weight_hidden_dim))  # 1024 768
        self.classifier.add_module('fusion_layer_1_dropout', nn.Dropout(self.weight_dropout))  # 0.1
        self.classifier.add_module('fusion_layer_1_activation', self.activation)  # ReLU()
        self.classifier.add_module('fusion_layer_3', nn.Linear(self.weight_hidden_dim, self.num_labels))  # 768 30

    def forward(self, text_feats, video_feats, audio_feats, desc_compre):

        # 1.non-verbal features enhancement
        video_embeds = video_feats.float()
        audio_embeds = audio_feats.float()
        video_embeds = self.video_hidden_net(video_embeds) # [16,180,1024]
        audio_embeds = self.audio_hidden_net(audio_embeds) # [16,400,1024]
        desc_embeds = self.text_subnet(desc_compre)  # [16,200,1024]

        video_shared = self.share_net(video_embeds)  # [16,180,1024]
        audio_shared = self.share_net(audio_embeds)  # [16,400,1024]
        desc_shared = self.share_net(desc_embeds)  # [16,200,1024]

        video_cross = self.video_cross(desc_shared, video_shared)  # [16,200,1024]
        audio_cross = self.audio_cross(desc_shared, audio_shared)  # [16,200,1024]

        # 2.non-verbal features fusion
        weight_v = F.relu(self.W_hv(torch.cat((video_cross, desc_shared), dim=-1)))  # [16,200,1024]<-[16,150,2048]
        weight_a = F.relu(self.W_ha(torch.cat((audio_cross, desc_shared), dim=-1)))  # [16,200,1024]<-[16,150,2048]

        video_audio_embeds = weight_v * self.W_v(video_cross) + weight_a * self.W_a(audio_cross)  # [16,200,1024]

        # 3.multimodal features fusion
        text_embeds = self.text_subnet(text_feats)  # [16,50,1024]

        fused_embeds = torch.cat([text_embeds, video_audio_embeds], dim=1)  # [16,250,1024]

        fused_embeds = fused_embeds.permute(1, 0, 2)  # [250,16,1024]
        fused_att = self.self_attention(fused_embeds)  # [250,16,1024]
        fused_att = fused_att.permute(1, 0, 2)  # [16,250,1024]
        
        fused_feats = fused_att.mean(dim=1, keepdim=False)  # [16,1024]
        
        logits = self.classifier(fused_feats)  # [16,30]
        
        outputs = {
            'logits': logits
        }
        
        return outputs

        
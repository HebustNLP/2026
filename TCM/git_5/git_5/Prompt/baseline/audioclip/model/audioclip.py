#扩展了音频模态的三模态融合模型
import os,sys

import torch
import torch.nn.functional as F
import torch.nn as nn

from model.clip import CLIP
from model.esresnet import ESResNeXtFBSP

from typing import List
from typing import Optional

from model.clip import ResidualAttentionBlock


class AudioCLIP(CLIP):

    def __init__(self,
                 embed_dim= 1024,
                 # vision
                 image_resolution= 224,
                 vision_layers= (3, 4, 6, 3),
                 vision_width = 64,
                 vision_patch_size = None,
                 # text
                 context_length = 77,
                 vocab_size = 49408,
                 transformer_width = 512,
                 transformer_heads = 8,
                 transformer_layers = 12,
                 # audio
                 n_fft = 2048,
                 hop_length = 561,
                 win_length = 1654,
                 window = 'blackmanharris',
                 normalized = True,
                 onesided = True,
                 spec_height = -1,
                 spec_width = -1,
                 apply_attention = True,
                 multilabel = True,
                 pretrained = True,
                 num_labels = 20):

        super(AudioCLIP, self).__init__(
            embed_dim=embed_dim,
            image_resolution=image_resolution,
            vision_layers=vision_layers,
            vision_width=vision_width,
            vision_patch_size=vision_patch_size,
            context_length=context_length,
            vocab_size=vocab_size,
            transformer_width=transformer_width,
            transformer_heads=transformer_heads,
            transformer_layers=transformer_layers
        )

        self.audio = ESResNeXtFBSP(
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            normalized=normalized,
            onesided=onesided,
            spec_height=spec_height,
            spec_width=spec_width,
            num_classes=embed_dim,
            apply_attention=apply_attention,
            pretrained=False
        )

        self.pretrained = pretrained

        self.logit_scale_ai = torch.nn.Parameter(torch.log(torch.ones([]) * 100))
        self.logit_scale_at = torch.nn.Parameter(torch.log(torch.ones([]) * 100))

        if isinstance(self.pretrained, str):
            self.load_state_dict(torch.load(self.pretrained, map_location='cpu'), strict=False)
        elif self.pretrained:
            self.load_state_dict(torch.load(
                os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'CLIP.pt'),
                map_location='cpu'
            ), strict=False)
            print('Image & Text weights loaded')
            try:
                self.audio.load_state_dict(torch.load(
                    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'ESRNXFBSP.pt'),
                    map_location='cpu'
                ), strict=False)
            except RuntimeError as ex:
                print(ex)
                print('Audio weights loaded')

        self.embed_dim = embed_dim

        # self.video_attention = nn.MultiheadAttention(embed_dim=embed_dim,num_heads=8,batch_first=True)
        self.video_attention = ResidualAttentionBlock(embed_dim,8)

    @property
    def device(self):
        return self.visual.conv1.weight.device

    def encode_audio(self, audio: torch.Tensor) -> torch.Tensor:
        return self.audio(audio.to(self.device))

    def encode_text(self,
                    text: List[List[str]],
                    base_str: str = '{}',
                    batch_indices: Optional[torch.Tensor] = None) -> torch.Tensor:

        # if batch_indices is not None:
        #     text = [text[idx] for idx in batch_indices]

        # text_joined = [', '.join(entities) for entities in text]
        # text_tokens = torch.cat([
        #     tokenize(base_str.format(entities)) for entities in text_joined
        # ])
        # text_tokens = text_tokens.to(self.device)
        b_s, n, l = text.shape
        text_tokens = text.view(b_s * n, l)

        return super(AudioCLIP, self).encode_text(text_tokens).view(b_s, n, -1)

    def forward(self,
                audio = None,
                video = None,
                text = None,
                batch_indices = None):

        audio_features = None
        video_features = None
        text_features = None

        sample_weights = None

        if audio is not None:
            audio_features = self.encode_audio(audio)
            audio_features = audio_features / audio_features.norm(dim=-1, keepdim=True)

        if video is not None:
            if len(video) != 4:
                b_s, f_n, n, w, c = video.shape
                video = video.view(b_s * f_n, n, w, c) 
            video_features = self.encode_image(video)
            video_features = video_features.view(b_s, f_n, -1)
            video_features = video_features / video_features.norm(dim=-1, keepdim=True)
            video_features = self.video_attention(video_features)
            video_features = torch.mean(video_features, dim =1)

        if text is not None:
            if batch_indices is None:
                batch_indices = torch.arange(len(text), dtype=torch.int64, device=self.device)

            text_features = self.encode_text(text, '{}', batch_indices)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            if hasattr(self, 'class_weights') and hasattr(self, 'label_to_class_idx'):
                sample_weights = torch.stack([
                    sum(self.class_weights[self.label_to_class_idx[label]] for label in entities)
                    for idx, entities in enumerate(text) if idx in batch_indices
                ])

        
        # logits_text_video = torch.matmul(text_features, video_features.unsqueeze(2)).squeeze()
        logits_text_audio = torch.matmul(text_features, audio_features.unsqueeze(2)).squeeze()



    


        return logits_text_audio

    def loss_fn(self, logits, sample_weights: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
        logits_audio_image, logits_audio_text, logits_image_text = logits

        if logits_audio_image is not None:
            batch_size = logits_audio_image.shape[0]
        elif logits_audio_text is not None:
            batch_size = logits_audio_text.shape[0]
        elif logits_image_text is not None:
            batch_size = logits_image_text.shape[0]
        else:
            return None

        reference = torch.arange(
            batch_size,
            dtype=torch.int64,
            device=self.device
        )

        loss = torch.tensor(0.0, dtype=self.dtype, device=self.device)

        num_modalities: int = 0
        scale = torch.tensor(1.0, dtype=self.dtype, device=self.device)

        if logits_audio_image is not None:
            loss_ai = F.cross_entropy(
                logits_audio_image, reference, weight=sample_weights
            ) + F.cross_entropy(
                logits_audio_image.transpose(-1, -2), reference, weight=sample_weights
            )
            loss = loss + loss_ai
            num_modalities += 1

        if logits_audio_text is not None:
            loss_at = F.cross_entropy(
                logits_audio_text, reference, weight=sample_weights
            ) + F.cross_entropy(
                logits_audio_text.transpose(-1, -2), reference, weight=sample_weights
            )
            loss = loss + loss_at
            num_modalities += 1

        if logits_image_text is not None:
            loss_it = F.cross_entropy(
                logits_image_text, reference, weight=sample_weights
            ) + F.cross_entropy(
                logits_image_text.transpose(-1, -2), reference, weight=sample_weights
            )
            loss = loss + loss_it
            num_modalities += 1

        for idx in range(num_modalities):
            scale = scale * (idx + 1)

        return loss / scale
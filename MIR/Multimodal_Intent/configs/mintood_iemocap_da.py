class Param():
    
    def __init__(self, args):
        
        self.common_param = self._get_common_parameters(args)
        self.hyper_param = self._get_hyper_parameters(args)

    def _get_common_parameters(self, args):
        """
            padding_mode (str): The mode for sequence padding ('zero' or 'normal').
            padding_loc (str): The location for sequence padding ('start' or 'end'). 
            eval_monitor (str): The monitor for evaluation ('loss' or metrics, e.g., 'f1', 'acc', 'precision', 'recall').  
            need_aligned: (bool): Whether to perform data alignment between different modalities.
            train_batch_size (int): The batch size for training.
            eval_batch_size (int): The batch size for evaluation. 
            test_batch_size (int): The batch size for testing.
            wait_patience (int): Patient steps for Early Stop.
        """
        common_parameters = {
            'padding_mode': 'zero',
            'padding_loc': 'end',
            'need_aligned': True,
            'eval_monitor': 'f1',
            'train_batch_size': [32], 
            'eval_batch_size': [16],
            'wait_patience': [8],
        }
        return common_parameters

    def _get_hyper_parameters(self, args):
        """
        Args:
            num_train_epochs (int): The number of training epochs.
            beta_shift (float): The coefficient for nonverbal displacement to create the multimodal vector.
            dropout_prob (float): The embedding dropout probability.
            warmup_proportion (float): The warmup ratio for learning rate.
            lr (float): The learning rate of backbone.
            aligned_method (str): The method for aligning different modalities. ('ctc', 'conv1d', 'avg_pool')
            weight_decay (float): The coefficient for L2 regularization. 
        """
        hyper_parameters = {
                'freeze_parameters': False,
                'binary_multiple_ood': 1.0, 
                'base_dim': [768],
                'lr': [3e-6], # 3e-5
                'temperature': [0.7], # bigger is usually better
                'alpha': [0.5], # 0.5, 1
                'mlp_hidden_size': [256],
                'mlp_dropout': [0.2],
                're_prob': [0.1],
                'num_train_epochs': [100], # [30, 40, 50]
                'weight_decay': [0.1], # [0.01, 0.05, 0.1]
                'multiple_ood': [1.0], # try average number
                'contrast_dropout': [0.1],
                'select_number_min': [2],
                'select_number_max': [3],
                'weight_dropout': [0.1],
                'weight_hidden_dim': [256],
                'aligned_method': ['ctc'],
                'warmup_proportion': [0.1], 
                'scale': [32],
                'encoder_layers_a': [1],
                'encoder_layers_v': [2],
                'attn_dropout': [0.0],
                'relu_dropout': [0.1],    
                'embed_dropout': [0.0],
                'res_dropout': [0.2],   #0
                'attn_mask': [False],   #True
                'nheads': [8], #4
                'grad_norm': [-1],
        }
        return hyper_parameters 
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
            'eval_monitor': ['f1'],
            'train_batch_size': 16,
            'eval_batch_size': 8,
            'test_batch_size': 8,
            'wait_patience': 10,
            'num_train_epochs': 100, 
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
            # method parameters
            'warmup_proportion': 0.1,
            'grad_clip': [-1.0],
            'lr': [2e-5], # 3e-5 
            'learning_rate_method': 'decay',
            'weight_decay': [0.20],  # 0.20
            'aligned_method': ['ctc'], 
            'shared_dim': [256], # a hyperparameter of MAG
            'eps': 1e-9, # a hyperparameter of MAG
            # parameters of loss
            'loss': 'InfoNCE',
            'temperature': [0.5], # 1.0
            # parameters of multimodal fusion
            'max_depth': [5], 
            'beta_shift': [0.006], # a hyperparameter of MAG
            'dropout_prob': [0.5],
            'output_droupout_prob':[0.0], 
            'extra_encoder': False,
            'label_len': 4,
            'prompt_len': 0,
        }
        return hyper_parameters 
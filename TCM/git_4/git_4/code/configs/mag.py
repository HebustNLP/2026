class Param():
    
    def __init__(self, args):
        self.hyper_param = self._get_hyper_parameters(args)

    def _get_hyper_parameters(self, args):
        """
        Args:
            num_train_epochs (int): The number of training epochs.
            warmup_proportion (float): The warmup ratio for learning rate.
            train_batch_size (int): The batch size for training.
            eval_batch_size (int): The batch size for evaluation. 
            test_batch_size (int): The batch size for testing.
            wait_patient (int): Patient steps for Early Stop.
        """
        hyper_parameters = {
            #common parameters
            'feats_processing_type': 'padding',
            'padding_mode': 'zero',
            'padding_loc': 'end',
            'need_aligned': True,
            'eval_monitor': ['f1'],
            'train_batch_size': 16,
            'eval_batch_size': 8,
            'test_batch_size': 8,
            'wait_patience': 8,
            'num_train_epochs': 100,
            #method parameters
            'shared_dim': [256],
            'eps': 1e-9,
            'grad_clip': [0.2],#[-1.0],
            'num_train_epochs': 100,
            'beta_shift': [0.1, 0.15],
            'dropout_prob': 0.3,
            'warmup_proportion': 0.1,
            'lr': [2e-5, 3e-5],
            'aligned_method': ['ctc'],
            'weight_decay': [0.03],
            'use_ctx': False,
            'ctx_len': 3
        }
        return hyper_parameters 
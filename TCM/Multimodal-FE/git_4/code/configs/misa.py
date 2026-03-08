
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
            'need_aligned': False,
            'eval_monitor': ['f1'],
            'train_batch_size': 16,
            'eval_batch_size': 8,
            'test_batch_size': 8,
            'wait_patience': 8,
            'num_train_epochs': 100,
            #method parameters
            'rnncell': 'lstm',
            'use_cmd_sim': [False],
            'reverse_grad_weight': 0.8,
            'hidden_size': 256,
            'dropout_rate': 0.1,
            'diff_weight': [0.7],
            'sim_weight': [0.7],
            'recon_weight': [0.6],
            'lr': [0.00003],
            'grad_clip': [-1],
            'gamma': 0.5,
            'use_ctx': False,
            'ctx_len': 3
        }
        
            
        return hyper_parameters
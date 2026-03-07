class Param():
    
    def __init__(self, args):
        
        self.hyper_param = self._get_hyper_parameters(args)

    def _get_hyper_parameters(self, args):
        """
        Args:
            num_train_epochs (int): The number of training epochs.
            num_labels (autofill): The output dimension.
            max_seq_length (autofill): The maximum total input sequence length after tokenization. Sequences longer than this will be truncated, sequences shorter will be padded.
            freeze_backbone_parameters (binary): Whether to freeze all parameters but the last layer.
            feat_dim (int): The feature dimension.
            warmup_proportion (float): The warmup ratio for learning rate.
            activation (str): The activation function of the hidden layer (support 'relu' and 'tanh').
            train_batch_size (int): The batch size for training.
            eval_batch_size (int): The batch size for evaluation. 
            test_batch_size (int): The batch size for testing.
            wait_patient (int): Patient steps for Early Stop.
        """
        if args.text_backbone.startswith('bert'):
            hyper_parameters = {
                'need_aligned': False,
                'eval_monitor': ['f1'],
                'train_batch_size': 16,
                'eval_batch_size': 8,
                'test_batch_size': 8,
                'wait_patience': 8,
                ################
                'num_train_epochs': 100,
                'dst_feature_dims': 120,
                'nheads': [8],
                'n_levels': [8],
                'attn_dropout': [0],
                'attn_dropout_v': [0.2],
                'attn_dropout_a': [0.2],
                'relu_dropout': 0.0,
                'embed_dropout': 0.2,
                'res_dropout': 0.0,
                'output_dropout': 0.2,
                'text_dropout': 0.4,
                'grad_clip': [0.5], 
                'attn_mask': True,
                'weight_decay': 0.1,
                'conv1d_kernel_size_l': [5],
                'conv1d_kernel_size_v': [1],
                'conv1d_kernel_size_a': [1],
                'warmup_proportion': 0.1,
                'lr':  [0.00003],
                'use_ctx': False,
                'ctx_len': 3

            }
        elif args.text_backbone.startswith('roberta'):
            hyper_parameters = {
                'num_train_epochs': 100,
                'dst_feature_dims': 120,
                'nheads': [8],
                'n_levels': [8],
                'attn_dropout': [0.3],
                'attn_dropout_v': [0.3],
                'attn_dropout_a': [0.1],
                'relu_dropout': 0.0,
                'embed_dropout': 0.2,
                'res_dropout': 0.0,
                'output_dropout': 0.3,
                'text_dropout': 0.3,
                'grad_clip': [0.3], 
                'attn_mask': True,
                'weight_decay': 0.1,
                'conv1d_kernel_size_l': [5],
                'conv1d_kernel_size_v': [3],
                'conv1d_kernel_size_a': [1],
                'warmup_proportion': 0.1,
                'lr':  [0.00001]
            }            
        
        return hyper_parameters
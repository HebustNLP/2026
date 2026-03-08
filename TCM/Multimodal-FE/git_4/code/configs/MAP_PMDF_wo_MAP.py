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
            # common parameters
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
            # MAP_PMDF_wo_MAP method core parameters
            'warmup_proportion': 0.1,
            'grad_clip': [0.4],
            'lr': [2e-5],
            'weight_decay': 0.1,
            # Modality alignment parameters for MAP_PMDF_wo_MAP
            'mag_aligned_method': ['pmdf_aln_wo_map'],  # 适配新方法的模态对齐方法标识
            'aligned_method': ['pmdf_sim_wo_map'],     # 适配新方法的相似度对齐方法标识
            'shared_dim': [256],
            'eps': 1e-9,
            # NT-Xent/Loss parameters for MAP_PMDF_wo_MAP
            'loss': 'PMDF_SupCon_wo_MAP',  # 调整损失函数命名以贴合新方法
            'temperature': [0.7], 
            # Multimodal fusion parameters for MAP_PMDF_wo_MAP
            'beta_shift': [0.006], 
            'dropout_prob': [0.5], 
            # Modality-aware prompting parameters for MAP_PMDF_wo_MAP
            'use_ctx': True,
            'ctx_len': 3, 
            'nheads': [8], 
            'n_levels': [5], 
            'attn_dropout': [0.1], 
            'relu_dropout': 0.0, 
            'embed_dropout': [0.2], 
            'res_dropout': 0.1,
            'attn_mask': True,
            # MAP_PMDF_wo_MAP innovative parameters (预留创新参数位，可根据你的方法补充)
            'pmdf_fusion_weight_wo_map': [0.8],  # 示例：MAP_PMDF_wo_MAP融合权重
            'pmdf_modality_dim_wo_map': [512],   # 示例：MAP_PMDF_wo_MAP模态特征维度
        }
        return hyper_parameters
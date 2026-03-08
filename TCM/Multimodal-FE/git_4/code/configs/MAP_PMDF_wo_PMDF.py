class Param():
    
    def __init__(self, args):
        # 新增：将args挂载到实例，方便后续参数动态调整
        self.args = args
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
            # ===================== 通用参数（增强鲁棒性）=====================
            'feats_processing_type': 'padding',
            'padding_mode': 'zero',
            'padding_loc': 'end',
            'need_aligned': True,
            'eval_monitor': ['f1', 'acc'],  # 新增：同时监控F1和准确率，避免单一指标偏差
            'train_batch_size': 16,
            'eval_batch_size': 8,
            'test_batch_size': 8,
            'wait_patience': 8,
            'num_train_epochs': 100,
            'gradient_accumulation_steps': 1,  # 新增：梯度累积（适配小显存GPU）
            'fp16': False,  # 新增：混合精度训练开关（加速训练）
            
            # ===================== MAP_PMDF_wo_PMDF 核心参数 =====================
            'warmup_proportion': 0.1,
            'grad_clip': 0.4,  # 改为整数，避免列表下标
            'lr': 2e-5,  # 改为整数，避免列表下标
            'weight_decay': 0.1,
            'lr_scheduler_type': 'linear',  # 新增：学习率调度器类型（统一接口）
            
            # ===================== 模态对齐参数 =====================
            'mag_aligned_method': 'map_aln_wo_pmdf',  # 改为字符串，避免列表下标
            'aligned_method': 'map_sim_wo_pmdf',  # 改为字符串，避免列表下标
            'shared_dim': 256,  # 改为整数，避免列表下标
            'eps': 1e-9,
            'map_align_strength': 0.9,  # MAP对齐强度系数
            
            # ===================== 损失函数参数 =====================
            'loss': 'MAP_SupCon_wo_PMDF',
            'temperature': 0.7,  # 改为整数，避免列表下标
            'loss_weight': {'cls': 1.0, 'contrast': 0.1},  # 新增：分类/对比损失权重（可调试）
            
            # ===================== 静态融合参数（核心优化）=====================
            'static_fusion_weight': [0.6, 0.2, 0.2],  # 初始权重（可学习）
            'fusion_mode': 'weighted_sum',
            'fusion_dropout': 0.5,  # 改为整数，避免列表下标
            'static_modality_reg': 0.01,  # 静态融合模态正则化系数
            'fusion_norm': True,  # 新增：静态融合后是否层归一化（提升稳定性）
            
            # ===================== MAP提示模块参数 =====================
            'use_ctx': True,
            'ctx_len': 3,  # 提示令牌长度
            'nheads': 8,  # 改为整数，避免列表下标
            'n_levels': 5,
            'attn_dropout': 0.1,  # 改为整数，避免列表下标
            'relu_dropout': 0.0,
            'embed_dropout': 0.2,  # 改为整数，避免列表下标
            'res_dropout': 0.1,
            'attn_mask': True,
            'map_prompt_dim_wo_pmdf': 512,  # MAP提示特征维度
        }
        
        # 新增：根据数据集动态调整参数（适配MIntRec/MELD-DA）
        if hasattr(args, 'dataset') and args.dataset == 'MELD-DA':
            hyper_parameters['train_batch_size'] = 8  # MELD-DA样本更长，减小batch size
            hyper_parameters['num_train_epochs'] = 120  # MELD-DA训练轮数增加
            hyper_parameters['static_fusion_weight'] = [0.5, 0.25, 0.25]  # 适配MELD-DA模态重要性
        
        return hyper_parameters
    
    # 新增：参数校验方法（避免运行时错误）
    def validate_params(self):
        """校验超参数合法性"""
        hp = self.hyper_param
        # 校验静态融合权重和为1（避免逻辑错误）
        fusion_weights = hp['static_fusion_weight']
        if abs(sum(fusion_weights) - 1.0) > 1e-3:
            raise ValueError(f"静态融合权重和必须为1，当前为{sum(fusion_weights)}")
        # 校验维度/ dropout等参数为正数
        for key in ['shared_dim', 'temperature', 'fusion_dropout']:
            val = hp[key]
            if val <= 0:
                raise ValueError(f"{key} 必须为正数，当前值：{val}")
        return True
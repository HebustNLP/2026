import os
import json
import time
from argparse import ArgumentParser

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers.wandb import WandbLogger

from lightning import (
    add_data_specific_args,
    add_model_specific_args,
    DualLightningModule, 
    TransductiveDataModule, 
    InductiveDataModule
)


dataset_type = {
    'wn18rr': 'transductive',
    'fb15k-237': 'transductive',
    'umls': 'transductive',
    'family': 'transductive',
    'nell-995': 'transductive',
    'yago3-10': 'transductive',
    'fb15k-237_v1': 'inductive',
    'fb15k-237_v2': 'inductive',
    'fb15k-237_v3': 'inductive',
    'fb15k-237_v4': 'inductive',
    'wn18rr_v1': 'inductive',
    'wn18rr_v2': 'inductive',
    'wn18rr_v3': 'inductive',
    'wn18rr_v4': 'inductive',
    'nell-995_v1': 'inductive',
    'nell-995_v2': 'inductive',
    'nell-995_v3': 'inductive',
    'nell-995_v4': 'inductive',
}

def generate_default_text_descriptions(dataset_name, datamodule):
    """
    自动生成默认的实体/关系文本描述（无需额外路径，保持数据格式不变）
    Args:
        dataset_name: 数据集名称
        datamodule: 数据模块（获取实体/关系数量）
    Returns:
        entity_texts: 实体文本描述列表 [num_entities]
        relation_texts: 关系文本描述列表 [num_relations]
    """
    # 1. 实体数量映射（预定义常见数据集）
    entity_count_map = {
        'fb15k-237': 14541,
        'wn18rr': 40943,
        'nell-995': 74536,
        # 归纳式数据集复用基础数据集的实体数量
        'fb15k-237_v1': 14541,
        'fb15k-237_v2': 14541,
        'fb15k-237_v3': 14541,
        'fb15k-237_v4': 14541,
        'wn18rr_v1': 40943,
        'wn18rr_v2': 40943,
        'wn18rr_v3': 40943,
        'wn18rr_v4': 40943,
        'nell-995_v1': 74536,
        'nell-995_v2': 74536,
        'nell-995_v3': 74536,
        'nell-995_v4': 74536,
    }
    
    # 2. 获取实体/关系数量
    num_entities = entity_count_map.get(dataset_name, 10000)  # 默认10000
    num_relations = datamodule.num_relation
    
    # 3. 生成默认文本描述（格式：entity_xxx / relation_xxx）
    entity_texts = [f"{dataset_name}_entity_{i}" for i in range(num_entities)]
    relation_texts = [f"{dataset_name}_relation_{i}" for i in range(num_relations)]
    
    return entity_texts, relation_texts

def train(args):
    pl.seed_everything(args.seed, workers=True)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'
    torch.use_deterministic_algorithms(True)
    
    dataset_name = os.path.split(args.data_path)[-1] or os.path.split(args.data_path)[-2]
    
    if dataset_type[dataset_name] == 'inductive':
        datamodule = InductiveDataModule(
            data_path=args.data_path, 
            num_workers=args.num_workers, 
            batch_size=args.batch_size, 
            test_batch_size=args.test_batch_size
        )
    else:
        datamodule = TransductiveDataModule(
            data_path=args.data_path, 
            num_workers=args.num_workers, 
            batch_size=args.batch_size, 
            test_batch_size=args.test_batch_size,
            hidden_dim=args.hidden_dim
        )
    
 
    entity_texts, relation_texts = generate_default_text_descriptions(dataset_name, datamodule)
    
 
    model = DualLightningModule(
        num_relation=datamodule.num_relation,
        num_layer=args.num_layer, 
        num_qk_layer=args.num_qk_layer,
        num_v_layer=args.num_v_layer,
        hidden_dim=args.hidden_dim, 
        num_heads=args.num_heads, 
        drop=args.drop,
        remove_all=args.remove_all,
        loss_fn=args.loss_fn,
        num_negative_sample=args.num_negative_sample, 
        optimizer=args.optimizer, 
        learning_rate=args.learning_rate, 
        weight_decay=args.weight_decay,
        adversarial_temperature=args.adversarial_temperature,
        k=args.k,
        delta=args.delta,
        dataset=args.dataset,
        dataset_name=dataset_name,
        dataset_type=dataset_type,
        entity_texts=entity_texts,
        relation_texts=relation_texts,
        retrieval_top_k=getattr(args, 'retrieval_top_k', 100)  # 默认Top-100
    )

    args.checkpoint_save_path = args.checkpoint_save_path + f'/{time.strftime("%Y-%m-%d-%H_%M_%S", time.localtime())}'
    os.makedirs(args.checkpoint_save_path, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.checkpoint_save_path, 'hparams.json'), 'w'))
    
    checkpoint_name = '-'.join((
        f"Dual",
        f"{dataset_name}",
        f"{args.hidden_dim}",
        f"{args.num_layer}",
        f"{args.num_negative_sample}",
        f"{args.batch_size}x{len(args.devices.split(',')) if hasattr(args, 'devices') else 1}",
    ))
    checkpoint_callback = ModelCheckpoint(
        dirpath=args.checkpoint_save_path,
        filename=checkpoint_name + "_{epoch:02d}_{step}",
        every_n_epochs=1,
        monitor='valid_mrr',
        mode='max',
        save_top_k=3,
        verbose=True
    )

    wandb_logger = None 
    
    trainer = pl.Trainer(
        accelerator=args.accelerator,
        precision=args.precision,
        strategy=args.strategy,
        devices=[0],
        max_epochs=args.max_epochs,
        callbacks=[checkpoint_callback],
        logger=wandb_logger,
        num_sanity_val_steps=1,
        check_val_every_n_epoch=1,
    )

    trainer.fit(model, datamodule=datamodule, ckpt_path=args.resume_checkpoint_path)
    
    trainer.save_checkpoint(os.path.join(args.checkpoint_save_path, f"{checkpoint_name}_final.ckpt"))
    trainer.test(model, datamodule=datamodule, ckpt_path=checkpoint_callback.best_model_path)

if __name__ == "__main__":
    parser = ArgumentParser()
    parser = pl.Trainer.add_argparse_args(parser)
    parser = add_model_specific_args(parser)
    parser = add_data_specific_args(parser)
    parser.add_argument('--seed', type=int, default=2023, help='the random seed')
    parser.add_argument('--checkpoint_save_path', type=str, default=None, help='the path to save model checkpoint')
    parser.add_argument('--resume_checkpoint_path', type=str, default=None, help='the resume model checkpoint path')

    args = parser.parse_args()
    
    train(args)
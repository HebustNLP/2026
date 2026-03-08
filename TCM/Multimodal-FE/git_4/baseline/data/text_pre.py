

import os
import csv
import sys
import pickle
import os.path as osp
from transformers import BertTokenizer, RobertaTokenizer
import numpy as np


def get_t_data(args, data_args):
    if args.text_backbone.startswith('bert') or args.text_backbone.startswith('roberta'):
        t_data, cons_text_feats, condition_idx = get_data(args, data_args)
    else:
        raise Exception('Error: inputs are not supported text backbones.')
    return t_data, cons_text_feats, condition_idx


def get_data(args, data_args):
    processor = DatasetProcessor(args)
    data_path = data_args['data_path']

    train_examples = processor.get_examples(data_path, 'train')
    train_feats, train_cons_text_feats, train_condition_idx = get_backbone_feats(args, data_args, train_examples)

    dev_examples = processor.get_examples(data_path, 'dev')
    dev_feats, dev_cons_text_feats, dev_condition_idx = get_backbone_feats(args, data_args, dev_examples)

    test_examples = processor.get_examples(data_path, 'test')
    test_feats, test_cons_text_feats, test_condition_idx = get_backbone_feats(args, data_args, test_examples)
    
    outputs = {
        'train': train_feats,
        'dev': dev_feats,
        'test': test_feats
    }
    cons_text_feats = {
        'train': train_cons_text_feats,
        'dev': dev_cons_text_feats,
        'test': test_cons_text_feats
    }
    condition_idx = {
        'train': train_condition_idx,
        'dev': dev_condition_idx,
        'test': test_condition_idx
    }
    return outputs, cons_text_feats, condition_idx


def get_backbone_feats(args, data_args, examples):
    # ========== 核心修改：修正路径 + 强制本地加载 + 路径校验 ==========
    # 1. 基础路径处理（优先使用 args 传入的路径，自动去除末尾斜杠）
    base_path = args.text_pretrained_model.rstrip('/') if hasattr(args, 'text_pretrained_model') else ""
    
    # 2. 强制替换为你的实际本地路径（双 disk1）- 确保路径绝对正确
    pretrained_path = "/home/sharing/disk1/disk3/pretrained_embedding/uncased_L-12_H-768_A-12"
    
    # 3. 路径校验：确保本地文件夹存在
    if not osp.exists(pretrained_path):
        raise FileNotFoundError(
            f"本地 BERT 模型路径不存在！\n"
            f"当前使用路径：{pretrained_path}\n"
            f"请检查路径是否正确，或修改 pretrained_path 变量为实际路径"
        )
    
    # 4. 验证路径下是否有必要文件（避免文件缺失）
    required_files = ['config.json', 'vocab.txt']  # BERT 必须的两个文件
    missing_files = [f for f in required_files if not osp.exists(osp.join(pretrained_path, f))]
    if missing_files:
        raise FileNotFoundError(
            f"本地模型路径缺少必要文件：{missing_files}\n"
            f"请确保 {pretrained_path} 下有完整的 BERT 预训练文件（config.json、vocab.txt、pytorch_model.bin 等）"
        )
    
    # 5. 加载 Tokenizer（强制本地加载，跳过 HF Hub 验证）
    if args.text_backbone.startswith('bert'):
        tokenizer = BertTokenizer.from_pretrained(
            pretrained_path,
            do_lower_case=True,
            local_files_only=True,  # 关键：只加载本地文件
            trust_remote_code=False,  # 禁用远程代码，避免 Hub 交互
            use_fast=False  # 兼容旧版本 Tokenizer（可选，避免 fast tokenizer 潜在问题）
        )
    elif args.text_backbone.startswith('roberta'):
        tokenizer = RobertaTokenizer.from_pretrained(
            pretrained_path,
            do_lower_case=True,
            local_files_only=True,
            trust_remote_code=False,
            use_fast=False
        )
    else:
        raise ValueError(f"不支持的文本 backbone：{args.text_backbone}")
    # ========== 核心修改结束 ==========

    # ========== 关键修复：处理 args 缺失参数的情况 ==========
    # 给缺失的参数设置默认值（根据任务合理设置，可后续调整）
    ctx_len = args.ctx_len if hasattr(args, 'ctx_len') else 3  # 上下文长度默认3
    use_ctx = args.use_ctx if hasattr(args, 'use_ctx') else False  # 默认不使用上下文
    label_len = args.label_len if hasattr(args, 'label_len') else 4  # 标签长度默认4（根据 MELD 数据集调整）
    
    # 将参数写入 data_args
    data_args['ctx_len'] = ctx_len
    data_args['use_ctx'] = use_ctx
    data_args['label_len'] = label_len
    # ========== 参数修复结束 ==========

    # 后续逻辑保持不变
    features, cons_features, condition_idx, args.max_cons_seq_length = convert_examples_to_features(
        args, examples, data_args, tokenizer
    )
    features_list = [[feat.input_ids, feat.input_mask, feat.segment_ids] for feat in features]
    cons_features_list = [[feat.input_ids, feat.input_mask, feat.segment_ids] for feat in cons_features]
    return features_list, cons_features_list, condition_idx


class InputExample(object):
    """A single training/test example for simple sequence classification."""
    def __init__(self, guid, text_a, text_b=None, label=None):
        self.guid = guid
        self.text_a = text_a
        self.text_b = text_b
        self.label = label


class InputFeatures(object):
    """A single set of features of data."""
    def __init__(self, input_ids, input_mask, segment_ids):
        self.input_ids = input_ids
        self.input_mask = input_mask
        self.segment_ids = segment_ids


class DataProcessor(object):
    """Base class for data converters for sequence classification data sets."""
    @classmethod
    def _read_pkl(cls, input_file, quotechar=None):
        with open(input_file, 'rb') as f:
            data = pickle.load(f)
        lines = []
        for k, v in data.items():
            line = k.split('_')
            line.append(v)
            lines.append(line)
        return lines

    @classmethod
    def _read_tsv(cls, input_file, quotechar=None):
        """Reads a tab separated value file."""
        with open(input_file, "r", encoding='utf-8') as f:  # 添加编码，避免中文报错
            reader = csv.reader(f, delimiter="\t", quotechar=quotechar)
            lines = []
            for line in reader:
                if sys.version_info[0] == 2:
                    line = list(unicode(cell, 'utf-8') for cell in line)
                lines.append(line)
            return lines


class DatasetProcessor(DataProcessor):
    def __init__(self, args):
        super(DatasetProcessor).__init__()
        if args.dataset in ['MIntRec']:
            self.select_id = 3
            self.label_id = 4
        elif args.dataset in ['MELD']:
            self.select_id = 2
            self.label_id = 3
        else:
            raise ValueError(f"不支持的数据集：{args.dataset}")

    def get_examples(self, data_dir, mode):
        if mode == 'train':
            return self._create_examples(
                self._read_tsv(os.path.join(data_dir, "train.tsv")), "train")
        elif mode == 'dev':
            return self._create_examples(
                self._read_tsv(os.path.join(data_dir, "dev.tsv")), "dev")  # 修正 dev 模式的 set_type
        elif mode == 'test':
            return self._create_examples(
                self._read_tsv(os.path.join(data_dir, "test.tsv")), "test")
        elif mode == 'all':
            return self._create_examples(
                self._read_tsv(os.path.join(data_dir, "all.tsv")), "all")
        else:
            raise ValueError(f"不支持的模式：{mode}")

    def _create_examples(self, lines, set_type):
        """Creates examples for the training and dev sets."""
        examples = []
        for (i, line) in enumerate(lines):
            if i == 0:
                continue  # 跳过表头
            # 鲁棒性处理：避免行格式错误导致索引越界
            if len(line) <= max(self.select_id, self.label_id):
                print(f"警告：跳过格式异常的行（{set_type} 模式，第 {i} 行）：{line}")
                continue
            guid = "%s-%s" % (set_type, i)
            text_a = line[self.select_id].strip()  # 去除前后空白
            label = line[self.label_id].strip()
            examples.append(
                InputExample(guid=guid, text_a=text_a, text_b=None, label=label))
        return examples


def convert_examples_to_features(args, examples, data_args, tokenizer):
    """Loads a data file into a list of `InputBatch`s."""
    max_seq_length = data_args['max_seq_len']
    label_len = data_args['label_len']
    features = []
    cons_features = []
    condition_idx = []
    
    # 处理 prefix
    if data_args['use_ctx']:
        prefix = ['MASK'] * data_args['ctx_len']
    else:
        prefix = tokenizer.tokenize('I intend to ')
    
    max_cons_seq_length = max_seq_length + len(prefix) + label_len
    
    for (ex_index, example) in enumerate(examples):
        tokens_a = tokenizer.tokenize(example.text_a)
        
        # 处理 condition（标签）
        if args.dataset in ['MIntRec']:
            condition = tokenizer.tokenize(example.label) if example.label else []
        elif args.dataset in ['MELD']:
            # 鲁棒性处理：确保 data_args 有 'bm' 键，且 'bm' 有 'label_maps'
            if 'bm' not in data_args or 'label_maps' not in data_args['bm']:
                raise KeyError(f"MELD 数据集需要 data_args 中包含 'bm'->'label_maps' 映射")
            # 确保 example.label 在 label_maps 中
            label_map = data_args['bm']['label_maps']
            if example.label not in label_map:
                print(f"警告：标签 {example.label} 不在 label_maps 中，使用默认值")
                condition = []
            else:
                condition = tokenizer.tokenize(label_map[example.label])
        else:
            condition = []
        
        # 截断长文本
        if len(tokens_a) > max_seq_length - 2:  # 预留 [CLS] 和 [SEP]
            tokens_a = tokens_a[:(max_seq_length - 2)]
        
        # 构建 tokens（带 MASK 标签位）
        tokens = ["[CLS]"] + tokens_a + prefix + label_len * ["[MASK]"] + ["[SEP]"]
        # 构建 cons_tokens（带真实标签）
        cons_tokens = ["[CLS]"] + tokens_a + prefix + condition + (label_len - len(condition)) * ["MASK"] + ["[SEP]"]
        
        # 转换为 input_ids、input_mask、segment_ids
        segment_ids = [0] * len(tokens)
        input_ids = tokenizer.convert_tokens_to_ids(tokens)
        cons_inputs_ids = tokenizer.convert_tokens_to_ids(cons_tokens)
        input_mask = [1] * len(input_ids)
        
        # 填充到最大长度
        padding = [0] * (max_cons_seq_length - len(input_ids))
        input_ids += padding
        cons_inputs_ids += padding
        input_mask += padding
        segment_ids += padding
        
        # 校验长度（避免后续维度错误）
        assert len(input_ids) == max_cons_seq_length, f"input_ids 长度错误：{len(input_ids)} != {max_cons_seq_length}"
        assert len(cons_inputs_ids) == max_cons_seq_length, f"cons_inputs_ids 长度错误"
        assert len(input_mask) == max_cons_seq_length, f"input_mask 长度错误"
        assert len(segment_ids) == max_cons_seq_length, f"segment_ids 长度错误"
        
        # 记录 condition 起始位置
        condition_idx.append(1 + len(tokens_a) + len(prefix))
        
        # 添加到特征列表
        features.append(InputFeatures(input_ids=input_ids, input_mask=input_mask, segment_ids=segment_ids))
        cons_features.append(InputFeatures(input_ids=cons_inputs_ids, input_mask=input_mask, segment_ids=segment_ids))
    
    return features, cons_features, condition_idx, max_cons_seq_length


def _truncate_seq_pair(tokens_a, tokens_b, max_length):
    """Truncates a sequence pair in place to the maximum length."""
    while True:
        total_length = len(tokens_a) + len(tokens_b)
        if total_length <= max_length:
            break
        if len(tokens_a) > len(tokens_b):
            tokens_a.pop(0)  # For dialogue context
        else:
            tokens_b.pop()
            
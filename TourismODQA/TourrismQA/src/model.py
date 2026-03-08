import math
from copy import deepcopy
import time
import numpy as np
import einops
import torch
import torch.nn as nn
import torch.nn.functional as F
from .rspmm import generalized_rspmm
from concurrent.futures import ThreadPoolExecutor


try:
    from sentence_transformers import SentenceTransformer
    import faiss
    TEXT_RETRIEVAL_AVAILABLE = True
except ImportError:
    TEXT_RETRIEVAL_AVAILABLE = False
    print("提示：未安装sentence-transformers/faiss，将禁用文本检索功能（仅使用图结构）")

class LightweightTextRetrieval(nn.Module):
    def __init__(self, dataset_name, num_entities, num_relations, hidden_dim=256, top_k=100):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.top_k = top_k
        self.dataset_name = dataset_name
        self.num_entities = num_entities
        self.num_relations = num_relations

        # 强制禁用文本检索（避免依赖问题，也可保留但需修复设备）
        self._disable_retrieval = True
        print("提示：已强制禁用文本检索功能，仅使用图结构逻辑")
        return

        self._disable_retrieval = False

        # 1. 加载轻量级预训练文本编码器（冻结，无需微调）
        self.text_encoder = SentenceTransformer('all-MiniLM-L6-v2')
        for param in self.text_encoder.parameters():
            param.requires_grad = False

        # 2. 自动生成默认文本描述（无外部路径）
        self.entity_texts = [f"{dataset_name}_entity_{i}" for i in range(num_entities)]
        self.relation_texts = [f"{dataset_name}_relation_{i}" for i in range(num_relations)]

        # 3. 文本向量化 + 投影到图模型维度（先转到CPU，后续动态移到模型设备）
        self.entity_emb = torch.tensor(
            self.text_encoder.encode(self.entity_texts, convert_to_numpy=True),
            dtype=torch.float32
        ).cpu()  # 先存在CPU，避免占用GPU内存
        self.relation_emb = torch.tensor(
            self.text_encoder.encode(self.relation_texts, convert_to_numpy=True),
            dtype=torch.float32
        ).cpu()

        # 4. 文本特征投影层（对齐图模型维度）
        self.entity_proj = nn.Linear(self.entity_emb.shape[-1], hidden_dim)
        self.relation_proj = nn.Linear(self.relation_emb.shape[-1], hidden_dim)

        # 5. 构建FAISS索引（高效余弦检索）
        self._build_faiss_index()

    def _build_faiss_index(self):
        """构建实体文本索引"""
        entity_feat = F.normalize(self.entity_proj(self.entity_emb), dim=-1).detach().cpu().numpy()
        self.index = faiss.IndexFlatIP(self.hidden_dim)  # 内积索引（归一化后等价余弦）
        self.index.add(entity_feat)

    def retrieve_candidates(self, batch_size, device):
        """
        生成查询文本并检索候选实体（无外部查询输入时，用默认文本）
        返回：候选索引 + 候选文本特征（适配batch维度）
        """
        if self._disable_retrieval:
            # 禁用检索时返回全量实体索引（确保在指定设备上）
            candidate_indices = torch.arange(self.num_entities).unsqueeze(0).repeat(batch_size, 1).to(device)
            candidate_text_emb = torch.zeros(batch_size, self.num_entities, self.hidden_dim).to(device)
            return candidate_indices, candidate_text_emb

        # 生成默认查询文本（与实体文本格式对齐）
        query_texts = [f"query_{self.dataset_name}_entity_{i}" for i in range(batch_size)]
        query_emb = torch.tensor(
            self.text_encoder.encode(query_texts, convert_to_numpy=True),
            dtype=torch.float32,
            device=device  # 直接加载到模型设备
        )
        query_emb = F.normalize(self.entity_proj(query_emb), dim=-1)

        # FAISS检索Top-K候选（仅CPU计算）
        distances, indices = self.index.search(query_emb.detach().cpu().numpy(), self.top_k)
        candidate_indices = torch.tensor(indices, dtype=torch.long, device=device)

        entity_emb_device = self.entity_emb.to(device)  # 动态同步到模型设备
        candidate_text_emb = self.entity_proj(entity_emb_device)[candidate_indices]
        
        return candidate_indices, candidate_text_emb

    def get_full_text_emb(self, device):
        """获取全量实体的文本特征（用于融合）"""
        if self._disable_retrieval:
            return torch.zeros(self.num_entities, self.hidden_dim).to(device)
        

        entity_emb_device = self.entity_emb.to(device)
        return F.normalize(self.entity_proj(entity_emb_device), dim=-1)

class DualFFN(nn.Module):
    def __init__(self, hidden_dim, drop):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.drop = drop
        
        self.fc1 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = F.dropout(x, p=self.drop, training=self.training)
        x = self.fc2(x)
        return x

class DualVLayer(nn.Module):
    def __init__(self, num_relation, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_relation = num_relation
        
        self.fc_pna = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc_z = nn.Linear(self.hidden_dim, self.hidden_dim*self.num_relation)
        self.fc_out = nn.Sequential(nn.Linear(self.hidden_dim, self.hidden_dim), nn.ReLU(), 
                                    nn.Linear(self.hidden_dim, self.hidden_dim))
        self.beta = nn.Parameter(torch.empty(1, self.hidden_dim))
        nn.init.normal_(self.beta)
        self.eps = torch.nn.Parameter(torch.tensor([0.0]))
        self.norm = nn.LayerNorm(self.hidden_dim)
        
        self.fc_readout_i = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc_readout_o = nn.Linear(self.hidden_dim, self.hidden_dim)
        
    def forward(self, x, z, r_index, graph, graph_mask=None):
        batch_size = x.size(0)
        V = x.size(1)
        R = self.num_relation
        
        split = lambda t: einops.rearrange(t, 'b l d -> l (b d)')
        merge = lambda t: einops.rearrange(t, 'l (b d) -> b l d', b=batch_size)
        
        z = einops.rearrange(self.fc_z(z), 'b (r d) -> b r d', r=R)
        
        edge_index = graph.edge_index if graph_mask is None else graph.edge_index[graph_mask]
        
        output = generalized_rspmm(edge_index[:, [0, 2]].transpose(0, 1), edge_index[:, 1], torch.ones_like(edge_index[:, 0]).float(),
                                   relation=split(z.float()), input=split(x.float()))
        output = merge(output)

        x_shortcut = x
        x = self.fc_out(output + self.beta * x) 
        x = self.norm(x)
        x = x + x_shortcut
        return x

class DualLayer(nn.Module):
    def __init__(self,layer_index, num_relation, num_qk_layer, num_v_layer, hidden_dim, num_heads, drop):
        super().__init__()
        self.num_relation = num_relation
        self.num_qk_layer = num_qk_layer
        self.num_v_layer = num_v_layer
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.drop = drop
        self.head_dim=hidden_dim // num_heads
        self.dummy_param = nn.Parameter(torch.zeros(1))
        
        layer = DualVLayer(self.num_relation, self.hidden_dim)
        self.v_layers = nn.ModuleList([deepcopy(layer) for _ in range(self.num_v_layer)])

        self.fc_v_x = nn.Sequential(nn.Linear(self.hidden_dim*3, self.hidden_dim), nn.ReLU(), 
                                    nn.Linear(self.hidden_dim, self.hidden_dim))
        self.fc_attn = nn.Linear(self.hidden_dim//self.num_heads*2, self.hidden_dim//self.num_heads)
        self.fc_attn_value = nn.Linear(self.hidden_dim*2, self.hidden_dim)
        self.fc_to_v = nn.Linear(self.hidden_dim, self.hidden_dim)

        self.ffn = DualFFN(self.hidden_dim, self.drop)
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.attn_norm = nn.LayerNorm(self.hidden_dim)
        
        self.W_q = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.W_k = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.W_v = nn.Linear(self.hidden_dim, self.hidden_dim)

    @property
    def device(self):
        return self.dummy_param.device
    
    def attn(self, q, k, v, return_attn=False, prototype_index=None):
        split = lambda t: einops.rearrange(t, 'b l (h d) -> b h l d', h=self.num_heads) 
        merge = lambda t: einops.rearrange(t, 'b h l d -> b l (h d)')
        norm = lambda t: F.normalize(t, dim=-1)
        
        batch_size = q.size(0)
        num_node = q.size(1)
        
        q, k, v = map(split, [q, k, v])
        q, k = map(norm, [q, k])

        full_rank_term = torch.eye(k.size(-1)).to(self.device)
        full_rank_term = einops.repeat(full_rank_term, 'd D -> b h d D', b=batch_size, h=self.num_heads)
        kvs = einops.einsum(k, v, 'b h v d, b h v D -> b h d D')
        numerator =  einops.einsum(q, kvs, 'b h v d, b h d D -> b h v D')
        numerator = numerator + einops.reduce(v, 'b h (v w) d -> b h w d', 'sum', w=1) + v*num_node
                    
        denominator = einops.einsum(q, einops.reduce(k, 'b h v d -> b h d', 'sum'), 'b h v d, b h d -> b h v')
        denominator = denominator + torch.full(denominator.shape, fill_value=num_node).to(self.device) + num_node
        denominator = einops.rearrange(denominator, 'b h (v w) -> b h v w', w=1)

        output = numerator / denominator
        output = merge(output)
        
        return output
    
    def mpnn(self, h_index, r_index, x, z, graph, graph_mask, text_emb=None, return_attn=False, prototype=None):
        batch_size = x.size(0)
        v_x = torch.zeros(batch_size, graph.num_nodes, self.hidden_dim).to(self.device)
        v_x[torch.arange(batch_size).to(self.device), h_index] = 1
        
        # 融合图特征 + 位置特征 + 文本特征
        v_x = self.fc_v_x(torch.cat([x, v_x, text_emb], dim=-1))
        for layer in self.v_layers:
            v_x = layer(v_x, z, r_index, graph, graph_mask)
        return v_x

    def linear_attention(self, x, text_emb=None):
        # 文本特征残差融合
        x = x + text_emb
        q = self.W_q(x)
        k = self.W_k(x)
        v = self.W_v(x)

        x = x + self.attn(q, k, v)
        x = self.attn_norm(x)
        x = x + self.ffn(x)
        x = self.norm(x)
        return x

class Dual(nn.Module):
    def __init__(self, num_relation, num_layer, num_qk_layer, num_v_layer, hidden_dim, num_heads, drop, dataset_name, dataset_type):
        super().__init__()
        self.num_relation = num_relation
        self.num_layer = num_layer
        self.num_qk_layer = num_qk_layer
        self.num_v_layer = num_v_layer
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.drop = drop
        
        self.dummy_param = nn.Parameter(torch.zeros(1))
        self.weight = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))

        self.attn_q = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.attn_k = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.attn_v = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.attn_norm = nn.LayerNorm(self.hidden_dim)

        self.query_embedding = nn.Embedding(self.num_relation, self.hidden_dim)

        self.layers = nn.ModuleList([deepcopy(DualLayer(_,self.num_relation, self.num_qk_layer, self.num_v_layer, self.hidden_dim, self.num_heads, self.drop)) for _ in range(self.num_layer)])
       
        self.out = nn.Linear(self.hidden_dim , self.hidden_dim)
        self.mlp_out = nn.Sequential(nn.Linear(self.hidden_dim, self.hidden_dim),
                                     nn.ReLU(),
                                     nn.Linear(self.hidden_dim, 1))

        layer_v = DualVLayer(self.num_relation, self.hidden_dim)
        self.v_layers = nn.ModuleList([deepcopy(layer_v) for _ in range(self.num_v_layer)])
        
        self.fc_v_x = nn.Sequential(nn.Linear(self.hidden_dim*3, self.hidden_dim), nn.ReLU(), 
                                    nn.Linear(self.hidden_dim, self.hidden_dim))
        
        self.dataset_type = dataset_type
        self.dataset_name = dataset_name

        self.num_entities = 0  # 初始化实体数量
        if dataset_type[dataset_name] == 'transductive':
            if dataset_name == 'fb15k-237':
                self.num_entities = 14541
            elif dataset_name == 'wn18rr':
                self.num_entities = 40943
            elif dataset_name == 'nell-995':
                self.num_entities = 74536
            elif dataset_name == 'yago3-10':
                self.num_entities = 123182
            self.node_feat = nn.Embedding(self.num_entities, self.hidden_dim)  # 修复笔误
            self.node_feat.weight.requires_grad = False
        else:
            self.node_feat = None
            # 归纳式数据集默认实体数量（可根据实际调整）
            self.num_entities = 10000  

        self.text_retrieval = LightweightTextRetrieval(
            dataset_name=dataset_name,
            num_entities=self.num_entities,
            num_relations=num_relation,
            hidden_dim=hidden_dim,
            top_k=100  # 低级检索Top-K（可配置）
        )

        self.text_graph_weight = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    @property
    def device(self):
        return self.dummy_param.device
    
    def forward(self, batched_data):
        h_index, r_index, graph, graph_mask = (batched_data['h_index'], 
                                               batched_data['r_index'], 
                                               batched_data['graph'], 
                                               batched_data.get('graph_mask', None))
        
        batch_size = h_index.size(0)
        z = self.query_embedding(r_index)

        # 1. 低级检索：文本索引筛选候选实体（无外部输入时用默认文本）
        candidate_indices, candidate_text_emb = self.text_retrieval.retrieve_candidates(batch_size, self.device)

        # 2. 初始化图特征
        if self.dataset_type[self.dataset_name] == 'transductive':
            x_ = self.node_feat.weight.unsqueeze(0).repeat(batch_size, 1, 1)
            # 提取候选实体的图特征
            candidate_graph_emb = torch.gather(
                x_, dim=1,
                index=candidate_indices.unsqueeze(-1).repeat(1, 1, self.hidden_dim)
            )
        else:
            x_ = torch.zeros((batch_size, graph.num_nodes, self.hidden_dim), device=self.device)
            candidate_graph_emb = torch.zeros(batch_size, candidate_indices.shape[1], self.hidden_dim).to(self.device)

        # 3. 获取全量文本特征（用于融合到MPNN）
        full_text_emb = self.text_retrieval.get_full_text_emb(self.device)
        full_text_emb = full_text_emb.unsqueeze(0).repeat(batch_size, 1, 1)  # [B, N, D]

        # 4. 图-文本特征融合（可学习权重）
        text_weight = torch.sigmoid(self.text_graph_weight)
        # 初始化特征融合
        x_ = text_weight * x_ + (1 - text_weight) * full_text_emb

        # 5. 初始消息传递（融合文本特征）
        v_x = torch.zeros(batch_size, graph.num_nodes, self.hidden_dim).to(self.device)
        v_x[torch.arange(batch_size).to(self.device), h_index] = 1
        # 拼接图特征+位置特征+文本特征
        v_x = self.fc_v_x(torch.cat([x_, v_x, full_text_emb], dim=-1))
 
        for layer in self.v_layers:
            v_x = layer(v_x, z, r_index, graph, graph_mask)
        x = v_x

        # 6. 逐层执行双分支计算（融合文本特征）
        for layer in self.layers:
            mpnn_future = torch.jit.fork(layer.mpnn, h_index, r_index, x, z, graph, graph_mask, full_text_emb)
            l_a_future = torch.jit.fork(layer.linear_attention, x, full_text_emb)
            local = torch.jit.wait(mpnn_future)
            glob = torch.jit.wait(l_a_future)
            weight = torch.sigmoid(self.weight)
            x = weight * local + (1 - weight) * glob

        # 7. 提取候选实体的最终特征（适配双层检索）
        feat = torch.gather(
            x, dim=1,
            index=candidate_indices.unsqueeze(-1).repeat(1, 1, self.hidden_dim)
        )
        feat = self.out(feat)
        score = self.mlp_out(feat).squeeze(-1)


        if score.shape[1] != graph.num_nodes:
            full_score = torch.zeros(batch_size, graph.num_nodes, device=self.device)
            full_score.scatter_(dim=1, index=candidate_indices, src=score)
            full_feat = torch.zeros(batch_size, graph.num_nodes, self.hidden_dim, device=self.device)
            full_feat.scatter_(dim=1, index=candidate_indices.unsqueeze(-1).repeat(1, 1, self.hidden_dim), src=feat)
            return full_score, full_feat
        return score, feat

def create_projection_matrix(m, d, seed=0, scaling=0, struct_mode=False):
    nb_full_blocks = int(m/d)
    block_list = []
    current_seed = seed.item()
    for _ in range(nb_full_blocks):
        if struct_mode:
            q = create_products_of_givens_rotations(d, current_seed)
        else:
            unstructured_block = torch.randn((d, d), generator=torch.Generator().manual_seed(current_seed)) * math.sqrt(2)
            q, _ = torch.linalg.qr(unstructured_block)
            q = torch.t(q)
        block_list.append(q)
        current_seed += 1
    remaining_rows = m - nb_full_blocks * d
    if remaining_rows > 0:
        if struct_mode:
            q = create_products_of_givens_rotations(d, current_seed)
        else:
            unstructured_block = torch.randn((d, d), generator=torch.Generator().manual_seed(current_seed)) * math.sqrt(2)
            q, _ = torch.linalg.qr(unstructured_block)
            q = torch.t(q)
        block_list.append(q[0: remaining_rows])
    final_matrix = torch.vstack(block_list)

    current_seed += 1
    if scaling == 0:
        multiplier = torch.norm(torch.randn((m, d), generator=torch.Generator().manual_seed(current_seed)), dim=1) * math.sqrt(2)
    elif scaling == 1:
        multiplier = torch.sqrt(torch.tensor(float(d))) * torch.ones(m)
    else:
        raise ValueError("Scaling must be one of {0, 1}. Was %s" % scaling)

    return torch.matmul(torch.diag(multiplier), final_matrix)

def create_products_of_givens_rotations(dim, seed):
    nb_givens_rotations = dim * int(math.ceil(math.log(float(dim))))
    q = np.eye(dim, dim)
    rng = np.random.default_rng(seed)
    for _ in range(nb_givens_rotations):
        random_angle = math.pi * rng.uniform()
        random_indices = rng.choice(dim, 2)
        index_i = min(random_indices[0], random_indices[1])
        index_j = max(random_indices[0], random_indices[1])
        slice_i = q[index_i]
        slice_j = q[index_j]
        new_slice_i = math.cos(random_angle) * slice_i + math.cos(random_angle) * slice_j
        new_slice_j = -math.sin(random_angle) * slice_i + math.cos(random_angle) * slice_j
        q[index_i] = new_slice_i
        q[index_j] = new_slice_j
    return torch.tensor(q, dtype=torch.float32)

# ===================== 测试代码（验证运行） =====================
if __name__ == "__main__":
    # 初始化模型
    model = Dual(
        num_relation=237, num_layer=2, num_qk_layer=1, num_v_layer=1,
        hidden_dim=256, num_heads=4, drop=0.1,
        dataset_name='fb15k-237', dataset_type={'fb15k-237': 'transductive'}
    ).to('cuda' if torch.cuda.is_available() else 'cpu')

    batch_size = 2
    batched_data = {
        'h_index': torch.tensor([100, 200], device=model.device),
        'r_index': torch.tensor([10, 20], device=model.device),
        'graph': type('Graph', (), {
            'edge_index': torch.tensor([[0,1,2], [0,1,2], [1,2,3]], device=model.device),
            'num_nodes': 14541
        }),
        'graph_mask': None
    }

    with torch.no_grad():
        score, feat = model(batched_data)
        print(f"Score shape: {score.shape}")  # [2, 14541]（与原输出维度一致）
        print(f"Feat shape: {feat.shape}")    # [2, 14541, 256]
        print("模型运行成功！")
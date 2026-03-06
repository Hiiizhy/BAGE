import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dgl.nn.pytorch import GraphConv
from dgl.nn.pytorch.glob import SumPooling, GlobalAttentionPooling, MaxPooling
from utils import *


class PointWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_units, dropout_rate):

        super(PointWiseFeedForward, self).__init__()

        self.conv1 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = torch.nn.Dropout(p=0.5)
        self.relu = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = torch.nn.Dropout(p=0.5)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2)
        outputs += inputs
        return outputs

class MLP2(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(MLP2, self).__init__()
        self.fcs = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
            nn.ReLU()
        )
        self.linear_shortcut = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.fcs(x) + self.linear_shortcut(x)

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(MLP, self).__init__()
        self.fcs = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
            nn.ReLU()
        )
        self.linear_shortcut = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.fcs(x) + self.linear_shortcut(x)

class GCN(nn.Module):
    def __init__(self, in_dim, out_dim, num_layers, norm):
        super(GCN, self).__init__()

        self.num_layers = num_layers
        self.layers = nn.ModuleList()

        self.layers.append(GraphConv(in_dim, out_dim, bias=False, norm=norm, activation = nn.PReLU()))
        self.pooling = SumPooling()
        gate_nn = torch.nn.Linear(out_dim, 1)
        self.maxPooling = MaxPooling()

        for _ in range(num_layers - 1):
            self.layers.append(GraphConv(out_dim, out_dim, bias=False, norm=norm, activation = nn.PReLU()))

    def forward(self, graph, feat, edge_weight = None):
        h = self.layers[0](graph, feat, edge_weight=edge_weight)  # [node, dim]
        hg = self.pooling(graph, h)  # sumPooling  [batch, dim]
        hl = self.maxPooling(graph, h)  # [batch, dim]

        for idx in range(self.num_layers - 1):
            h = self.layers[idx + 1](graph, h, edge_weight=edge_weight)
            hg = torch.cat((hg, self.pooling(graph, h)), -1)  # [batch,64]
            hl = torch.cat((hl, self.maxPooling(graph,h)), -1)  # [batch,64]

        return h, hg, hl

class Model(nn.Module):
    def __init__(self, config, numItems, in_dim):
        super(Model, self).__init__()

        self.config = config
        self.dim = self.config.dim
        self.device = config.device
        self.num_heads = config.num_heads
        self.nitems = numItems
        self.itemEmb = nn.Embedding(numItems + 1, self.dim, padding_idx=config.padIdx)

        self.out = nn.Linear(self.dim, numItems)
        self.his_linear_embds = nn.Linear(numItems, self.dim)
        self.gate_his = nn.Linear(self.dim, 1)

        out_dim = config.dim
        num_layers = config.n_layers
        self.local_mlp = MLP(out_dim, out_dim)
        self.global_mlp = MLP(num_layers * out_dim, out_dim)
        self.globalocal_mlp = MLP(num_layers * out_dim, out_dim)
        self.encoder1 = GCN(in_dim, out_dim, num_layers, norm='both')
        self.encoder2 = GCN(in_dim, out_dim, num_layers, norm='none')
        self.nnTrans1 = MLP2(out_dim*2, out_dim)
        self.nnTrans2 = MLP2(out_dim*3, out_dim)

        self.rnn = nn.LSTM(
            input_size=self.dim,
            hidden_size=self.dim,
            # bidirectional=True,
            dropout=0.5,
            num_layers=2,
            batch_first=True,
        )
        self.rnn.flatten_parameters()
        self.dropout = nn.Dropout(0.5)

        self.pos_emb = torch.nn.Embedding(config.maxlen, self.dim)

        self.attention_layernorms = torch.nn.ModuleList()
        self.attention_layers = torch.nn.ModuleList()
        self.forward_layernorms = torch.nn.ModuleList()
        self.forward_layers = torch.nn.ModuleList()

        self.last_layernorm = torch.nn.LayerNorm(config.dim, eps=1e-8)

        for _ in range(config.num_blocks):
            new_attn_layernorm = torch.nn.LayerNorm(self.dim, eps=1e-8)
            self.attention_layernorms.append(new_attn_layernorm)

            new_attn_layer = torch.nn.MultiheadAttention(self.dim, self.num_heads, 0.5)
            self.attention_layers.append(new_attn_layer)

            new_fwd_layernorm = torch.nn.LayerNorm(self.dim, eps=1e-8)
            self.forward_layernorms.append(new_fwd_layernorm)

            new_fwd_layer = PointWiseFeedForward(self.dim, 0.5)
            self.forward_layers.append(new_fwd_layer)


    def forward(self, graph1, graph2, feat, edge_weight, graph_id, seq, offset, uHis, iHis, his, device):
        # 1. Graphical Behavior Modeling: Learning from Transition and Exploratory Graphs
        local_v1, global_v1, globalocal_v1 = self.encoder1(graph1, feat)
        local_v2, global_v2, globalocal_v2 = self.encoder2(graph2, feat, edge_weight=edge_weight)

        batch = seq.shape[0]  # batch
        self.max_seq = seq.shape[1]  # L
        self.max_bas = seq.shape[2]  # B

        embs = self.itemEmb(seq)  # [batch, L, B, d]
        embs_sum = torch.sum(embs, dim=2)  # [batch,L,d]


        # 2. Sequential Behavior Modeling: Capturing sequential transitions between sets
        embs_seq = self.log2feats(embs_sum)
        batch_seq = torch.sum(embs_seq, dim=1)  # [batch, d]

        # 3. Behavior-aware Representation Learning: Multi-level MLP mapping
        local_v1 = self.local_mlp(local_v1)  # [node,dim]
        local_v2 = self.local_mlp(local_v2)  # [node ,dim]
        global_v1 = self.global_mlp(global_v1)  # [batch,dim]
        global_v2 = self.global_mlp(global_v2)  # [batch,dim]
        globalocal_v1 = self.globalocal_mlp(globalocal_v1)  # [batch,dim]
        globalocal_v2 = self.globalocal_mlp(globalocal_v2)  # [batch,dim]

        # 4. Cross-Information Contrastive Learning Module
        loss1 = local_global_loss_(local_v1, globalocal_v2, graph_id)
        loss2 = local_global_loss_(local_v2, globalocal_v1, graph_id)
        loss3 = local_global_loss_(local_v1, global_v2, graph_id)
        loss4 = local_global_loss_(local_v2, global_v1, graph_id)
        loss_1 = (loss1 + loss2) / 2
        loss_2 = (loss3 + loss4) /2
        loss = loss_1 + loss_2

        # 5. Adaptive Gating Fusion Module
        global_agg = self.nnTrans1(torch.cat([global_v1, global_v2], dim=1))
        local_agg = self.nnTrans1(torch.cat([globalocal_v1, globalocal_v2], dim=1))
        # seq, global, local
        agg = torch.tanh(self.nnTrans2(torch.cat([batch_seq, global_agg, local_agg], dim=1)))

        # Final Interest Inference
        result = self.DiversityPredictor(agg, uHis)
        return result, loss

    def log2feats(self, log_seqs):
        positions = np.tile(np.array(range(log_seqs.shape[1])), [log_seqs.shape[0], 1])
        log_seqs += self.pos_emb(torch.LongTensor(positions).to(self.device))
        seqs = self.dropout(log_seqs)

        tl = seqs.shape[1]
        attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool, device=self.device))

        for i in range(len(self.attention_layers)):
            seqs = torch.transpose(seqs, 0, 1)
            Q = self.attention_layernorms[i](seqs)  # [L,batch,dim]
            mha_outputs, _ = self.attention_layers[i](Q, seqs, seqs, attn_mask=attention_mask)  # [L,batch,dim]

            seqs = Q + mha_outputs
            seqs = torch.transpose(seqs, 0, 1)  # [batch,L,B]

            seqs = self.forward_layernorms[i](seqs)
            seqs = self.forward_layers[i](seqs)

        log_feats = self.last_layernorm(seqs)

        return log_feats  # [batch,L,b]

    def CL(self, graph1, graph2):
        loss_cl = 0
        res_cl = torch.tanh(graph1)  # [batch,dim]
        res_ccl = torch.tanh(graph2)  # [batch,dim]
        loss_contrast = self.cl_loss(res_cl, res_ccl)  # [batch,dim]
        loss_cl += loss_contrast.mean()
        return loss_cl

    def DiversityPredictor(self, agg, uHis):
        scores_trans = self.out(agg)
        scores_trans = F.softmax(scores_trans, dim=-1)  # [batch,n]

        hisEmb = self.his_linear_embds(uHis)  # [batch,n] -> [batch,dim]

        # [h1 -> 1]
        gate = torch.sigmoid(self.gate_his(hisEmb) + self.gate_his(agg))  # value
        res = gate * scores_trans + (1 - gate) * uHis  # [batch, n]
        return res

    def sim(self, z1: torch.Tensor, z2: torch.Tensor):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())

    def cl_loss(self, z1: torch.Tensor, z2: torch.Tensor):
        tau = 0.6
        f = lambda x: torch.exp(x / tau)
        refl_sim = f(self.sim(z1, z1))
        between_sim = f(self.sim(z1, z2))
        return -torch.log(between_sim.diag() / (refl_sim.sum(1) + between_sim.sum(1) - refl_sim.diag()))
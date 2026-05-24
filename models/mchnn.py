import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_scatter
from torch_scatter import scatter_softmax, scatter_sum, scatter_mean

class MCHNNLayer(nn.Module):

    def __init__(self, hidden_channels, num_chunks, dropout=0.5, use_latent_he_types=True, use_gate=True, num_hyperedges=None, attn_temp=1.0):
        super().__init__()

        self.hidden_channels = hidden_channels
        self.num_chunks = num_chunks
        self.total_dim = hidden_channels * num_chunks
        self.use_latent_he_types = use_latent_he_types
        self.use_gate = use_gate
        self.attn_temp = attn_temp
        self.num_hyperedges = num_hyperedges

        self.n_proj = nn.Linear(self.total_dim, self.hidden_channels)
        self.he_proj = nn.Linear(self.total_dim, self.hidden_channels)

        self.att_HE2N = nn.Linear(self.hidden_channels * 2, self.num_chunks)

        self.gate_linear = nn.Linear(self.total_dim, self.num_chunks)

    def reset_parameters(self):

        self.n_proj.reset_parameters()
        self.he_proj.reset_parameters()
        self.att_HE2N.reset_parameters()
        self.gate_linear.reset_parameters()

    def forward(self, X, vertex, edges, he_size, all_he_type_embedding=None, capture_he_repr=False):
        num_nodes = X.shape[0]

        node_features_on_incidences = X[vertex]

        he_features_flat = scatter_mean(node_features_on_incidences, edges, dim=0, dim_size=self.num_hyperedges)

        he_chunks = he_features_flat.view(self.num_hyperedges, self.num_chunks, self.hidden_channels)
        if capture_he_repr:
            he_readout_chunks = he_chunks
            if self.use_latent_he_types and all_he_type_embedding is not None:
                he_readout_chunks = he_readout_chunks + all_he_type_embedding.unsqueeze(1)
            self.last_he_repr_flat = he_readout_chunks.flatten(1)

        node_chunks = X.view(num_nodes, self.num_chunks, self.hidden_channels)
        node_chunks_on_incidences = node_chunks[vertex]
        he_chunks_on_incidences = he_chunks[edges]

        node_repr_agg = self.n_proj(node_chunks_on_incidences.flatten(1))
        he_repr_agg = self.he_proj(he_chunks_on_incidences.flatten(1))

        if self.use_latent_he_types:
            he_type_embedding = all_he_type_embedding[edges]
            interaction_HE2N = torch.cat([node_repr_agg, he_repr_agg + he_type_embedding], dim=-1)
        else:
            interaction_HE2N = torch.cat([node_repr_agg, he_repr_agg], dim=-1)

        att_scores_HE2N = self.att_HE2N(interaction_HE2N)
        att_weights_HE2N = scatter_softmax(att_scores_HE2N / self.attn_temp, vertex, dim=0)

        if self.use_latent_he_types and all_he_type_embedding is not None:

            latent_type_reshaped = all_he_type_embedding.unsqueeze(1)

            latent_type_on_incidences = latent_type_reshaped[edges]

            he_chunks_on_incidences = he_chunks_on_incidences + latent_type_on_incidences

        weighted_he_chunks = he_chunks_on_incidences * att_weights_HE2N.unsqueeze(-1)

        if self.use_gate:

            gates = torch.sigmoid(self.gate_linear(X))
            gates_on_incidences = gates[vertex]
            gated_weighted_he_chunks = weighted_he_chunks * gates_on_incidences.unsqueeze(-1)
        else:
            gated_weighted_he_chunks = weighted_he_chunks

        node_update_flat = scatter_sum(gated_weighted_he_chunks.flatten(1), vertex, dim=0, dim_size=num_nodes)

        return node_update_flat

class MCHNN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, num_chunks,
                 dropout, input_dropout, normalization='layernorm', num_hyperedges=None,
                 use_he_latent_types=True, use_gate=True, he_latent_types=8, attn_temp=1.0, softmax_temp=1.0):
        super().__init__()

        self.total_hidden_dim = hidden_channels * num_chunks
        self.softmax_temp = softmax_temp

        self.use_he_latent_types = use_he_latent_types
        if self.use_he_latent_types:

            self.he_latent_type_logits = nn.Embedding(num_hyperedges, he_latent_types)

            self.he_latent_type_encoder = nn.Embedding(he_latent_types, hidden_channels)

        self.lin_in = nn.Linear(in_channels, self.total_hidden_dim)
        self.lin_out = nn.Linear(self.total_hidden_dim, out_channels)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(MCHNNLayer(hidden_channels, num_chunks, dropout, use_he_latent_types, use_gate, num_hyperedges, attn_temp))

            if normalization == 'layer':
                self.norms.append(nn.LayerNorm(self.total_hidden_dim))
            elif normalization == 'batch':
                self.norms.append(nn.BatchNorm1d(self.total_hidden_dim))
            elif normalization == 'none':
                self.norms.append(nn.Identity())
            else:
                raise ValueError(f"Normalization type '{normalization}' not supported.")

        self.input_dropout = input_dropout
        self.dropout = dropout

        self.params1 = list(self.lin_in.parameters()) + list(self.lin_out.parameters())
        self.params2 = list(self.convs.parameters()) + list(self.norms.parameters())

        self.decoupling_loss = 0
        self.balance_loss = 0

    def reset_parameters(self):
        self.lin_in.reset_parameters()
        self.lin_out.reset_parameters()
        if self.use_he_latent_types:
            self.he_latent_type_logits.reset_parameters()
            self.he_latent_type_encoder.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()
        for norm in self.norms:
            if hasattr(norm, 'reset_parameters'):
                norm.reset_parameters()

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        return_he_repr = getattr(data, 'return_he_repr', False)

        all_he_type_embedding = None
        if self.use_he_latent_types:

            hyperedge_soft_types = F.softmax(
                self.he_latent_type_logits.weight / self.softmax_temp,
                dim=-1
            )

            all_he_type_embedding = torch.matmul(hyperedge_soft_types, self.he_latent_type_encoder.weight)

        ones = torch.ones_like(edge_index[1], dtype=torch.float)
        he_size = scatter_sum(ones, edge_index[1], dim=0, dim_size=int(edge_index[1].max()) + 1).int()

        x = F.dropout(x, p=self.input_dropout, training=self.training)

        x = F.relu(self.lin_in(x))

        ego = x

        for i, conv in enumerate(self.convs):

            update_msg = conv(
                x, edge_index[0], edge_index[1], he_size, all_he_type_embedding,
                capture_he_repr=(return_he_repr and i == len(self.convs) - 1),
            )

            update_msg_dropped = F.dropout(update_msg, p=self.dropout, training=self.training)

            x = self.norms[i](ego + update_msg_dropped)

            x = F.relu(x)

        he_repr = None
        if return_he_repr and len(self.convs) > 0:
            he_repr = getattr(self.convs[-1], 'last_he_repr_flat', None)
            if he_repr is not None:
                he_repr = self.lin_out(he_repr)

        x = self.lin_out(x)
        if return_he_repr:
            return x, he_repr
        return x

import os
import pickle

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch_geometric.data import Data
from torch_sparse import coalesce

def load_LE_dataset(path, dataset):
    print(f"Loading {dataset} dataset...")
    idx_features_labels = np.genfromtxt(os.path.join(path, f"{dataset}.content"), dtype=np.dtype(str))
    features = sp.csr_matrix(idx_features_labels[:, 1:-1], dtype=np.float32)
    labels = torch.LongTensor(idx_features_labels[:, -1].astype(float))
    if labels.min() == 1:
        labels = labels - 1

    idx = np.array(idx_features_labels[:, 0], dtype=np.int32)
    idx_map = {j: i for i, j in enumerate(idx)}
    edges_unordered = np.genfromtxt(os.path.join(path, f"{dataset}.edges"), dtype=np.int32)
    edges = np.array(list(map(idx_map.get, edges_unordered.flatten())), dtype=np.int32).reshape(edges_unordered.shape)
    edge_index = edges.T
    assert edge_index[0].max() == edge_index[1].min() - 1
    assert len(np.unique(edge_index)) == edge_index.max() + 1

    num_nodes = edge_index[0].max() + 1
    num_hyperedges = edge_index[1].max() - num_nodes + 1
    edge_index = np.hstack((edge_index, edge_index[::-1, :]))
    data = Data(
        x=torch.FloatTensor(np.array(features[:num_nodes].todense())),
        edge_index=torch.LongTensor(edge_index),
        y=labels[:num_nodes],
    )
    total_num_node_id_he_id = len(np.unique(edge_index))
    data.edge_index, data.edge_attr = coalesce(data.edge_index, None, total_num_node_id_he_id, total_num_node_id_he_id)
    data.num_features = data.x.shape[-1]
    data.num_classes = len(np.unique(labels[:num_nodes].numpy()))
    data.num_nodes = num_nodes
    data.num_hyperedges = num_hyperedges
    return data

def load_citation_dataset(path, dataset):
    print(f"Loading hypergraph dataset from HyperGCN: {dataset}")
    with open(os.path.join(path, "features.pickle"), "rb") as f:
        features = pickle.load(f).todense()
    with open(os.path.join(path, "labels.pickle"), "rb") as f:
        labels = pickle.load(f)

    num_nodes, feature_dim = features.shape
    assert num_nodes == len(labels)
    print(f"number of nodes: {num_nodes}, feature dimension: {feature_dim}")
    features = torch.FloatTensor(features)
    labels = torch.LongTensor(labels)

    with open(os.path.join(path, "hypergraph.pickle"), "rb") as f:
        hypergraph = pickle.load(f)

    print(f"number of hyperedges: {len(hypergraph)}")
    edge_idx = num_nodes
    node_list = []
    edge_list = []
    for hyperedge in hypergraph.keys():
        nodes = hypergraph[hyperedge]
        node_list += list(nodes)
        edge_list += [edge_idx] * len(nodes)
        edge_idx += 1

    edge_index = np.array([node_list + edge_list, edge_list + node_list], dtype=np.int32)
    edge_index = torch.LongTensor(edge_index)
    data = Data(x=features, edge_index=edge_index, y=labels)
    total_num_node_id_he_id = edge_index.max() + 1
    data.edge_index, data.edge_attr = coalesce(data.edge_index, None, total_num_node_id_he_id, total_num_node_id_he_id)
    data.num_features = features.shape[-1]
    data.num_classes = len(np.unique(labels.numpy()))
    data.num_nodes = num_nodes
    data.num_hyperedges = len(hypergraph)
    return data

def load_cornell_dataset(path, dataset, feature_noise=0.1):
    print(f"Loading hypergraph dataset from Cornell: {dataset}")
    df_labels = pd.read_csv(os.path.join(path, f"node-labels-{dataset}.txt"), names=["node_label"])
    num_nodes = df_labels.shape[0]
    labels = df_labels.values.flatten()
    num_classes = df_labels.values.max()
    features = np.zeros((num_nodes, num_classes))
    features[np.arange(num_nodes), labels - 1] = 1
    features = np.random.normal(features, feature_noise, features.shape)
    print(f"number of nodes: {num_nodes}, feature dimension: {features.shape[1]}")
    features = torch.FloatTensor(features)
    labels = torch.LongTensor(labels)
    labels = labels - labels.min()

    node_list = []
    hyperedge_list = []
    hyperedge_id = num_nodes
    with open(os.path.join(path, f"hyperedges-{dataset}.txt"), "r") as f:
        for line in f:
            line = line.rstrip("\n")
            nodes = [int(x) for x in line.split(",")]
            node_list += nodes
            hyperedge_list += [hyperedge_id] * len(nodes)
            hyperedge_id += 1

    node_idx_min = np.min(node_list)
    node_list = [x - node_idx_min for x in node_list]
    edge_index = torch.LongTensor([node_list + hyperedge_list, hyperedge_list + node_list])
    data = Data(x=features, edge_index=edge_index, y=labels)
    assert data.y.min().item() == 0
    total_num_node_id_he_id = edge_index.max() + 1
    data.edge_index, data.edge_attr = coalesce(data.edge_index, None, total_num_node_id_he_id, total_num_node_id_he_id)
    data.num_features = features.shape[-1]
    data.num_classes = len(np.unique(labels.numpy()))
    data.num_nodes = num_nodes
    data.num_hyperedges = hyperedge_id - num_nodes
    return data

import os
import pickle

import torch
import torch_geometric
from torch_geometric.data import InMemoryDataset

from data_utils import load_LE_dataset, load_citation_dataset, load_cornell_dataset

class AddHypergraphSelfLoops(torch_geometric.transforms.BaseTransform):
    def __init__(self, ignore_repeat=True):
        super().__init__()
        self.ignore_repeat = ignore_repeat

    def __call__(self, data):
        edge_index = data.edge_index
        num_nodes = data.num_nodes
        num_hyperedges = data.num_hyperedges
        node_added = torch.arange(num_nodes, device=edge_index.device, dtype=torch.int64)

        if self.ignore_repeat:
            hyperedge_deg = torch.zeros(num_hyperedges, device=edge_index.device, dtype=torch.int64)
            hyperedge_deg = hyperedge_deg.scatter_add(0, edge_index[1], torch.ones_like(edge_index[1]))
            hyperedge_deg = hyperedge_deg[edge_index[1]]
            has_self_loop = torch.zeros(num_nodes, device=edge_index.device, dtype=torch.int64)
            has_self_loop = has_self_loop.scatter_add(0, edge_index[0], (hyperedge_deg == 1).long())
            node_added = node_added[has_self_loop == 0]

        hyperedge_added = torch.arange(num_hyperedges, num_hyperedges + node_added.shape[0])
        edge_index_added = torch.stack([node_added, hyperedge_added], 0)
        edge_index = torch.cat([edge_index, edge_index_added], -1)
        _, sorted_idx = torch.sort(edge_index[0])
        data.edge_index = edge_index[:, sorted_idx].long()
        data.num_hyperedges = num_hyperedges + node_added.shape[0]
        return data

class HypergraphDataset(InMemoryDataset):
    cocitation_list = ["cora", "citeseer", "pubmed"]
    coauthor_list = ["coauthor_cora"]
    le_list = ["ModelNet40", "NTU2012"]
    cornell_list = ["house-committees", "senate-committees"]
    existing_dataset = cocitation_list + coauthor_list + le_list + cornell_list

    @staticmethod
    def dataset_exists(name):
        return name in HypergraphDataset.existing_dataset

    def __init__(self, root, name, path_to_download="./raw_data", feature_noise=None, transform=None, pre_transform=None):
        assert self.dataset_exists(name), f"Dataset {name} is not defined"
        self.name = name
        self.feature_noise = feature_noise
        self.path_to_download = path_to_download
        self.root = root
        os.makedirs(root, exist_ok=True)
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        edge_index = self.data.edge_index
        _, sorted_idx = torch.sort(edge_index[0])
        edge_index = edge_index[:, sorted_idx].long()
        num_nodes, num_hyperedges = self.data.num_nodes, self.data.num_hyperedges
        assert (num_nodes + num_hyperedges - 1) == self.data.edge_index.max().item()
        cidx = torch.where(edge_index[0] == num_nodes)[0].min()
        self.data.edge_index = edge_index[:, :cidx].long()
        self.data.edge_index[1] -= num_nodes
        if self.transform is not None:
            self.data = self.transform(self.data)

    @property
    def raw_dir(self):
        return os.path.join(self.root, "raw")

    @property
    def processed_dir(self):
        return os.path.join(self.root, "processed")

    @property
    def raw_file_names(self):
        if self.feature_noise is not None:
            return [f"{self.name}_noise_{self.feature_noise}"]
        return [self.name]

    @property
    def processed_file_names(self):
        if self.feature_noise is not None:
            return [f"data_noise_{self.feature_noise}.pt"]
        return ["data.pt"]

    @property
    def num_features(self):
        return self.data.num_node_features

    @property
    def num_classes(self):
        return self.data.num_classes

    @staticmethod
    def save_data_to_pickle(data, save_dir, file_name):
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, file_name)
        with open(file_path, "bw") as f:
            pickle.dump(data, f)
        return file_path

    def download(self):
        for file_name in self.raw_file_names:
            path_raw_file = os.path.join(self.raw_dir, file_name)
            if os.path.isfile(path_raw_file):
                continue
            if not os.path.isdir(self.path_to_download):
                raise ValueError(f"Raw dataset path does not exist: {self.path_to_download}")

            if self.name in self.cocitation_list:
                raw_data = load_citation_dataset(path=self.path_to_download, dataset=self.name)
            elif self.name in self.coauthor_list:
                raw_data = load_citation_dataset(path=self.path_to_download, dataset=self.name.split("_")[-1])
            elif self.name in self.cornell_list:
                if self.feature_noise is None:
                    raise ValueError("feature_noise must be set for committee datasets")
                raw_data = load_cornell_dataset(path=self.path_to_download, dataset=self.name, feature_noise=float(self.feature_noise))
            elif self.name in self.le_list:
                raw_data = load_LE_dataset(path=self.path_to_download, dataset=self.name)
            else:
                raise ValueError(f"Dataset {self.name} is not defined")

            self.save_data_to_pickle(raw_data, save_dir=self.raw_dir, file_name=file_name)

    def process(self):
        file_path = os.path.join(self.raw_dir, self.raw_file_names[0])
        with open(file_path, "rb") as f:
            raw_data = pickle.load(f)
        raw_data = raw_data if self.pre_transform is None else self.pre_transform(raw_data)
        torch.save(self.collate([raw_data]), self.processed_paths[0])

    def __repr__(self):
        return f"{self.name}(feature_noise={self.feature_noise})"

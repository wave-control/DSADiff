import torch
import os
import bz2
import pickle
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from torch_geometric.data import Data
from model.data_utils import (preprocess, add_scaled_lattice_prop)
from model.dsadiff.diagnostics import DatasetDiagnostics
from model.dsadiff.control_vector import ControlVectorBuilder

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")





class MaterialDataset(Dataset):
    def __init__(self, data_dir, dataset, file, use_dsadiff=False):
        super().__init__()
        self.use_dsadiff = use_dsadiff
        self.dataset = dataset
        self.path = os.path.join(data_dir, dataset, file + ".csv")
        self.df = pd.read_csv(self.path)
        if self.dataset == 'perov_5':
            self.prop = ['heat_ref']
        elif self.dataset == 'carbon_24':
            self.prop = ["energy_per_atom"]
        elif self.dataset == 'mp_20':
            self.prop = ["formation_energy_per_atom", "band_gap", "e_above_hull"]

        self.niggli = True
        self.primitive = False
        self.graph_method = 'crystalnn'
        self.lattice_scale_method = 'scale_length'
        self.preprocess_workers = 30

        # print(self.path)
        # print(dataset)
        # print(file)
        #cache_path = os.path.join(data_dir, dataset, file + ".pbz2")
        cache_path = os.path.join(data_dir, dataset, f"{file}_long.pbz2")
        # print(cache_path)

        if os.path.exists(cache_path):
            print("Loading data...", end=" ", flush=True)
            with bz2.BZ2File(cache_path, "rb") as f:
                self.cached_data = pickle.load(f)
            print("done.")
        else:
            self.cached_data = preprocess(self.path,
                                      niggli=self.niggli,
                                      primitive=self.primitive,
                                      graph_method=self.graph_method,
                                      prop_list=self.prop)
            with bz2.BZ2File(cache_path, "wb", compresslevel=5) as f:
                pickle.dump(self.cached_data, f)

        for item in self.cached_data:
            if "text_long" in item and not isinstance(item["text_long"], torch.Tensor):
                item["text_long"] = torch.from_numpy(item["text_long"]).float()
        
        add_scaled_lattice_prop(self.cached_data, self.lattice_scale_method)
        self.lattice_scaler = None
        self.scaler = None

        self.dsa_diag = None
        self.control_builder = None
        if self.use_dsadiff:
            dsa_cache = os.path.join(
                data_dir, dataset, f"{file}_long_dsa_stats.pkl"
            )
            self.dsa_diag = DatasetDiagnostics.build_from_cached_data(
                self.cached_data, cache_path=dsa_cache
            )
            self.control_builder = ControlVectorBuilder(self.dsa_diag.gini)

    def __len__(self) -> int:
        return len(self.cached_data)

    def __getitem__(self, index):
        data_dict = self.cached_data[index]
        (frac_coords, atom_types, lengths, angles, edge_indices,to_jimages, num_atoms) = data_dict['graph_arrays']

        one_hot = np.zeros((len(atom_types), 100))
        for i in range(len(atom_types)):
            one_hot[i][atom_types[i]-1]=1

        text = data_dict['text_long']

        data = Data(
            frac_coords=torch.Tensor(frac_coords),
            atom_types=torch.LongTensor(atom_types),
            atom_types_one_hot=torch.Tensor(one_hot),
            lengths=torch.Tensor(lengths).view(1, -1),
            angles=torch.Tensor(angles).view(1, -1),
            edge_index=torch.LongTensor(edge_indices.T).contiguous(),  # shape (2, num_edges)
            to_jimages=torch.LongTensor(to_jimages),
            num_atoms=num_atoms,
            num_bonds=edge_indices.shape[0],
            num_nodes=num_atoms,
            text=text
        )
        if self.use_dsadiff and self.control_builder is not None:
            vec = self.control_builder.from_sample_diag(self.dsa_diag.per_sample[index])
            # Shape [1, dim]: PyG stacks graph-level tensors as [batch_size, dim].
            data.dsadiff = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)
            # Must not contain "index" in the name — PyG increments such keys by num_nodes when batching.
            data.dsa_sample_id = torch.tensor([index], dtype=torch.long)
        return data


def main():
    return None


if __name__ == "__main__":
    main()

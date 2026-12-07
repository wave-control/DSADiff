import os
import time
import torch
import argparse
import numpy as np
from tqdm import tqdm
from pathlib import Path
from config import config
from torch_geometric.data import Batch
from model.dataset import MaterialDataset
from torch_geometric.data import DataLoader
from model.diffusion import DSADiff
from model.dsadiff.training_policy import DSADiffPolicy
from model.dsadiff.control_vector import collate_dsadiff


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def checkpoint_has_dsadiff(state_dict) -> bool:
    return any(k.startswith("decoder.film_stack") for k in state_dict)


def infer_dsadiff_dim(state_dict) -> int:
    key = "decoder.film_stack.layers.0.gate_mlp.0.weight"
    if key in state_dict:
        return int(state_dict[key].shape[1])
    return 4


def prepare_batch(batch, model, device):
    batch = batch.to(device)
    if model.use_dsadiff:
        ctrl = collate_dsadiff(batch)
        if ctrl is not None:
            batch.dsadiff = ctrl.to(device)
    return batch

recommand_step_lr = {
    'csp':{
        "perov_5": 5e-7,
        "carbon_24": 5e-6,
        "mp_20": 1e-5,
        "mpts_52": 1e-5
    },
    'csp_multi':{
        "perov_5": 5e-7,
        "carbon_24": 5e-7,
        "mp_20": 1e-5,
        "mpts_52": 1e-5
    },
    'gen':{
        "perov_5": 1e-6,
        "carbon_24": 1e-5,
        "mp_20": 5e-6
    },
}

def lattices_to_params_shape(lattices):

    lengths = torch.sqrt(torch.sum(lattices ** 2, dim=-1))
    angles = torch.zeros_like(lengths)
    for i in range(3):
        j = (i + 1) % 3
        k = (i + 2) % 3
        angles[...,i] = torch.clamp(torch.sum(lattices[...,j,:] * lattices[...,k,:], dim = -1) / (lengths[...,j] * lengths[...,k]), -1., 1.)
    angles = torch.arccos(angles) * 180.0 / np.pi

    return lengths, angles



def reconstructon(loader, model, num_evals, step_lr = 1e-5):
    """
    reconstruct the crystals in <loader>.
    """
    frac_coords = []
    num_atoms = []
    atom_types = []
    lattices = []
    input_data_list = []
    for idx, batch in enumerate(loader):

        batch = prepare_batch(batch, model, device)
        batch_frac_coords, batch_num_atoms, batch_atom_types = [], [], []
        batch_lattices = []
        for eval_idx in range(num_evals):
            print(f'batch {idx+1} / {len(loader)}, sample {eval_idx+1} / {num_evals}')
            outputs, traj = model.sample(batch, step_lr=step_lr)
            batch_frac_coords.append(outputs['frac_coords'].detach().cpu())
            batch_num_atoms.append(outputs['num_atoms'].detach().cpu())
            batch_atom_types.append(outputs['atom_types'].detach().cpu())
            batch_lattices.append(outputs['lattices'].detach().cpu())

        frac_coords.append(torch.stack(batch_frac_coords, dim=0))
        num_atoms.append(torch.stack(batch_num_atoms, dim=0))
        atom_types.append(torch.stack(batch_atom_types, dim=0))
        lattices.append(torch.stack(batch_lattices, dim=0))

        input_data_list = input_data_list + batch.to_data_list()

    frac_coords = torch.cat(frac_coords, dim=1)
    num_atoms = torch.cat(num_atoms, dim=1)
    atom_types = torch.cat(atom_types, dim=1)
    lattices = torch.cat(lattices, dim=1)
    lengths, angles = lattices_to_params_shape(lattices)
    input_data_batch = Batch.from_data_list(input_data_list)

    return (frac_coords, atom_types, lattices, lengths, angles, num_atoms, input_data_batch)

def generation(loader, model, step_lr):
    frac_coords = []
    num_atoms = []
    atom_types = []
    lattices = []
    input_data_list = []
    for idx, batch in enumerate(loader):
        batch = prepare_batch(batch, model, device)
        outputs, traj = model.sample(batch, step_lr=step_lr)
        frac_coords.append(outputs['frac_coords'].detach().cpu())
        num_atoms.append(outputs['num_atoms'].detach().cpu())
        atom_types.append(outputs['atom_types'].detach().cpu())
        lattices.append(outputs['lattices'].detach().cpu())

    frac_coords = torch.cat(frac_coords, dim=0)
    num_atoms = torch.cat(num_atoms, dim=0)
    atom_types = torch.cat(atom_types, dim=0)
    lattices = torch.cat(lattices, dim=0)
    lengths, angles = lattices_to_params_shape(lattices)

    return (frac_coords, atom_types, lattices, lengths, angles, num_atoms)


def main(args):
    print("Arguments:", args)
    model_path = Path(args.model_path)
    root_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_text")

    chkpt_name = args.chkpt_path
    chkpt = torch.load(chkpt_name, map_location="cpu")
    state_dict = chkpt["model"]

    use_dsa = args.use_dsadiff
    if use_dsa is None:
        use_dsa = checkpoint_has_dsadiff(state_dict)

    eval_device = config.device
    if eval_device is None or not torch.cuda.is_available():
        eval_device = "cpu"

    dsa_policy = DSADiffPolicy() if use_dsa else None
    test_dataset = MaterialDataset(
        root_path,
        args.dataset,
        config.test_data,
        use_dsadiff=use_dsa,
    )
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, pin_memory=True)

    model = DSADiff(
        args.timesteps,
        use_dsadiff=use_dsa,
        dsa_policy=dsa_policy,
    ).to(eval_device)
    model.load_state_dict(state_dict)
    if use_dsa:
        print(f"DSADiff enabled for evaluation (control_dim={model.dsadiff_dim}).")

    task_key = 'csp' if args.num_evals == 1 else 'csp_multi'
    default_step_lr = recommand_step_lr[task_key].get(
        args.dataset, recommand_step_lr[task_key]["perov_5"]
    )
    step_lr = args.step_lr if args.step_lr >= 0 else default_step_lr
    device = eval_device

    if 'csp' in args.tasks:
        print('Evaluate model on the reconstruction task.')
        start_time = time.time()
        (frac_coords,  atom_types,_, lengths, angles,num_atoms, input_data_batch) = reconstructon(test_dataloader,model, args.num_evals, step_lr)
        print('Reconstruction Time :', time.time() - start_time)
        recon_out_name = 'eval_recon.pt'
        path = os.path.join(model_path, args.dataset)
        print(path)
        if not os.path.exists(path):
            os.makedirs(path)
        PATH = path + '/' + recon_out_name
        print('Saving Pt File..')
        print(PATH)
        torch.save({'input_data_batch': input_data_batch,
            'frac_coords': frac_coords,
            'num_atoms': num_atoms,
            'atom_types': atom_types,
            'lengths': lengths,
            'angles': angles,
            'time': time.time() - start_time
        }, PATH)
        print('Saving Pt File..Done')



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--tasks', nargs='+', default=['csp'])
    parser.add_argument('--chkpt_path', required=True, type=str)
    parser.add_argument('--batch_size', default=500, type=int)
    parser.add_argument('--step_lr', default=-1, type=float)
    parser.add_argument('--num_evals', default=1, type=int)
    parser.add_argument('--dataset', required=True, type=str, default='perov_5')
    parser.add_argument('--timesteps', type=int, default=1000)
    parser.add_argument(
        '--use_dsadiff',
        action='store_true',
        default=None,
        help='Force DSADiff on (default: auto-detect from checkpoint)',
    )
    parser.add_argument(
        '--no_dsadiff',
        action='store_true',
        help='Disable DSADiff even if checkpoint contains film_stack weights',
    )
    args = parser.parse_args()
    if args.no_dsadiff:
        args.use_dsadiff = False
    main(args)
    # main('gen/',"30112023","001402",'recon',8,4)
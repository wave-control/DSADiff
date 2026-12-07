import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import argparse
import torch
import numpy as np
from tqdm import tqdm
from time import time
from config import config
from model.diffusion import DSADiff
from torch_geometric.data import DataLoader
from model.dataset import MaterialDataset
from model.dsadiff.training_policy import DSADiffPolicy, CurriculumSampler
from model.dsadiff.control_vector import collate_dsadiff
from utils import configure_save_path, save_model, delete_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model_size(model):
    num_params = sum(p.numel() for p in model.parameters())
    return num_params * 4 / (1024 ** 2), num_params


def _batch_dsadiff(batch, device):
    ctrl = collate_dsadiff(batch)
    return ctrl.to(device) if ctrl is not None else None


def _batch_sample_weights(batch, loss_weights_np, device):
    if loss_weights_np is None or not hasattr(batch, "dsa_sample_id"):
        return None
    idx = batch.dsa_sample_id.view(-1).long().cpu().numpy()
    return torch.tensor(loss_weights_np[idx], dtype=torch.float32, device=device)


def train_epoch(dataloader, model, loss_weights_np=None):
    iters = len(dataloader)
    diff_losses = np.empty(iters)
    coord_losses = np.empty(iters)
    lattice_losses = np.empty(iters)
    for i, batch in enumerate(dataloader):
        batch = batch.to(device)
        if model.use_dsadiff and hasattr(batch, "dsadiff"):
            batch.dsadiff = _batch_dsadiff(batch, device)
        w = _batch_sample_weights(batch, loss_weights_np, device)
        loss, loss_lattice, loss_coord = model(batch, sample_weights=w)
        model.optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(model.parameters(), 1.0)
        model.optim.step()
        diff_losses[i] = loss.item()
        coord_losses[i] = loss_coord.item()
        lattice_losses[i] = loss_lattice.item()
    return diff_losses.mean(), coord_losses.mean(), lattice_losses.mean()


def validate(dataloader, model):
    iters = len(dataloader)
    diff_losses, coord_losses, lattice_losses = np.empty(iters), np.empty(iters), np.empty(iters)
    for i, batch in enumerate(dataloader):
        batch = batch.to(device)
        if model.use_dsadiff and hasattr(batch, "dsadiff"):
            batch.dsadiff = _batch_dsadiff(batch, device)
        loss, loss_lattice, loss_coord = model(batch, sample_weights=None)
        diff_losses[i] = loss.item()
        coord_losses[i] = loss_coord.item()
        lattice_losses[i] = loss_lattice.item()
    return diff_losses.mean(), coord_losses.mean(), lattice_losses.mean()


def train(train_dataloader, val_dataloader, test_dataloader, model, epochs, dataset, is_validate, train_dataset=None, dsa_policy=None):
    basedir = configure_save_path(dataset)
    path = os.path.join(basedir, config.file_name_model)
    figpath = os.path.join(basedir, config.file_name_plot)
    min_loss = 1e8
    best_epoch = None
    bs = train_dataloader.batch_size

    os.makedirs(figpath, exist_ok=True)
    out = open(os.path.join(figpath, "out.txt"), "w")
    best_model = model

    gini = train_dataset.dsa_diag.gini if train_dataset and getattr(train_dataset, "dsa_diag", None) else 0.0
    if dsa_policy:
        dsa_policy.dataset_gini = gini
        print(f"DSADiff: Gini={gini:.4f} | ρ/Gini reweight + curriculum")

    for epoch in tqdm(range(epochs)):
        t0 = time()
        loss_weights_np = None
        if dsa_policy and train_dataset and getattr(train_dataset, "dsa_diag", None):
            loss_weights_np = dsa_policy.loss_weights(train_dataset.dsa_diag, epoch, epochs)

        if dsa_policy and dsa_policy.curriculum and train_dataset and getattr(train_dataset, "dsa_diag", None):
            train_dataloader = DataLoader(
                train_dataset,
                batch_size=bs,
                sampler=CurriculumSampler(
                    train_dataset.dsa_diag, dsa_policy, epoch, epochs, len(train_dataset), config.SEED
                ),
                pin_memory=True,
            )
        else:
            train_dataloader = DataLoader(
                train_dataset if train_dataset else train_dataloader.dataset,
                batch_size=bs,
                shuffle=True,
                pin_memory=True,
            )

        loss, coord_loss, lattice_loss = train_epoch(train_dataloader, model, loss_weights_np)
        if is_validate:
            val_loss, val_coord_loss, val_lattice_loss = validate(val_dataloader, model)
        model.scheduler.step(loss)

        if loss < min_loss:
            save_model(model, f"{path}_{epoch:03d}.pt")
            if best_epoch is not None:
                delete_model(f"{path}_{best_epoch:03d}.pt")
            min_loss, best_epoch, best_model = loss, epoch, model
            best_str = "NEW BEST"
        else:
            best_str = f"best: {min_loss:.4f} @ {best_epoch}"

        if epoch % 10 == 0:
            print(
                f"Ep {epoch}/{epochs} loss {loss:.4f} coord {coord_loss:.4f} lat {lattice_loss:.4f} "
                f"[{time()-t0:.1f}s] {best_str}"
            )
            line = f"Epoch:{epoch} Loss:{round(loss,4)} Coord:{round(coord_loss,4)} Lat:{round(lattice_loss,4)}"
            if is_validate:
                line += f" ValC:{round(val_coord_loss,4)} ValL:{round(val_lattice_loss,4)}"
            out.write(line + "\n\n")

    _, tc, tl = validate(test_dataloader, model)
    out.write(f"Test Coord:{round(tc,4)} Lattice:{round(tl,4)}\n")
    save_model(best_model, f"{path}_final.pt")
    print("Saved", path)
    return model, path


def main(args):
    torch.manual_seed(config.SEED)
    dsa_policy = DSADiffPolicy(
        reweight=args.dsa_reweight,
        curriculum=args.dsa_curriculum,
        density_power=args.dsa_density_power,
        gini_power=args.dsa_gini_power,
        curriculum_warmup_epochs=args.dsa_curriculum_warmup,
    )
    model = DSADiff(
        args.timesteps,
        use_dsadiff=args.use_dsadiff,
        dsa_policy=dsa_policy,
    ).to(device)
    size_mb, n_params = get_model_size(model)
    print(f"Model: {n_params:,} params ({size_mb:.1f} MB)")
    if args.use_dsadiff:
        print("DSADiff: 4-D control vector (ρ + Gini) + FiLM adapter")

    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_text")
    train_ds = MaterialDataset(root, args.dataset, config.train_data, args.use_dsadiff)
    val_ds = MaterialDataset(root, args.dataset, config.eval_data, args.use_dsadiff)
    test_ds = MaterialDataset(root, args.dataset, config.test_data, args.use_dsadiff)

    train(train_dataloader := DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=True),
          DataLoader(val_ds, batch_size=args.batch_size, shuffle=True, pin_memory=True),
          DataLoader(test_ds, batch_size=args.batch_size, shuffle=True, pin_memory=True),
          model, args.epochs, args.dataset, args.is_validate, train_ds, dsa_policy if args.use_dsadiff else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--batch_size', type=int, default=512)
    p.add_argument('--dataset', required=True, type=str)
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--timesteps', type=int, default=1000)
    p.add_argument('--is-validate', type=bool, default=True)
    p.add_argument('--use_dsadiff', action='store_true')
    p.add_argument('--dsa_reweight', action='store_true', default=True)
    p.add_argument('--no_dsa_reweight', action='store_true')
    p.add_argument('--dsa_curriculum', action='store_true', default=True)
    p.add_argument('--no_dsa_curriculum', action='store_true')
    p.add_argument('--dsa_density_power', type=float, default=1.0)
    p.add_argument('--dsa_gini_power', type=float, default=1.0)
    p.add_argument('--dsa_curriculum_warmup', type=float, default=0.30)
    args = p.parse_args()
    if args.no_dsa_reweight:
        args.dsa_reweight = False
    if args.no_dsa_curriculum:
        args.dsa_curriculum = False
    main(args)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import anndata as ad
import scanpy as sc
import os
from sklearn.preprocessing import LabelEncoder
import json

import torch
import torchsde
from torchdyn.core import NeuralODE
from tqdm import tqdm
import pickle
from src.ode_helper_functions import *
from src.data_loading import preprocess_data, process_data, get_batch, get_batch_interpolation
from src.plots import plot_trajectories
from src.evaluate import *
from src.custom_prior import CustomPrior

from torchcfm.conditional_flow_matching import *
from torchcfm.models import MLP, GradModel, Graph_like_transformer
from torchcfm.utils import torch_wrapper

from sklearn.model_selection import train_test_split, KFold
import argparse

MODEL_REGISTRY = {
    "mlp": MLP,
    "graph_like_transformer": Graph_like_transformer,
    "gradmodel": GradModel,
    # Add more models here as needed
}


def train(params, n_times, X_phate, X_phate_conditional, device, fig_address, Spatial=[], Celltype_list=[], microenvironment_features=[], LR_features=[], train_idx=[], interpolation=False, custom_prior=None, day_index=None):
    use_cuda = torch.cuda.is_available()
    batch_size = params['batch_size']
    sigma = params['sigma']

    model_class = MODEL_REGISTRY.get(params['cfm_model'].lower())
    if model_class is None:
        raise ValueError(f"Unknown model: {params['cfm_model']}. Available: {list(MODEL_REGISTRY.keys())}")
    
    ot_cfm_model = model_class(
        dim=(params['dim']+1 if params['use_celltype_conditional'] else params['dim']),
        out_dim=params['out_dim'],
        time_varying=params['time_varying'],
        w=params['w']
    ).to(device)

    ot_cfm_optimizer = torch.optim.Adam(ot_cfm_model.parameters(), params['learning_rate'])
    if 'ot_method' in params and 'entropy_reg' in params:
        FM = ExactOptimalTransportConditionalFlowMatcher(sigma=params['sigma'], ot_method=params['ot_method'], entropy_reg=params['entropy_reg'])
    else:
        FM = ExactOptimalTransportConditionalFlowMatcher(sigma=params['sigma'])
    if custom_prior is not None:
        FM.ot_sampler.custom_prior = custom_prior

    losses = []
    for i in tqdm(range(params['n_epochs'])):
        ot_cfm_optimizer.zero_grad()
        if not interpolation:
            t, xt, ut, xt_conditional = get_batch(FM, X_phate, X_phate_conditional, batch_size, n_times, Spatial=Spatial, Celltype_list=Celltype_list, microenvironment_features=microenvironment_features, LR_features=LR_features, device=device, params=params, day_index=day_index)
        else:
            t, xt, ut, xt_conditional = get_batch_interpolation(FM, X_phate, X_phate_conditional, batch_size, n_times, Spatial=Spatial, Celltype_list=Celltype_list, microenvironment_features=microenvironment_features, LR_features=LR_features, device=device, params=params, train_idx=train_idx)
        if params['use_celltype_conditional']:
            cfm_input = torch.cat([xt, xt_conditional[:, None], t[:, None]], dim=-1)
        else:
            cfm_input = torch.cat([xt, t[:, None]], dim=-1)
        
        vt = ot_cfm_model(cfm_input)
        loss = torch.mean((vt - ut) ** 2)
        loss.backward()
        losses.append(loss.item())
        ot_cfm_optimizer.step()

    if FM.ot_sampler.n_plan_failures:
        print(f"WARNING: {FM.ot_sampler.n_plan_failures} minibatch OT plans failed and fell back to uniform")
    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.savefig(f"{fig_address}/loss_curve.png")
    plt.close()

    return ot_cfm_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CFM model with configurable parameters.")
    parser.add_argument("--train_config", type=str, default="v1", help="Name of the training config (without .json)")
    parser.add_argument("--h5ad_path", type=str, default="GSE232025_stereoseq.h5ad", help="Path to input h5ad file")
    parser.add_argument("--n_folds", type=int, default=1, help="Number of folds for cross-validation")
    parser.add_argument("--use_all_data", type=bool, default=False, help="Use all data for training")
    parser.add_argument("--new_experiment", type=str, default=None, help="there's several design choices for the experiment")
    parser.add_argument("--interpolation", type=bool, default=False, help="Use interpolation for training")
    parser.add_argument('--train_idx', nargs='+', type=int, help='List of training indices')
    parser.add_argument('--test_idx', nargs='+', type=int, help='List of test indices')
    parser.add_argument("--test_size", type=float, default=0.2, help="Test size")
    parser.add_argument("--config_dir", type=str, default="train_configs/post_prior_correction", help="Folder holding <train_config>.json")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (set once; batches differ across steps)")
    parser.add_argument("--custom_prior_dir", type=str, default=None, help="Overrides params['custom_prior_dir']")
    parser.add_argument("--prior_matrix", type=str, default=None,
                        help="One prior matrix for one time pair: a .npy (dense) or .npz (scipy.sparse) file of shape "
                             "(cells at time i, cells at time j) in h5ad order, or 'uniform'. Turns on the custom prior.")
    parser.add_argument("--prior_pair", type=str, default=None,
                        help="'i-j' time indices for --prior_matrix; default: first and last --train_idx (interpolation pair)")
    parser.add_argument("--prior_power", type=float, default=None, help="Overrides params['prior_power']")
    parser.add_argument("--n_epochs", type=int, default=None, help="Overrides params['n_epochs']")
    parser.add_argument("--fig_root", type=str, default="./experiment_figures", help="Where experiment folders go")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Write this run's outputs exactly here (overrides fig_root/new_experiment naming)")
    args = parser.parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    num_folds = args.n_folds
    use_all_data = args.use_all_data
    if args.out_dir is not None:
        fig_folder_address = args.out_dir
    elif args.new_experiment is not None:
        fig_folder_address = f'{args.fig_root}/use_all_data_{args.use_all_data}_{os.path.basename(args.h5ad_path).split("_")[0]}/{args.new_experiment}/{args.train_config}'
    else:
        fig_folder_address = f'{args.fig_root}/use_all_data_{args.use_all_data}_{os.path.basename(args.h5ad_path).split("_")[0]}/{args.train_config}'
    curr_i = 0
    if os.path.exists(fig_folder_address) and args.out_dir is None:
        while os.path.exists(fig_folder_address):
            fig_folder_address = fig_folder_address + f'_{curr_i}'
            curr_i += 1
    os.makedirs(fig_folder_address, exist_ok=True)
    
    print(f'fig_folder_address: {fig_folder_address}')

    h5ad_file = args.h5ad_path if os.path.exists(args.h5ad_path) else os.path.join(os.path.dirname(__file__), 'datasets/h5ad_processed_datasets', args.h5ad_path)
    scRNA = ad.read_h5ad(h5ad_file)
    total_times = len(scRNA.obs['day'].unique())
    cell_type_key = 'celltype'

    params = json.load(open(os.path.join(args.config_dir, f'{args.train_config}.json')))
    if args.custom_prior_dir is not None:
        params['custom_prior_dir'] = args.custom_prior_dir
    if args.prior_power is not None:
        params['prior_power'] = args.prior_power
    if args.n_epochs is not None:
        params['n_epochs'] = args.n_epochs
    json.dump({**params, "cli": vars(args)}, open(os.path.join(fig_folder_address, "params_used.json"), "w"), indent=2)

    # add more params keys
    params['dim'] = scRNA.obsm[f'X_{params["representation"]}'].shape[1]
    params['out_dim'] = scRNA.obsm[f'X_{params["representation"]}'].shape[1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    day_list = (scRNA.obs["day"]).values.tolist()

    # (upstream built a dense cells x genes DataFrame here only to print shapes; skipped, it is huge for LARRY)
    X_phate, X_phate_conditional, Spatial, Celltype_list, microenvironment_features, LR_features = process_data(scRNA, None, cell_type_key, total_times, params.get('use_spatial', False), params.get('use_celltype_conditional', False), params.get('use_bio_prior', False), params['representation'])
    all_days = sorted(scRNA.obs['day'].unique())
    cell_ids_by_time = {i: scRNA.obs_names[(scRNA.obs['day'] == d).values].astype(str).values for i, d in enumerate(all_days)}

    custom_prior = None
    if args.prior_matrix is not None:
        params['ot_method'], params['OT_reg_variation'] = 'sinkhorn_relative_entropy', 'custom'
        ti = sorted(args.train_idx) if args.train_idx else [0, total_times - 1]
        if len(ti) > 2 and not args.prior_pair:
            raise SystemExit("--prior_matrix holds ONE time pair, but this model trains on several consecutive pairs; "
                             "use --custom_prior_dir with one matrix per pair (src.custom_prior.save_prior)")
        pi_, pj_ = (int(x) for x in args.prior_pair.split('-')) if args.prior_pair else (ti[0], ti[-1])
        custom_prior = CustomPrior.from_matrix(args.prior_matrix, pi_, pj_, power=params.get('prior_power', 1.0),
                                               floor=params.get('prior_floor', 1e-12),
                                               n_cells_by_time={k: len(v) for k, v in cell_ids_by_time.items()})
        print(f"Using prior matrix {args.prior_matrix} for time pair {pi_}->{pj_} (power={custom_prior.power})")
    elif params.get('OT_reg_variation') == 'custom':
        custom_prior = CustomPrior(params['custom_prior_dir'], power=params.get('prior_power', 1.0),
                                   floor=params.get('prior_floor', 1e-12), cell_ids_by_time=cell_ids_by_time)
        print(f"Using custom prior from {params['custom_prior_dir']} (power={custom_prior.power}): {custom_prior.meta.get('description', '')}")
    # weighted Wasserstein needs the celltype classifier from src/create_celltype_encoder.py; optional
    clf_dir = os.path.join(os.path.dirname(__file__), 'datasets/metadata', f'cell_label_encoder_{os.path.basename(args.h5ad_path).split("_")[0]}')
    if os.path.exists(os.path.join(clf_dir, 'multi_class_clf.pkl')):
        multi_class_clf = pickle.load(open(os.path.join(clf_dir, 'multi_class_clf.pkl'), 'rb'))
        label_encoder = pickle.load(open(os.path.join(clf_dir, 'label_encoder.pkl'), 'rb'))
    else:
        multi_class_clf = label_encoder = None
        print(f"(no celltype classifier in {clf_dir}; skipping weighted Wasserstein)")
    
    for experiment_idx in range(num_folds):
        if args.train_idx is None and args.test_idx is None:
            train_idx, test_idx = train_test_split(np.arange(len(X_phate))[1:], test_size=args.test_size, random_state=44) # for this it's 123
        else:
            train_idx = args.train_idx
            test_idx = args.test_idx or []      # no held-out time point (e.g. a 2->4 or 2+4+6 model)
        train_idx, test_idx = sorted(train_idx), sorted(test_idx)
        if custom_prior is not None and args.interpolation:
            for a_, b_ in zip(train_idx[:-1], train_idx[1:]):
                assert custom_prior.has_pair(a_, b_), f"custom prior has no matrix for time pair {a_}->{b_}"

        if use_all_data:
            train_idx = np.arange(len(X_phate))
            test_idx = []

        # always include the first timepoint in the training set (deduplicated: upstream listed day 0 twice
        # when --train_idx already contained 0)
        train_days = sorted(set([0] + list(train_idx)))
        X_phate_train= [X_phate[i] for i in train_days]
        X_phate_conditional_train = [X_phate_conditional[i] for i in train_days]

        X_phate_test= [X_phate[i] for i in test_idx]
        X_phate_conditional_test = [X_phate_conditional[i] for i in test_idx]


        
        sub = lambda L, idx: [L[i] for i in idx] if len(L) else []   # context features may be absent
        Spatial_train, Spatial_test = sub(Spatial, train_days), sub(Spatial, test_idx)
        Celltype_list_train, Celltype_list_test = sub(Celltype_list, train_days), sub(Celltype_list, test_idx)
        microenvironment_features_train, microenvironment_features_test = sub(microenvironment_features, train_days), sub(microenvironment_features, test_idx)
        LR_features_train, LR_features_test = sub(LR_features, train_days), sub(LR_features, test_idx)
        
        
        n_times = len(X_phate_train)

        if not args.interpolation:
            ot_cfm_model = train(params, n_times, X_phate_train, X_phate_conditional_train, device, fig_folder_address, Spatial_train, Celltype_list_train, microenvironment_features_train, LR_features_train, train_idx=train_idx, custom_prior=custom_prior, day_index=train_days)
        else:
            ot_cfm_model = train(params, n_times, X_phate, X_phate_conditional, device, fig_folder_address, Spatial, Celltype_list, microenvironment_features, LR_features, train_idx= train_idx, interpolation=True, custom_prior=custom_prior)

        if params['use_celltype_conditional']:
            cond_dim = 1
        else:
            cond_dim = 0
        node = NeuralODE(ConditionalODEVectorField(ot_cfm_model, cond_dim, params['dim']), solver="dopri5", sensitivity="adjoint")
        # start cells: a random subset of time 0 (upstream used the first 1000 rows, biased if obs is sorted)
        n_start = min(params.get('n_traj', 2000), len(X_phate[0]))
        start_idx = np.sort(np.random.default_rng(args.seed).choice(len(X_phate[0]), n_start, replace=False))
        with torch.no_grad():
            if params['use_celltype_conditional']:
                cfm_input = torch.cat([
                    torch.from_numpy(X_phate[0][start_idx]).float().to(device),
                    torch.from_numpy(X_phate_conditional[0][start_idx][:, None]).float().to(device)
                ], dim=-1)
            else:
                cfm_input = torch.from_numpy(X_phate[0][start_idx]).float().to(device)

            # integrate over every time point 0..T-1 (upstream used len(train)+len(test)-1, which overshoots
            # whenever --train_idx contains 0, so held-out times were read at the wrong place)
            traj = node.trajectory(
                cfm_input,
                t_span=torch.linspace(0, len(X_phate) - 1, params['trajectory_steps']),
            ).cpu()

            traj_fig_address = f'{fig_folder_address}/trajectory.png'
            plot_trajectories(scRNA, traj.cpu().numpy(), day_list, traj_fig_address, representation=params['representation'])

        # save the flowed cells so priors can be checked afterwards (check_prior_obedience.py --run_dir)
        n_t = len(X_phate)
        eval_steps = [int(round(t * (params['trajectory_steps'] - 1) / (n_t - 1))) for t in range(n_t)]
        np.savez_compressed(os.path.join(fig_folder_address, 'trajectory_points.npz'),
                            start_idx=start_idx, points=traj.numpy()[eval_steps].astype(np.float32),
                            times=np.arange(n_t))

        # because Celltype_list is empty when the use_celltype_conditional is false
        ref_idx= [len(X_phate[i]) for i in range(len(X_phate))]
        ref_idx= [sum(ref_idx[:i]) for i in range(len(ref_idx)+1)]
        gt_labels = scRNA.obs['celltype'].values.tolist()
        gt_labels = [gt_labels[ref_idx[i]:ref_idx[i+1]] for i in range(len(ref_idx)-1)]
        weighted_wasserstein_data = {'clf_model': multi_class_clf, 'gt_labels': gt_labels, 'label_encoder': label_encoder} if multi_class_clf is not None else None
    
        # import pdb; pdb.set_trace()

        try:
            mmd_list_next_step, wassersten_list_next_step, energy_list_next_step, r2_list_next_step, weighted_wasserstein_list_next_step, _, _ = evaluate_next_step(node, X_phate, device, weighted_wasserstein_data=weighted_wasserstein_data)
            plt.figure(figsize=(8,6))
            plt.plot([1+i for i in range(len(mmd_list_next_step))], mmd_list_next_step, label='MMD', marker='o')
            plt.plot([1+i for i in range(len(wassersten_list_next_step))], wassersten_list_next_step, label='Wasserstein', marker='s')
            plt.plot([1+i for i in range(len(energy_list_next_step))], energy_list_next_step, label='Energy Distance', marker='^')
            plt.plot([1+i for i in range(len(r2_list_next_step))], r2_list_next_step, label='R2 Score', marker='D')
            plt.plot([1+i for i in range(len(weighted_wasserstein_list_next_step))], weighted_wasserstein_list_next_step, label='Weighted Wasserstein', marker='*')
            plt.xlabel("Timepoint t → t+1")
            plt.ylabel("Error")
            plt.title("Distribution Matching Error")
            plt.legend()
            plt.grid(True)
            plt.savefig(f'{fig_folder_address}/next_step_error.png')
            plt.close()

            metric_dict = {'mmd': mmd_list_next_step, 'wasserstein': wassersten_list_next_step, 'energy': energy_list_next_step, 'r2': r2_list_next_step, 'weighted_wasserstein': weighted_wasserstein_list_next_step}
            with open(f'{fig_folder_address}/next_step_error.json', 'w') as f:
                json.dump(metric_dict, f, default=float)
        except:
            pass
        
        
        mmd_list_IVP, wassersten_list_IVP, energy_list_IVP, r2_list_IVP, weighted_wasserstein_list_IVP, _, _ = evaluate_IVP(traj, X_phate, device, weighted_wasserstein_data=weighted_wasserstein_data)

        plt.figure(figsize=(8,6))
        plt.plot(range(len(mmd_list_IVP)), mmd_list_IVP, label='MMD', marker='o')
        plt.plot(range(len(wassersten_list_IVP)), wassersten_list_IVP, label='Wasserstein', marker='s')
        plt.plot(range(len(weighted_wasserstein_list_IVP)), weighted_wasserstein_list_IVP, label='Weighted Wasserstein', marker='*')
        plt.plot(range(len(energy_list_IVP)), energy_list_IVP, label='Energy Distance', marker='^')
        # plt.plot(range(len(r2_list_IVP)), r2_list_IVP, label='R2 Score', marker='D')
        plt.xlabel("Timepoint t")
        plt.ylabel("Error")
        plt.title("Distribution Matching Error")
        plt.legend()
        plt.grid(True)
        plt.savefig(f'{fig_folder_address}/IVP_error.png')
        plt.close()

        metric_dict_IVP = {'mmd': mmd_list_IVP, 'wasserstein': wassersten_list_IVP, 'energy': energy_list_IVP, 'r2': r2_list_IVP, 'weighted_wasserstein': weighted_wasserstein_list_IVP}
        with open(f'{fig_folder_address}/IVP_error.json', 'w') as f:
            json.dump(metric_dict_IVP, f, default=float)


        ## save the model
        model_path = os.path.join(fig_folder_address, 'neural_ode_model.pth')

        # Assuming `node` is your model
        torch.save(ot_cfm_model.state_dict(), model_path)

        print(f"Model saved to {model_path}")
import os
import random

import configargparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric

import datasets
import utils
from models import (
    EquivSetGNN,
    HCHA,
    HNHN,
    HyperGCN,
    HyperND,
    HyperSAGE,
    LEGCN,
    MCHNN,
    SetGNN,
    UniGCNII,
)

def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

@torch.no_grad()
def evaluate(model, data, split_idx, evaluator, loss_fn=None):
    model.eval()
    out = F.log_softmax(model(data), dim=1)
    train_acc = evaluator.eval(data.y[split_idx["train"]], out[split_idx["train"]])["acc"]
    valid_acc = evaluator.eval(data.y[split_idx["valid"]], out[split_idx["valid"]])["acc"]
    test_acc = evaluator.eval(data.y[split_idx["test"]], out[split_idx["test"]])["acc"]
    result = [train_acc, valid_acc, test_acc]
    if loss_fn is not None:
        result += [
            loss_fn(out[split_idx["train"]], data.y[split_idx["train"]]),
            loss_fn(out[split_idx["valid"]], data.y[split_idx["valid"]]),
            loss_fn(out[split_idx["test"]], data.y[split_idx["test"]]),
        ]
    return result

def build_model(args, data, num_hyperedges):
    if args.method == "AllSetTransformer":
        if args.AllSet_LearnMask:
            return SetGNN(data.num_features, data.num_classes, args, data.norm)
        return SetGNN(data.num_features, data.num_classes, args)
    if args.method == "AllDeepSets":
        args.AllSet_PMA = False
        args.aggregate = "add"
        if args.AllSet_LearnMask:
            return SetGNN(data.num_features, data.num_classes, args, data.norm)
        return SetGNN(data.num_features, data.num_classes, args)
    if args.method in ["HGNN", "HCHA"]:
        return HCHA(data.num_features, data.num_classes, args)
    if args.method == "HNHN":
        return HNHN(data.num_features, data.num_classes, args)
    if args.method == "HyperGCN":
        return HyperGCN(data.num_features, data.num_classes, args)
    if args.method == "HyperSAGE":
        return HyperSAGE(data.num_features, data.num_classes, args)
    if args.method == "LEGCN":
        return LEGCN(data.num_features, data.num_classes, args)
    if args.method == "UniGCNII":
        return UniGCNII(data.num_features, data.num_classes, args)
    if args.method == "HyperND":
        return HyperND(data.num_features, data.num_classes, args)
    if args.method == "EDGNN":
        return EquivSetGNN(data.num_features, data.num_classes, args)
    if args.method == "MCHNN":
        return MCHNN(
            in_channels=data.num_features,
            hidden_channels=args.hidden_channels,
            out_channels=data.num_classes,
            num_layers=args.All_num_layers,
            num_chunks=args.MCHNN_num_chunks,
            dropout=args.dropout,
            input_dropout=args.input_dropout,
            normalization=args.normalization,
            num_hyperedges=num_hyperedges,
            use_he_latent_types=args.MCHNN_use_he_latent_types,
            use_gate=args.MCHNN_use_gate,
            he_latent_types=args.MCHNN_he_latent_types,
            attn_temp=args.MCHNN_attn_temp,
            softmax_temp=args.MCHNN_softmax_temp,
        )
    raise ValueError(f"Undefined model name: {args.method}")

def main(args):
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    transform = None
    if args.method not in ["HyperGCN", "HyperSAGE", "MCHNN"]:
        transform = torch_geometric.transforms.Compose([datasets.AddHypergraphSelfLoops()])
    if args.method == "MCHNN" and args.add_self_loop:
        transform = torch_geometric.transforms.Compose([datasets.AddHypergraphSelfLoops()])

    data = datasets.HypergraphDataset(
        root=args.data_dir,
        name=args.dname,
        path_to_download=args.raw_data_dir,
        feature_noise=args.feature_noise,
        transform=transform,
    ).data

    if args.method in ["AllSetTransformer", "AllDeepSets"]:
        data = SetGNN.norm_contruction(data, option=args.normtype)
    elif args.method == "HNHN":
        data = HNHN.generate_norm(data, args)
    elif args.method == "HyperSAGE":
        data = HyperSAGE.generate_hyperedge_dict(data)
    elif args.method == "LEGCN":
        data = LEGCN.line_expansion(data)

    data = data.to(device)
    num_hyperedges = int(data.edge_index[1].max()) + 1
    split_idx_lst = [
        utils.rand_train_test_idx(data.y, train_prop=args.train_prop, valid_prop=args.valid_prop)
        for _ in range(args.runs)
    ]
    model = build_model(args, data, num_hyperedges).to(device)
    logger = utils.Logger(args.runs, args)
    loss_fn = nn.NLLLoss()
    evaluator = utils.NodeClsEvaluator()

    for run in range(args.runs):
        split_idx = split_idx_lst[run]
        train_idx = split_idx["train"].to(device)
        model.reset_parameters()
        if hasattr(model, "params1") and hasattr(model, "params2"):
            optimizer = torch.optim.Adam(
                [
                    {"params": model.params1, "weight_decay": args.wd1},
                    {"params": model.params2, "weight_decay": args.wd2},
                ],
                lr=args.lr,
            )
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

        for _ in range(args.epochs):
            model.train()
            optimizer.zero_grad()
            out = F.log_softmax(model(data), dim=1)
            loss = loss_fn(out[train_idx], data.y[train_idx])
            loss.backward()
            optimizer.step()
            result = evaluate(model, data, split_idx, evaluator, loss_fn)
            logger.add_result(run, *result[:3])

    logger.print_statistics()

if __name__ == "__main__":
    parser = configargparse.ArgumentParser()
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--config", is_config_file=True)
    parser.add_argument("--dname", required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--raw_data_dir", type=str, required=True)
    parser.add_argument("--train_prop", type=float, default=0.5)
    parser.add_argument("--valid_prop", type=float, default=0.25)
    parser.add_argument("--feature_noise", default="1", type=str)
    parser.add_argument("--normtype", default="all_one", choices=["all_one", "deg_half_sym"])
    parser.add_argument("--add_self_loop", action="store_true")
    parser.add_argument("--exclude_self", action="store_true")
    parser.add_argument("--epochs", default=500, type=int)
    parser.add_argument("--runs", default=10, type=int)
    parser.add_argument("--cuda", default=0, type=int)
    parser.add_argument("--dropout", default=0.5, type=float)
    parser.add_argument("--input_dropout", default=0.2, type=float)
    parser.add_argument("--lr", default=0.001, type=float)
    parser.add_argument("--wd", default=0.0, type=float)
    parser.add_argument("--wd1", default=0.0, type=float)
    parser.add_argument("--wd2", default=0.0, type=float)
    parser.add_argument("--method", default="MCHNN", choices=["MCHNN", "AllSetTransformer", "AllDeepSets", "HGNN", "HCHA", "HNHN", "HyperGCN", "HyperSAGE", "LEGCN", "UniGCNII", "HyperND", "EDGNN"])
    parser.add_argument("--All_num_layers", default=2, type=int)
    parser.add_argument("--MLP_num_layers", default=2, type=int)
    parser.add_argument("--MLP_hidden", default=64, type=int)
    parser.add_argument("--hidden_channels", default=64, type=int)
    parser.add_argument("--Classifier_num_layers", default=2, type=int)
    parser.add_argument("--Classifier_hidden", default=64, type=int)
    parser.add_argument("--aggregate", default="mean", choices=["sum", "mean"])
    parser.add_argument("--normalization", default="layer", choices=["batch", "layer", "none"])
    parser.add_argument("--activation", default="relu", choices=["Id", "relu", "prelu"])
    parser.add_argument("--MLP2_num_layers", default=-1, type=int)
    parser.add_argument("--MLP3_num_layers", default=-1, type=int)
    parser.add_argument("--edconv_type", default="EquivSet", type=str, choices=["EquivSet", "JumpLink", "MeanDeg", "Attn", "TwoSets"])
    parser.add_argument("--restart_alpha", default=0.5, type=float)
    parser.add_argument("--AllSet_input_norm", default=True)
    parser.add_argument("--AllSet_GPR", action="store_false")
    parser.add_argument("--AllSet_LearnMask", action="store_false")
    parser.add_argument("--AllSet_PMA", action="store_true")
    parser.add_argument("--AllSet_num_heads", default=1, type=int)
    parser.add_argument("--output_heads", default=1, type=int)
    parser.add_argument("--HyperGCN_mediators", action="store_true")
    parser.add_argument("--HyperGCN_fast", action="store_true")
    parser.add_argument("--HyperSAGE_power", default=1.0, type=float)
    parser.add_argument("--HyperSAGE_num_sample", default=100, type=int)
    parser.add_argument("--HNHN_alpha", default=-1.5, type=float)
    parser.add_argument("--HNHN_beta", default=-0.5, type=float)
    parser.add_argument("--HNHN_nonlinear_inbetween", default=True, type=bool)
    parser.add_argument("--HCHA_symdegnorm", action="store_true")
    parser.add_argument("--UniGNN_use_norm", action="store_true")
    parser.add_argument("--UniGNN_degV", default=0)
    parser.add_argument("--UniGNN_degE", default=0)
    parser.add_argument("--HyperND_ord", default=1.0, type=float)
    parser.add_argument("--HyperND_tol", default=1e-4, type=float)
    parser.add_argument("--HyperND_steps", default=100, type=int)
    parser.add_argument("--MCHNN_num_chunks", default=8, type=int)
    parser.add_argument("--MCHNN_use_he_latent_types", action="store_true")
    parser.add_argument("--MCHNN_use_gate", action="store_true")
    parser.add_argument("--MCHNN_he_latent_types", default=8, type=int)
    parser.add_argument("--MCHNN_attn_temp", default=1.0, type=float)
    parser.add_argument("--MCHNN_softmax_temp", default=1.0, type=float)
    parser.set_defaults(add_self_loop=False)
    parser.set_defaults(exclude_self=False)
    parser.set_defaults(AllSet_GPR=False)
    parser.set_defaults(AllSet_LearnMask=False)
    parser.set_defaults(AllSet_PMA=True)
    parser.set_defaults(HyperGCN_mediators=True)
    parser.set_defaults(HyperGCN_fast=True)
    parser.set_defaults(HCHA_symdegnorm=False)
    args = parser.parse_args()
    fix_seed(args.seed)
    main(args)

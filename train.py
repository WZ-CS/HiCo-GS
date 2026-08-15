#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import torch
import sys
import json
from utils.general_utils import safe_state, init_distributed
import utils.general_utils as utils
from argparse import ArgumentParser
from arguments import (
    AuxiliaryParams,
    ModelParams,
    PipelineParams,
    OptimizationParams,
    DistributionParams,
    BenchmarkParams,
    DebugParams,
    print_all_args,
    init_args,
)
import train_internal


def build_parser():
    """Build the public training CLI and its parameter extractors."""
    parser = ArgumentParser(description="Train HiCo-GS")
    ap = AuxiliaryParams(parser)
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    dist_p = DistributionParams(parser)
    bench_p = BenchmarkParams(parser)
    debug_p = DebugParams(parser)
    parser.add_argument('--not_use_dpt_loss', action='store_true', help='Do not use DPT loss')
    parser.add_argument('--not_use_single_view_loss', action='store_true', help='Do not use single view loss')
    parser.add_argument('--not_use_multi_view_loss', action='store_true', help='Do not use multi view loss')

    # Depth-Normal Geometric Consistency (DNGC) configuration.
    parser.add_argument(
        '--disable_dngc', '--not_use_geo_loss',
        dest='disable_dngc', action='store_true',
        help='Disable Depth-Normal Geometric Consistency regularization',
    )
    parser.add_argument('--geo_loss_lambda_nc', type=float, default=0.05, help='Weight for normal consistency loss')
    parser.add_argument('--geo_loss_lambda_ns', type=float, default=0.01, help='Weight for normal smoothness loss')
    parser.add_argument('--geo_loss_lambda_ds', type=float, default=0.01, help='Weight for distance smoothness loss')
    parser.add_argument('--geo_loss_warmup_iters', type=int, default=10000, help='Number of iterations for geo loss linear warmup')
    return parser, ap, lp, op, pp


if __name__ == "__main__":
    parser, ap, lp, op, pp = build_parser()

    args = parser.parse_args(sys.argv[1:])

    # Set up distributed training

    if args.not_use_dpt_loss:
        args.dpt_loss_from_iter = args.iterations
        assert args.dpt_loss_from_iter >= args.iterations
    if args.not_use_multi_view_loss:
        args.multi_view_weight_from_iter = args.iterations
        assert args.multi_view_weight_from_iter >= args.iterations
    if args.not_use_single_view_loss:
        args.single_view_weight_from_iter = args.iterations
        assert args.single_view_weight_from_iter >= args.iterations

    args.use_geo_loss = not args.disable_dngc
    init_distributed(args)

    ## Prepare arguments.
    # Check arguments
    init_args(args)

    args = utils.get_args()

    # create log folder
    if utils.GLOBAL_RANK == 0:
        os.makedirs(args.log_folder, exist_ok=True)
        os.makedirs(args.model_path, exist_ok=True)
    if utils.WORLD_SIZE > 1:
        torch.distributed.barrier(
            group=utils.DEFAULT_GROUP
        )  # log_folder is created before other ranks start writing log.
    if utils.GLOBAL_RANK == 0:
        with open(os.path.join(args.model_path, "args.json"), "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=2, sort_keys=True)

    # Initialize system state (RNG)
    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # Initialize log file and print all args
    log_file = open(
        args.log_folder
        + "/python_ws="
        + str(utils.WORLD_SIZE)
        + "_rk="
        + str(utils.GLOBAL_RANK)
        + ".log",
        "a" if args.auto_start_checkpoint else "w",
    )
    utils.set_log_file(log_file)
    print_all_args(args, log_file)

    train_internal.training(
        lp.extract(args), op.extract(args), pp.extract(args), args, log_file
    )

    # All done
    if utils.WORLD_SIZE > 1:
        torch.distributed.barrier(group=utils.DEFAULT_GROUP)
    utils.print_rank_0("\nTraining complete.")

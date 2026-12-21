import argparse
import logging
import sys
import tempfile

if __name__ == "__main__":
    _original = logging.FileHandler

    class PatchedFileHandler(_original):
        def __init__(self, filename, *args, **kwargs):
            if filename == "/tmp/robosuite.log":
                filename = tempfile.mkstemp(prefix="robosuite_", suffix=".log")[1]
                print(f"Monkey-patched logs to {filename}")
            super().__init__(filename, *args, **kwargs)

    logging.FileHandler = PatchedFileHandler

    if not logging.root.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(levelname)s %(name)s: %(message)s",
        )

    from examples.train_bc_then_eval import main
    from jaxrl2.utils.launch_util import parse_training_args

    parser = argparse.ArgumentParser(
        description="BC on offline buffer, restore best (or given) checkpoint, run one eval — no DSRL training.",
    )

    # ---- shared (same as launch_train_bc_then_dsrl) ----
    parser.add_argument("--delay", default=10, type=int)
    parser.add_argument("--task_id", default=58, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--launch_group_id", default="", type=str)
    parser.add_argument("--eval_episodes", default=50, type=int)
    parser.add_argument("--env", default="libero", type=str)
    parser.add_argument("--log_interval", default=1000, type=int)
    parser.add_argument("--eval_interval", default=10000, type=int)
    parser.add_argument("--checkpoint_interval", default=10000, type=int)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--max_steps", default=int(1e6), type=int)
    parser.add_argument("--add_states", default=1, type=int)
    parser.add_argument("--wandb_project", default="dsrl_bc_then_eval", type=str)
    parser.add_argument("--start_online_updates", default=1000, type=int)
    parser.add_argument("--algorithm", default="pixel_sac", type=str)
    parser.add_argument("--prefix", default="", type=str)
    parser.add_argument("--suffix", default="", type=str)
    parser.add_argument("--multi_grad_step", default=1, type=int)
    parser.add_argument("--resize_image", default=-1, type=int)
    parser.add_argument("--query_freq", default=-1, type=int)
    parser.add_argument("--residual_query_freq", default=1, type=int)
    parser.add_argument("--beta", default=0.0, type=float)
    parser.add_argument("--tanh_distribution", default=1, type=int)
    parser.add_argument("--std_init_scale", default=1e-2, type=float)
    parser.add_argument("--per_step", default=0, type=int)
    parser.add_argument("--use_entropy", default=0, type=int)
    parser.add_argument("--drop_every", default=0, type=int)
    parser.add_argument("--checkpoint_dir", default="", type=str)
    parser.add_argument("--exp_dir", default="logs", type=str)
    parser.add_argument("--benchmark_name", default="libero_90", type=str)
    parser.add_argument("--openpi_config", default="pi0_libero_90", type=str)
    parser.add_argument("--kl_exponent", default=1, type=int)
    parser.add_argument("--probe", default=0, type=int)
    parser.add_argument("--probe_fraction", default=0.6, type=float)
    parser.add_argument("--use_parallel", default=0, type=int)

    parser.add_argument(
        "--offline_data_npz",
        default="",
        type=str,
        help="Offline npz for Phase 1 BC (required unless --restore_bc_checkpoint is set).",
    )
    parser.add_argument("--num_trajs", default=50, type=int, help="Successful trajs to load for BC")

    parser.add_argument("--bc_max_steps", default=20000, type=int)
    parser.add_argument("--bc_eval_interval", default=1000, type=int)
    parser.add_argument("--bc_log_interval", default=200, type=int)
    parser.add_argument(
        "--bc_nll",
        default=1,
        type=int,
        help="1: BC with NLL on TanhNormal; 0: MSE on mean.",
    )

    parser.add_argument(
        "--restore_bc_checkpoint",
        default="",
        type=str,
        help="If set, skip BC and load this directory (e.g. .../bc_checkpoints/step_7000).",
    )
    parser.add_argument(
        "--restore_bc_reported_sr",
        default=-1.0,
        type=float,
        help="Optional success rate to log when using --restore_bc_checkpoint (no BC run).",
    )
    parser.add_argument(
        "--post_bc_eval_step",
        default=0,
        type=int,
        help="Step index passed to perform_control_eval (0 = auto max(1, bc_max_steps+1)). Use >=1 for policy noise.",
    )

    train_args_dict = dict(
        actor_lr=1e-4,
        critic_lr=3e-4,
        temp_lr=3e-4,
        hidden_dims=(128, 128, 128),
        cnn_features=(32, 32, 32, 32),
        cnn_strides=(2, 1, 1, 1),
        cnn_padding="VALID",
        latent_dim=50,
        discount=0.999,
        tau=0.005,
        critic_reduction="mean",
        dropout_rate=0.0,
        aug_next=1,
        use_bottleneck=True,
        encoder_type="small",
        encoder_norm="group",
        use_spatial_softmax=True,
        softmax_temperature=-1,
        target_entropy="auto",
        num_qs=10,
        action_magnitude=1.0,
        num_cameras=1,
    )

    variant, args = parse_training_args(train_args_dict, parser)
    print(variant)
    main(variant)
    sys.exit()

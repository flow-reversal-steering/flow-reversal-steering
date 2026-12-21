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
            super().__init__(filename, *args, **kwargs)

    logging.FileHandler = PatchedFileHandler
    if not logging.root.handlers:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from examples.train_residual_libero import main
    from jaxrl2.utils.launch_util import parse_training_args

    parser = argparse.ArgumentParser(description="Paper residual RL on a frozen LIBERO VLA.")
    parser.add_argument("--delay", default=10, type=int)
    parser.add_argument("--task_id", default=13, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--launch_group_id", default="", type=str)
    parser.add_argument("--eval_episodes", default=50, type=int)
    parser.add_argument("--env", default="libero", type=str)
    parser.add_argument("--log_interval", default=500, type=int)
    parser.add_argument("--eval_interval", default=50000, type=int)
    parser.add_argument("--checkpoint_interval", default=50000, type=int)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--max_steps", default=200000, type=int)
    parser.add_argument("--add_states", default=1, type=int)
    parser.add_argument("--wandb_project", default="frs_residual", type=str)
    parser.add_argument("--start_online_updates", default=1000, type=int)
    parser.add_argument("--algorithm", default="pixel_sac", type=str)
    parser.add_argument("--prefix", default="", type=str)
    parser.add_argument("--suffix", default="", type=str)
    parser.add_argument("--multi_grad_step", default=20, type=int)
    parser.add_argument("--resize_image", default=84, type=int)
    parser.add_argument("--query_freq", default=10, type=int)
    parser.add_argument("--beta", default=0.005, type=float)
    parser.add_argument("--tanh_distribution", default=1, type=int)
    parser.add_argument("--std_init_scale", default=1e-2, type=float)
    parser.add_argument("--use_entropy", default=0, type=int)
    parser.add_argument("--checkpoint_dir", default="", type=str)
    parser.add_argument("--exp_dir", default="logs_residual", type=str)
    parser.add_argument("--benchmark_name", default="libero_90", type=str)
    parser.add_argument("--openpi_config", default="pi05_libero", type=str)
    parser.add_argument("--kl_exponent", default=1, type=int)
    parser.add_argument("--action_magnitude", default=0.5, type=float)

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
        num_cameras=1,
    )
    variant, _args = parse_training_args(train_args_dict, parser)
    print(variant)
    main(variant)
    sys.exit()

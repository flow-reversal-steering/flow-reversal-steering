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

    from examples.train_standard_bc import main
    from jaxrl2.utils.launch_util import parse_training_args

    parser = argparse.ArgumentParser(description="Standard BC on successful FRS robot action chunks.")
    parser.add_argument("--offline_buffer", required=True, type=str)
    parser.add_argument("--task_id", default=13, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--benchmark_name", default="libero_90", type=str)
    parser.add_argument("--query_freq", default=10, type=int)
    parser.add_argument("--resize_image", default=84, type=int)
    parser.add_argument("--delay", default=10, type=int)
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--bc_max_steps", default=12500, type=int)
    parser.add_argument("--eval_episodes", default=50, type=int)
    parser.add_argument("--log_interval", default=200, type=int)
    parser.add_argument("--std_init_scale", default=1e-2, type=float)
    parser.add_argument("--exp_dir", default="logs_standard_bc", type=str)
    parser.add_argument("--add_states", default=1, type=int)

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
    variant, _args = parse_training_args(train_args_dict, parser)
    print(variant)
    main(variant)
    sys.exit()

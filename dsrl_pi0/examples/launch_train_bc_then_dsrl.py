import argparse
import logging
import sys
import tempfile

if __name__ == '__main__':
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

    from examples.train_bc_then_dsrl import main
    from jaxrl2.utils.launch_util import parse_training_args

    parser = argparse.ArgumentParser(
        description="Two-phase training: BC on offline buffer, then DSRL from best BC checkpoint.",
    )

    # ---- shared / DSRL args (same as launch_train_sim_variable.py) ----
    parser.add_argument('--delay', default=10, type=int)
    parser.add_argument('--task_id', default=58, type=int)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--launch_group_id', default='', type=str)
    parser.add_argument('--eval_episodes', default=50, type=int)
    parser.add_argument('--env', default='libero', type=str)
    parser.add_argument('--log_interval', default=1000, type=int)
    parser.add_argument('--eval_interval', default=10000, type=int)
    parser.add_argument('--checkpoint_interval', default=10000, type=int)
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--max_steps', default=int(1e6), type=int)
    parser.add_argument('--add_states', default=1, type=int)
    parser.add_argument('--wandb_project', default='dsrl_bc_then_rl', type=str)
    parser.add_argument('--start_online_updates', default=1000, type=int)
    parser.add_argument('--algorithm', default='pixel_sac', type=str)
    parser.add_argument('--prefix', default='', type=str)
    parser.add_argument('--suffix', default='', type=str)
    parser.add_argument('--multi_grad_step', default=1, type=int)
    parser.add_argument('--resize_image', default=-1, type=int)
    parser.add_argument('--query_freq', default=-1, type=int)
    parser.add_argument('--residual_query_freq', default=1, type=int)
    parser.add_argument('--beta', default=0.0, type=float)
    parser.add_argument('--tanh_distribution', default=1, type=int)
    parser.add_argument('--std_init_scale', default=1e-2, type=float)
    parser.add_argument('--per_step', default=0, type=int)
    parser.add_argument('--use_entropy', default=0, type=int)
    parser.add_argument('--drop_every', default=0, type=int)
    parser.add_argument('--checkpoint_dir', default='', type=str)
    parser.add_argument('--exp_dir', default='logs', type=str)
    parser.add_argument('--benchmark_name', default='libero_90', type=str)
    parser.add_argument('--openpi_config', default='pi0_libero_90', type=str)
    parser.add_argument('--kl_exponent', default=1, type=int)
    parser.add_argument('--probe', default=0, type=int)
    parser.add_argument('--probe_fraction', default=0.6, type=float)
    parser.add_argument('--use_parallel', default=0, type=int)

    # ---- offline data args ----
    parser.add_argument('--offline_data_npz', required=True, type=str,
                        help='Path to offline npz with noise_actions')
    parser.add_argument('--num_trajs', default=50, type=int,
                        help='Number of successful trajectories to load')

    # ---- BC phase args ----
    parser.add_argument('--bc_max_steps', default=20000, type=int,
                        help='Maximum BC gradient steps (Phase 1)')
    parser.add_argument('--bc_eval_interval', default=1000, type=int,
                        help='Evaluate BC checkpoint every N steps')
    parser.add_argument('--bc_log_interval', default=200, type=int,
                        help='Log BC loss every N steps')
    parser.add_argument(
        '--bc_nll', default=1, type=int,
        help='1: BC with negative log-likelihood (TanhNormal, matches sample_actions). '
             '0: MSE on policy mean only.',
    )

    # ---- Critic warmstart (after BC restore, before online DSRL) ----
    parser.add_argument('--critic_warmstart_trajs', default=20, type=int,
                        help='Rollouts with BC actor + Pi0 to fill critic warmstart buffer')
    parser.add_argument('--critic_warmstart_steps', default=20000, type=int,
                        help='Critic-only gradient steps on warmstart data (0 disables)')

    # ---- Robometer dense reward (optional for Phase 2) ----
    parser.add_argument('--robometer_server_url', default='', type=str)
    parser.add_argument('--robometer_reward_mode', default='progress',
                        choices=['progress', 'success_prob'])
    parser.add_argument('--robometer_timeout_s', default=120.0, type=float)

    train_args_dict = dict(
        actor_lr=1e-4,
        critic_lr=3e-4,
        temp_lr=3e-4,
        hidden_dims=(128, 128, 128),
        cnn_features=(32, 32, 32, 32),
        cnn_strides=(2, 1, 1, 1),
        cnn_padding='VALID',
        latent_dim=50,
        discount=0.999,
        tau=0.005,
        critic_reduction='mean',
        dropout_rate=0.0,
        aug_next=1,
        use_bottleneck=True,
        encoder_type='small',
        encoder_norm='group',
        use_spatial_softmax=True,
        softmax_temperature=-1,
        target_entropy='auto',
        num_qs=10,
        action_magnitude=1.0,
        num_cameras=1,
    )

    variant, args = parse_training_args(train_args_dict, parser)
    print(variant)
    main(variant)
    sys.exit()

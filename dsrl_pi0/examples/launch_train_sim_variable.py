import argparse
import logging
import sys
import tempfile

if __name__ == '__main__': 
    # Patch before robosuite imports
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

    from examples.train_sim_variable import main
    from jaxrl2.utils.launch_util import parse_training_args

    parser = argparse.ArgumentParser()
    
    parser.add_argument('--delay', default=10, help="delay before drop, IMPLEMENTED (not heavily tested though)", type=int)
    parser.add_argument('--task_id', default=22, help="task id", type=int)
    parser.add_argument('--seed', default=42, help='Random seed.', type=int)
    parser.add_argument('--launch_group_id', default='', help='group id used to group runs on wandb.')
    parser.add_argument('--eval_episodes', default=50,help='Number of episodes used for evaluation.', type=int) # NOTE: CHANGED FROM 10
    parser.add_argument('--env', default='libero', help='name of environment')
    parser.add_argument('--log_interval', default=1000, help='Logging interval.', type=int)
    parser.add_argument('--eval_interval', default=10000, help='Eval interval.', type=int) # NOTE: CHANGED from 5000
    parser.add_argument('--checkpoint_interval', default=10000, help='checkpoint interval.', type=int) # NOTE: CHANGED
    parser.add_argument(
        '--use_eval_interval_schedule',
        default=0,
        type=int,
        help='If 1, tighten eval/checkpoint interval after 250k training steps.',
    )
    parser.add_argument(
        '--exploration_outcome_window',
        default=50,
        type=int,
        help='Rolling window size for exploration success rate / traj length moving averages.',
    )
    parser.add_argument('--batch_size', default=16, help='Mini batch size.', type=int)
    parser.add_argument('--max_steps', default=int(1e6), help='Number of training steps.', type=int)
    parser.add_argument('--add_states', default=1, help='whether to add low-dim states to the obervations', type=int)
    parser.add_argument('--wandb_project', default='cql_sim_online', help='wandb project')
    parser.add_argument('--start_online_updates', default=1000, help='number of steps to collect before starting online updates', type=int)
    parser.add_argument('--algorithm', default='pixel_sac', help='type of algorithm')
    parser.add_argument('--prefix', default='', help='prefix to use for wandb')
    parser.add_argument('--suffix', default='', help='suffix to use for wandb')
    parser.add_argument('--multi_grad_step', default=1, help='Number of graident steps to take per environment step, aka UTD', type=int)
    parser.add_argument('--resize_image', default=-1, help='the size of image if need resizing', type=int)
    parser.add_argument('--query_freq', default=-1, type=int,
                    help='Number of env steps between frozen base policy (DSRL) queries. Base policy is re-queried every query_freq steps.')
    parser.add_argument('--residual_query_freq', default=1, type=int,
                    help='Number of base policy queries before re-querying the residual (SAC) policy for new noise. When > 1, the same noise conditions the base policy for multiple base policy queries.')
    parser.add_argument('--beta', default=0.0, help='KL penalty coefficient', type=float)
    parser.add_argument('--tanh_distribution', default=1, help='use tanh distribution', type=int) # TODO: bool flag somehow cursed
    parser.add_argument('--std_init_scale', default=1e-2, help='initialization scale for std', type=float)
    parser.add_argument('--per_step', default=0, help='0: not per step, 1: per step', type=int)
    parser.add_argument('--use_entropy', default=0, help='0: no entropy in sac, 1: entropy target', type=int)
    parser.add_argument('--drop_every', default=0, help='drop beta every N steps', type=int)
    parser.add_argument('--checkpoint_dir', default='', help='override checkpoint directory', type=str)
    
    # Offline Expert Mix args
    parser.add_argument('--offline_data_npz', default='', help='Path to offline npz file with noise_actions', type=str)
    parser.add_argument('--num_trajs', default=50, help='Number of trajectories to load from offline npz', type=int)
    
    parser.add_argument('--exp_dir', default='logs', help='directory to save experiments', type=str)
    parser.add_argument('--benchmark_name', default='libero_90', help='name of the benchmark', type=str)
    parser.add_argument('--openpi_config', default='pi0_libero_90', help='name of the openpi config', type=str)
    parser.add_argument('--kl_exponent', default=1, help='Exponent for KL loss', type=int)
    parser.add_argument('--probe', default=0, help='probe for data collection', type=int)
    parser.add_argument('--probe_fraction', default=0.6, help="probe fraction", type=float)
    parser.add_argument('--use_parallel', default=0, help="use parallel environment execution", type=int)
    # VLM steering (when no successes recorded yet): vllm + sequential coordinate noise optimization in Pi0 space.
    parser.add_argument('--vlm_steering_port', default=0, help="Port for vllm VLM server; 0 = disabled", type=int)
    parser.add_argument('--vlm_steering_host', default='localhost', help="Host for vllm VLM server", type=str)
    parser.add_argument('--vlm_steering_model', default='', help="Model name for vllm (or leave empty for default)", type=str)
    parser.add_argument(
        '--vlm_max_tokens',
        default=256,
        type=int,
        help="VLM max output tokens (comma-separated multi-direction replies).",
    )
    parser.add_argument(
        '--vlm_steering_max_timesteps',
        default=70,
        help="Use VLM sequential steering for the first N env steps per rollout (after wait/probe); then Gaussian/SAC noise.",
        type=int,
    )
    parser.add_argument(
        '--vlm_traj_wandb_interval',
        default=20,
        help="When VLM steering is active, log debug/vlm_traj GIF from the last collected traj every N online trajs (0=off)",
        type=int,
    )
    parser.add_argument(
        '--vlm_steering_debug_mode',
        default=0,
        type=int,
        help="1=debug: apply scaled VLM direction as Libero delta action (bypass PI0+sequential steering); "
        "omit replay inserts for early env steps (see --vlm_debug_skip_buffer_env_steps).",
    )
    parser.add_argument(
        '--vlm_debug_skip_buffer_env_steps',
        default=-1,
        type=int,
        help="With debug mode: skip buffer inserts for chunks starting before this env step. "
        "-1 defaults to --vlm_steering_max_timesteps.",
    )
    parser.add_argument(
        '--vlm_debug_action_scale',
        default=0.05,
        type=float,
        help="Scale on the 3D unit direction for Libero position deltas when vlm_steering_debug_mode=1.",
    )
    parser.add_argument(
        '--libero_env_action_dim',
        default=7,
        type=int,
        help="Libero env action size (7 = 3 delta pos + 3 delta rot + gripper) for debug direct actions.",
    )
    parser.add_argument(
        '--vlm_coord_opt_k',
        default=0.1,
        type=float,
        help="Sequential noise opt: K for step length (1-K)/2 per iter (2 iters) and post-sample N(0,K) on noise.",
    )
    parser.add_argument(
        '--vlm_steering_mode',
        default='coord_opt',
        choices=['coord_opt', 'noise_direct'],
        help="When VLM steering is active: coord_opt = FD coordinate noise optimization; "
        "noise_direct = map VLM direction to Pi0 initial noise (first 3 dims) then infer.",
    )
    parser.add_argument(
        '--vlm_noise_direction_scale',
        default=0.05,
        type=float,
        help="Scale on the 3D unit direction for noise_direct mode (first 3 noise features per timestep).",
    )
    parser.add_argument(
        '--invert_vlm_steering',
        default=0,
        type=int,
        help="1: negate the parsed VLM steering unit vector after lateral fix (opposite steering intent).",
    )

    # Robometer dense reward args (see https://github.com/robometer/robometer)
    parser.add_argument(
        '--robometer_server_url',
        default='',
        type=str,
        help="Base URL of a running Robometer eval server (e.g. http://localhost:8001). Empty = disabled.",
    )
    parser.add_argument(
        '--robometer_reward_mode',
        default='progress',
        choices=['progress', 'success_prob'],
        help="Robometer reward: 'progress' = -(1 - progress), 'success_prob' = -(1 - success_prob).",
    )
    parser.add_argument(
        '--robometer_timeout_s',
        default=120.0,
        type=float,
        help="HTTP timeout in seconds for Robometer server requests.",
    )

    train_args_dict = dict(
        actor_lr=1e-4,
        critic_lr= 3e-4,
        temp_lr=3e-4,
        hidden_dims= (128, 128, 128),
        cnn_features= (32, 32, 32, 32),
        cnn_strides= (2, 1, 1, 1),
        cnn_padding= 'VALID',
        latent_dim= 50,
        discount= 0.999,
        tau= 0.005,
        critic_reduction = 'mean',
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
    

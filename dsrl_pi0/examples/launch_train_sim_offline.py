import argparse
import logging
import sys
import tempfile
from examples.train_sim_offline import main
from jaxrl2.utils.launch_util import parse_training_args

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

    parser = argparse.ArgumentParser()
    
    # Offline DSRL-NA specific arguments
    parser.add_argument('--num_offline_successes', default=50, type=int, help="N: number of successful trajectories to load")
    parser.add_argument('--offline_data_dir', default="gathered_dsrl_trajectories", type=str)
    
    # Standard training arguments
    parser.add_argument('--task_id', default=58, help="task id", type=int)
    parser.add_argument('--seed', default=42, help='Random seed.', type=int)
    parser.add_argument('--launch_group_id', default='default', help='group id used to group runs on wandb.')
    parser.add_argument('--eval_episodes', default=50, help='Number of episodes used for evaluation.', type=int)
    parser.add_argument('--env', default='libero', help='name of environment')
    parser.add_argument('--log_interval', default=1000, help='Logging interval.', type=int)
    parser.add_argument('--eval_interval', default=10000, help='Eval interval.', type=int)
    parser.add_argument('--checkpoint_interval', default=10000, help='checkpoint interval.', type=int)
    parser.add_argument('--batch_size', default=256, help='Mini batch size.', type=int)
    parser.add_argument('--max_steps', default=int(1e5), help='Number of training steps.', type=int)
    parser.add_argument('--add_states', default=1, help='whether to add low-dim states to the observations', type=int)
    parser.add_argument('--wandb_project', default='dsrl_offline_sweeps', help='wandb project')
    parser.add_argument('--algorithm', default='dsrl_na', help='type of algorithm')
    parser.add_argument('--prefix', default='', help='prefix to use for wandb')
    parser.add_argument('--suffix', default='', help='suffix to use for wandb')
    parser.add_argument('--multi_grad_step', default=1, help='Number of gradient steps to take per env step', type=int)
    parser.add_argument('--resize_image', default=64, help='the size of image if need resizing', type=int)
    parser.add_argument('--query_freq', default=5, type=int, help='Env steps between queries')
    parser.add_argument('--residual_query_freq', default=1, type=int)
    parser.add_argument('--beta', default=0.005, help='KL penalty coefficient', type=float)
    parser.add_argument('--tanh_distribution', default=1, type=int)
    parser.add_argument('--std_init_scale', default=1e-2, type=float)
    parser.add_argument('--use_entropy', default=1, type=int)
    parser.add_argument('--checkpoint_dir', default='gs://openpi-assets/checkpoints/pi05_libero', help='checkpoint directory', type=str)
    parser.add_argument('--exp_dir', default='logs', help='directory to save experiments', type=str)
    parser.add_argument('--benchmark_name', default='libero_90', help='name of the benchmark', type=str)
    parser.add_argument('--openpi_config', default='pi05_libero_90', help='name of the openpi config', type=str)
    parser.add_argument('--kl_exponent', default=1, type=int)
    parser.add_argument('--use_parallel', default=0, type=int)
    parser.add_argument('--delay', default=10, type=int)

    train_args_dict = dict(
        actor_lr=1e-4, 
        critic_lr=3e-4, 
        temp_lr=3e-4, 
        hidden_dims=(128, 128, 128),
        num_qs=10,
        discount=0.999, 
        tau=0.005
    )

    variant, args = parse_training_args(train_args_dict, parser)
    
    # Sync hyperparameters
    variant.train_kwargs['beta'] = variant.beta
    variant.train_kwargs['kl_exponent'] = variant.kl_exponent
    variant.train_kwargs['use_entropy'] = variant.use_entropy

    main(variant)
    sys.exit()

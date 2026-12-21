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

    from examples.train_sim import main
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
    parser.add_argument('--query_freq', default=-1, help='query frequency', type=int)
    parser.add_argument('--beta', default=0.0, help='KL penalty coefficient', type=float)
    parser.add_argument('--tanh_distribution', default=1, help='use tanh distribution', type=int) # TODO: bool flag somehow cursed
    parser.add_argument('--std_init_scale', default=1e-2, help='initialization scale for std', type=float)
    parser.add_argument('--per_step', default=0, help='0: not per step, 1: per step', type=int)
    parser.add_argument('--use_entropy', default=0, help='0: no entropy in sac, 1: entropy target', type=int)
    parser.add_argument('--drop_every', default=0, help='drop beta every N steps', type=int)
    parser.add_argument('--kl_exponent', default=1, help='Exponent for KL loss', type=int)
    parser.add_argument('--probe', default=0, help='probe for data collection', type=int)
    parser.add_argument('--probe_fraction', default=0.6, help="probe fraction", type=float)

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
    

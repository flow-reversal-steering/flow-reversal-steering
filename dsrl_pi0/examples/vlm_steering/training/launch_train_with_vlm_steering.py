"""Minimal CLI for the 4-phase VLM-steered DSRL pipeline.

Phase knobs (the only "new" arguments vs. ``launch_train_sim_variable``):

  --steering_target_successes  Phase 1 stop criterion (default 5).
  --steering_max_trajs         Optional cap to bail out of Phase 1 on hard tasks.
  --dsbc_steps                 Phase 2 NLL gradient steps; 0 disables.
  --critic_warmup_steps        Phase 3 critic-only steps; 0 disables.
  --bc_mode                    Phase 4 BC source: ``success`` (NLL on success buffer) or ``all``
                               (NLL on online buffer).
  --bc_weight                  Phase 4 BC penalty weight; 0 = vanilla DSRL.

Everything else mirrors the standard DSRL launcher's defaults; only the args that are likely to
vary at the experiment level (task / seed / batch / VLM endpoint / LIBERO config / W&B / logging
intervals) are exposed here.
"""
import argparse
import logging
import sys
import tempfile


if __name__ == "__main__":
    _orig_fh = logging.FileHandler

    class _PatchedFH(_orig_fh):
        def __init__(self, filename, *a, **kw):
            if filename == "/tmp/robosuite.log":
                filename = tempfile.mkstemp(prefix="robosuite_", suffix=".log")[1]
                print(f"Monkey-patched logs to {filename}")
            super().__init__(filename, *a, **kw)

    logging.FileHandler = _PatchedFH
    if not logging.root.handlers:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from examples.vlm_steering.training.train_with_vlm_steering import main
    from jaxrl2.utils.launch_util import parse_training_args

    parser = argparse.ArgumentParser(
        description="VLM-steered DSRL: noise-inversion collection -> DSBC -> critic warmup -> RL with BC weight.",
    )

    # ---- core experiment knobs (subset of launch_train_sim_variable) ----
    parser.add_argument("--task_id", default=58, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--max_steps", default=int(1e6), type=int)
    parser.add_argument("--exp_dir", default="logs", type=str)
    parser.add_argument("--prefix", default="", type=str)
    parser.add_argument("--suffix", default="", type=str)
    parser.add_argument("--launch_group_id", default="", type=str)
    parser.add_argument("--wandb_project", default="dsrl_vlm_steering", type=str)
    parser.add_argument("--checkpoint_dir", default="", type=str,
                        help="Override Pi0 checkpoint dir (must support infer_inverted_noise).")
    parser.add_argument("--benchmark_name", default="libero_90", type=str)
    parser.add_argument("--openpi_config", default="pi0_libero_90", type=str)

    # ---- DSRL noise-actor / loop knobs (sensible defaults from launch_train_sim_variable) ----
    parser.add_argument("--add_states", default=1, type=int)
    parser.add_argument("--resize_image", default=84, type=int)
    parser.add_argument("--query_freq", default=10, type=int)
    parser.add_argument("--residual_query_freq", default=1, type=int)
    parser.add_argument("--multi_grad_step", default=1, type=int)
    parser.add_argument("--start_online_updates", default=1000, type=int)
    parser.add_argument("--num_online_gradsteps_batch", default=-1, type=int)
    parser.add_argument("--log_interval", default=1000, type=int)
    parser.add_argument("--eval_interval", default=10000, type=int)
    parser.add_argument("--checkpoint_interval", default=10000, type=int)
    parser.add_argument(
        "--use_eval_interval_schedule",
        default=0,
        type=int,
        help="If 1, tighten eval/checkpoint interval after 250k training steps (vanilla loop only).",
    )
    parser.add_argument(
        "--exploration_outcome_window",
        default=50,
        type=int,
        help="Rolling window for exploration moving-average success rate and traj length.",
    )
    parser.add_argument("--eval_episodes", default=20, type=int)
    parser.add_argument("--delay", default=10, type=int)
    parser.add_argument("--probe", default=0, type=int)
    parser.add_argument("--probe_fraction", default=0.6, type=float)
    parser.add_argument("--beta", default=0.0, type=float)
    parser.add_argument("--kl_exponent", default=1, type=int)
    parser.add_argument("--tanh_distribution", default=1, type=int)
    parser.add_argument("--std_init_scale", default=1e-2, type=float)
    parser.add_argument("--use_entropy", default=0, type=int)
    parser.add_argument("--drop_every", default=0, type=int)

    # ---- VLM steering (Phase 1 noise_inversion path is mandatory) ----
    parser.add_argument("--vlm_steering_port", default=0, type=int,
                        help="Required for vLLM backends; ignored for Gemini (gemini in --vlm_steering_model).")
    parser.add_argument("--vlm_steering_host", default="localhost", type=str)
    parser.add_argument("--vlm_steering_model", default="", type=str)
    parser.add_argument("--vlm_steering_max_timesteps", default=60, type=int)
    parser.add_argument("--vlm_max_tokens", default=256, type=int)
    parser.add_argument("--vlm_inversion_num_steps", default=10, type=int)
    # Default matches ``conf/noise/noise_inversion.yaml`` (action_scale: 1.0) so training and
    # ``displayed_steering`` produce byte-identical inverted-noise chunks for the same direction.
    # Lowering this scale below 1.0 was the historical cause of "gripper barely moves in training
    # but works in displayed" -- the synthetic delta per step (chunk[:, :3] = d * scale) shrinks
    # accordingly, so the recovered noise has a much weaker steering signal.
    parser.add_argument("--vlm_inversion_action_scale", default=1.0, type=float)
    parser.add_argument("--invert_vlm_steering", default=0, type=int)
    parser.add_argument(
        "--vlm_prompt_style",
        default="planar",
        type=str,
                        help="VLM system prompt: 'planar' (axis booleans) or 'verb_coords' / 'verb_coords_one_stage' "
                             "({verb: manipulate|grasp|move, coords: [x,y] in -1,0,1}).",
    )
    # ---- Phase knobs (the only "new" args) ----
    parser.add_argument(
        "--phase1_omit_failures_from_rl_buffer",
        default=0,
        type=int,
        help="If 1, unsuccessful Phase-1 trajectories are not added to the online replay buffer, "
             "so they never feed DSBC or the RL loop (only successes are buffered from Phase 1). "
             "Default 0: failures still populate the online buffer (legacy).",
    )
    parser.add_argument("--steering_target_successes", default=5, type=int,
                        help="Phase 1: number of successful trajectories to collect with VLM steering.")
    parser.add_argument("--steering_max_trajs", default=0, type=int,
                        help="Phase 1: optional cap on total rollouts (0 = no cap).")
    parser.add_argument("--phase12_eval_interval", default=500, type=int,
                        help="Phases 1-2: training-step interval between perform_control_eval calls. "
                             "Phase 1 has no gradient steps (pure rollout), so this only fires during "
                             "Phase 2 (every N DSBC NLL steps). 0 disables.")
    parser.add_argument("--render_phase1", default=0, type=int,
                        help="Phase 1: if 1, render every VLM-steered rollout with instruction "
                             "overlays and log to W&B as 'phase1/vlm_traj_video' (GIF mirrored to "
                             "outputdir). 0 disables.")
    parser.add_argument("--dsbc_steps", default=0, type=int,
                        help="Phase 2: NLL-on-success gradient steps (0 disables).")
    parser.add_argument("--critic_warmup_steps", default=0, type=int,
                        help="Phase 3: critic-only warmup steps after DSBC (0 disables).")
    parser.add_argument("--bc_mode", default="success", choices=["success", "all"],
                        help="Phase 4: BC penalty data source. 'success' = NLL on success buffer; "
                             "'all' = NLL on online buffer.")
    parser.add_argument("--bc_weight", default=0.0, type=float,
                        help="Phase 4: BC NLL weight (TD3+BC-style penalty). 0 = vanilla DSRL.")
    parser.add_argument(
        "--bc_weight_decay_halve_on_exploration_success",
        default=0,
        type=int,
        help="If 1, Phase 4 BC weight starts at bc_weight and is multiplied by 0.5 after "
             "each successful exploration rollout (vanilla DSRL env collection, not eval).",
    )
    parser.add_argument(
        "--coldstart_load_mode",
        default="first",
        choices=["as_saved", "first", "repeat7"],
        help="repeat7: SAC (1,7) from average-transform pickles; Pi0 pads dims 7+ with N(0,1).",
    )

    train_args_dict = dict(
        actor_lr=1e-4, critic_lr=3e-4, temp_lr=3e-4,
        hidden_dims=(128, 128, 128),
        cnn_features=(32, 32, 32, 32), cnn_strides=(2, 1, 1, 1), cnn_padding="VALID",
        latent_dim=50, discount=0.999, tau=0.005,
        critic_reduction="mean", dropout_rate=0.0, aug_next=1,
        use_bottleneck=True, encoder_type="small", encoder_norm="group",
        use_spatial_softmax=True, softmax_temperature=-1, target_entropy="auto",
        num_qs=10, action_magnitude=1.0, num_cameras=1,
    )

    variant, _ = parse_training_args(train_args_dict, parser)
    print(variant)
    main(variant)
    sys.exit()

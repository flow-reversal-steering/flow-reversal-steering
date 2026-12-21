import numpy as np

def pose_mse_score(
    predicted, 
    reference, 
    env, 
    weights=None,
    rot_beta=0., 
    gripper_beta=0., 
    use_first_n=None
):
    """
    predicted: [n, chunk_len, 7]
    reference: [chunk_len, 7]
    weights: [chunk_len] array of weights for each timestep (position of chunk).
             Will be normalized internally so sum(weights)=1.
    """

    chunk_len = reference.shape[0]

    # Handle use_first_n
    if use_first_n is not None:
        assert predicted.shape[1] >= use_first_n and reference.shape[0] >= use_first_n
        predicted = predicted[:, :use_first_n, :]
        reference  = reference[:use_first_n, :]

        if weights is not None:
            weights = weights[:use_first_n]
        chunk_len = use_first_n

    # If no weights given, use uniform weighting
    if weights is None:
        weights = np.ones(chunk_len, dtype=float)
    weights = np.array(weights, dtype=float)
    weights = weights / (weights.sum() + 1e-9)    # normalize

    # Extract pose components
    predicted_poses = predicted[:, :, :6]
    reference_poses = reference[:, :6]

    # Unnormalize via env controller
    predicted_poses_unnorm = np.array([
        np.array([env.robots[0].controller.scale_action(p) for p in single_predicted_poses])
        for single_predicted_poses in predicted_poses
    ])
    reference_poses_unnorm = np.array([
        env.robots[0].controller.scale_action(p) for p in reference_poses
    ])


    # Compute cumulative positions
    predicted_pos = np.cumsum(predicted_poses_unnorm[:, :, :3], axis=1)
    reference_pos = np.cumsum(reference_poses_unnorm[:, :3], axis=0)    # (chunk_len, 3)

    # Compute weighted MSE per candidate
    # predicted_pos: (n, chunk_len, 3)
    # reference_pos: (chunk_len, 3)
    # weights: (chunk_len,)
    diff = predicted_pos - reference_pos.reshape(1, chunk_len, 3)
    sq = diff ** 2  # (n, chunk_len, 3)

    # Weighted sum over timesteps and xyz
    pos_mse = np.sum(sq * weights.reshape(1, chunk_len, 1), axis=(1, 2))

    return pos_mse
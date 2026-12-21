"""Test if offseting the gripper down fixes the v gap without changing intrinsics."""
import numpy as np

cam_pos = np.array([0.60657737, 0.0, 0.96])
cam_xmat = np.array([
    [-1.72339050e-06, -5.28769744e-01,  8.48765314e-01],
    [ 1.00000000e+00, -7.82314965e-07,  1.54309560e-06],
    [-1.51940455e-07,  8.48765314e-01,  5.28769744e-01],
])
fov_deg = 45.0
fov_convention = "diagonal"  # "vertical" for MuJoCo cam_fovy, "diagonal" for metadata/UI-style FoV
H, W = 256, 256
grip = np.array([-5.84646606e-02, 2.26871312e-12, 6.81279476e-01])
TARGET_GRIP_VLM = (110, 49)

def native_to_vlm(u_nat, v_nat, H=256, W=256, out=224):
    u_flip = (W - 1) - u_nat
    v_flip = (H - 1) - v_nat
    scale = out / max(H, W)
    return u_flip * scale, v_flip * scale

def intrinsics_from_fov(fov_deg: float, H: int, W: int, convention: str):
    """Return (fx, fy) from either vertical or diagonal FoV.

    For square images, diagonal FoV inflates focal length by sqrt(2) vs vertical FoV.
    """
    fov_rad = np.deg2rad(float(fov_deg))
    if convention == "vertical":
        fy = 0.5 * H / np.tan(0.5 * fov_rad)
        fx = fy
        return fx, fy
    if convention == "diagonal":
        diag = np.sqrt(float(H * H + W * W))
        # With square pixels, focal length is isotropic: fx == fy == f.
        # Diagonal FoV constrains the same f via image diagonal.
        fdiag = 0.5 * diag / np.tan(0.5 * fov_rad)
        fx = fdiag
        fy = fdiag
        return fx, fy
    raise ValueError(f"Unknown fov convention: {convention}")

fx, fy = intrinsics_from_fov(fov_deg, H, W, fov_convention)
cx, cy = 0.5 * W, 0.5 * H

R = cam_xmat.T
t = -R @ cam_pos

def project(pt):
    p = R @ pt + t
    denom = -p[2]
    u = fx * (p[0] / denom) + cx
    v = fy * (p[1] / denom) + cy  # Variant B
    return native_to_vlm(u, v)

print("Original Grip Z:", grip[2])
print(f"FoV={fov_deg:.2f} deg ({fov_convention}), fx={fx:.2f}, fy={fy:.2f}")
u_orig, v_orig = project(grip)
print(f"Original VLM: ({u_orig:.1f}, {v_orig:.1f}), err_v: {v_orig - TARGET_GRIP_VLM[1]:.1f}")

# Try offsetting Z
print("\n--- Testing Z offsets ---")
for z_offset in [-0.01, -0.02, -0.03, -0.04, -0.05, -0.06, -0.07, -0.1]:
    test_grip = grip.copy()
    test_grip[2] += z_offset
    u, v = project(test_grip)
    err_v = v - TARGET_GRIP_VLM[1]
    match = " <-- MATCH" if abs(err_v) < 2 else ""
    print(f"Offset {z_offset:.2f} (Z={test_grip[2]:.3f}) -> VLM ({u:.1f}, {v:.1f}), err_v: {err_v:+.1f}{match}")

# What if the offset is along the gripper's local Z axis?
# Gripper is pointing down, but maybe slightly tilted?
# Usually in LIBERO, initial pose is pointing straight down.

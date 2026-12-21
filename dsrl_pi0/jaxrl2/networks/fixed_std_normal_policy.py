# ### RESIDUAL CHANGES ###
# Fixed-std policy for ResidualSAC: std fixed at 0.05, no learned log_std.
# Used only by ResidualSACLearner.
from typing import Optional, Sequence

import distrax
import flax.linen as nn
import jax.numpy as jnp

from jaxrl2.networks import MLP
from jaxrl2.networks.constants import default_init
from jaxrl2.networks.learned_std_normal_policy import TanhMultivariateNormalDiag

FIXED_STD = 0.05


class FixedStdTanhNormalPolicy(nn.Module):
    """Tanh-squashed Normal with fixed scale_diag (no learned std). For ResidualSAC only."""
    hidden_dims: Sequence[int]
    action_dim: int
    dropout_rate: Optional[float] = None
    fixed_std: float = FIXED_STD
    low: Optional[float] = None
    high: Optional[float] = None

    @nn.compact
    def __call__(self,
                 observations: jnp.ndarray,
                 training: bool = False) -> distrax.Distribution:
        outputs = MLP(self.hidden_dims,
                     activate_final=True,
                     dropout_rate=self.dropout_rate)(observations,
                                                     training=training)
        means = nn.Dense(self.action_dim, kernel_init=default_init(1e-2))(outputs)
        # Fixed std: same shape as means, no learned parameters
        scale_diag = jnp.broadcast_to(
            jnp.array(self.fixed_std, dtype=means.dtype),
            means.shape,
        )
        distribution = TanhMultivariateNormalDiag(
            loc=means,
            scale_diag=scale_diag,
            low=self.low,
            high=self.high,
        )
        return distribution

# ### END RESIDUAL CHANGES ###

from typing import Dict, Optional, Tuple

from openpi.models import model as _model
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi.shared import array_typing as at


class EmbeddingManager(nnx.Module):
    """
    Manages learnable embeddings for textual inversion.
    
    Expected flow:
    1. Tokenizer/Data Loader inserts N placeholder tokens in the prompt.
    2. __call__(): Substitutes these tokens with learned embeddings (JIT-friendly).
    """
    def __init__(
        self,
        tokenizer,
        placeholder_strings: list[str],
        token_remap: Dict[str, int],
        embed_dim: int = 2048,
    ):
        """
        Args:
            tokenizer: The tokenizer to use for encoding.
            placeholder_strings: List of placeholder strings.
            token_remap: Dictionary mapping placeholder string to expansion length N.
            embed_dim: Dimension of the embeddings.
        """
        self.tokenizer = tokenizer
        self.placeholder_strings = placeholder_strings
        self.embed_dim = embed_dim
        self.token_remap = token_remap

        self.string_to_token_dict: Dict[str, int] = {}
        self.string_to_param_dict = nnx.Dict()
        
        for idx, placeholder in enumerate(placeholder_strings):
            tokens = tokenizer.encode(placeholder, add_bos=False, add_eos=False)
            if len(tokens) != 1:
                # Some tokenizers might tokenize a placeholder character into multiple tokens.
                # Here we assume it's a single token for simplicity of finding it.
                logger.warning(f"Placeholder '{placeholder}' tokenizes to {len(tokens)} tokens: {tokens}. Using first token only.")
            
            token_id = int(tokens[0])
            self.string_to_token_dict[placeholder] = token_id
            
            seq_len = token_remap.get(placeholder, 1)
            self.string_to_param_dict[placeholder] = nnx.Param(
                jnp.zeros((seq_len, embed_dim))
            )

    def set_embedding(self, name: str, embedding: jax.Array):
        """Sets the embedding parameter for a placeholder."""
        if name not in self.string_to_token_dict:
            raise ValueError(f"Placeholder '{name}' not found in registered strings.")
        
        target_len = self.token_remap.get(name, 1)
        if embedding.ndim == 1:
            embedding = embedding[None, :]
        
        if embedding.shape[0] != target_len:
             if embedding.shape[0] == 1 and target_len > 1:
                 embedding = jnp.repeat(embedding, target_len, axis=0)
                 key = jax.random.PRNGKey(0)
                 noise = 0.02 * jax.random.normal(key, embedding.shape, dtype=embedding.dtype)
                 embedding = embedding + noise
             else:
                 raise ValueError(f"Embedding for '{name}' has shape {embedding.shape}, expected ({target_len}, {self.embed_dim})")

        self.string_to_param_dict[name] = nnx.Param(embedding)

    def regularization_loss(self, initial_embeddings: Dict[str, jax.Array] = None) -> jax.Array:
        """Computes L2 regularization loss towards initial embeddings."""
        loss = jnp.array(0.0)
        if initial_embeddings is None:
            return loss
            
        for name, param in self.string_to_param_dict.items():
            if name in initial_embeddings:
                target = initial_embeddings[name]
                if target.ndim == 1:
                    target = target[None, :]
                target = jnp.broadcast_to(target, param.value.shape)
                loss += jnp.sum((param.value - target) ** 2)
        return loss

    def __call__(
        self,
        token_ids: at.Int[at.Array, "b s"],
        embeddings: at.Float[at.Array, "b s d"],
        mask: at.Bool[at.Array, "b s"],
    ) -> Tuple[at.Float[at.Array, "b s d"], at.Bool[at.Array, "b s"]]:
        """
        Substitute embeddings for placeholder tokens with learned embeddings.
        
        This assumes that the token_ids already contains N tokens (usually the same placeholder ID)
        representing the expansion space for each placeholder.
        
        Args:
            token_ids: Token IDs, shape (batch, seq_len)
            embeddings: Embeddings from the base model, shape (batch, seq_len, dim)
            mask: Attention mask, shape (batch, seq_len)
            
        Returns:
            Tuple of (substituted_embeddings, mask) - same shapes as input
        """
        if not self.placeholder_strings:
            return embeddings, mask
            
        # Process each placeholder
        for name in self.placeholder_strings:
            pid = self.string_to_token_dict[name]
            p_len = self.token_remap.get(name, 1)
            p_emb = self.string_to_param_dict[name].value  # (p_len, D)
            
            # Find positions of this placeholder token
            is_placeholder = (token_ids == pid)  # (B, S)
            
            # Cumulative count to find index within the expanded sequence (0 to p_len-1)
            cumsum = jnp.cumsum(is_placeholder.astype(jnp.int32), axis=1)  # (B, S)
            indices = (cumsum - 1) % p_len  # (B, S)
            
            substitution_emb = p_emb[indices]  # (B, S, D)
            substitution_emb = substitution_emb.astype(embeddings.dtype)
            
            embeddings = jnp.where(
                is_placeholder[:, :, None],  # (B, S, 1)
                substitution_emb,
                embeddings
            )
        
        return embeddings, mask

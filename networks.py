import torch
from torch import nn
import itertools


class LightweightTransformerLayer(nn.Module):
    def __init__(
        self,
        d_model,
        num_heads,
        dropout_rate=0.1,
        activation=nn.Tanh(),
        use_norms=True,
    ):
        super().__init__()

        self.dropout_rate = dropout_rate
        self.use_norms = use_norms

        # Use PyTorch's built-in multihead attention
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout_rate,
            batch_first=True,
        )

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            activation,
            nn.Dropout(dropout_rate),
            nn.Linear(d_model * 2, d_model),
        )

        self.dropout = nn.Dropout(dropout_rate)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def update_dropout_rate(self, new_rate):
        """Update dropout rate across all dropout layers in the module."""
        self.dropout_rate = new_rate

        # Update MultiheadAttention dropout
        self.multihead_attn.dropout = new_rate

        # Update FFN dropout
        for module in self.ffn:
            if isinstance(module, nn.Dropout):
                module.p = new_rate

        # Update main dropout
        self.dropout.p = new_rate

    def forward(self, x, z_embedding):
        # x: [num_nodes, d_model]
        # z_embedding: [1, d_model]

        # Add batch dimension for MultiheadAttention
        x_batch = x.unsqueeze(0)  # [1, num_nodes, d_model]
        z_batch = z_embedding.unsqueeze(0)  # [1, 1, d_model]

        # Apply cross-attention
        residual = x_batch
        if self.use_norms:
            x_norm = self.norm1(x_batch)
        else:
            x_norm = x_batch

        # MultiheadAttention handles all the projections and attention internally
        attn_output, _ = self.multihead_attn(
            query=x_norm,  # [1, num_nodes, d_model]
            key=z_batch,  # [1, 1, d_model]
            value=z_batch,  # [1, 1, d_model]
            need_weights=False,
        )

        x_batch = residual + self.dropout(attn_output)

        # Feed-forward with residual connection
        residual = x_batch
        if self.use_norms:
            x_norm = self.norm2(x_batch)
        else:
            x_norm = x_batch
        x_batch = residual + self.dropout(self.ffn(x_norm))

        # Remove batch dimension
        x = x_batch.squeeze(0)  # [num_nodes, d_model]

        return x


class PairwiseFlux_transformer(nn.Module):
    def __init__(
        self,
        Npou,
        num_input_params,
        num_fields=1,
        problem_dim=1,
        use_oriented_areas=False,
        num_blocks=3,  # number of transformer blocks
        latent_dim=128,
        num_heads=4,
        dropout_rate=0,
        activation=nn.Tanh(),
        use_norms=True,
    ):
        super().__init__()

        self.Npou = Npou
        self.num_one_forms = self.Npou * (self.Npou - 1) // 2
        self.num_input_params = num_input_params
        self.num_fields = num_fields
        self.use_oriented_areas = use_oriented_areas
        self.activation = activation
        self.indexer = torch.tensor(list(itertools.combinations(range(Npou), 2)))

        self.dropout_rate = dropout_rate

        # embedding from u to a latent space
        self.u_embedding = nn.Linear(num_fields, latent_dim // 4)

        # embedding from oriented_areas to a latent space
        self.oriented_areas_embedding = nn.Linear(problem_dim, latent_dim // 2)

        # embedding from z to a latent space
        self.z_embedding = nn.Linear(num_input_params, latent_dim)

        # projection from latent space to num_fields
        self.final_projection = nn.Linear(latent_dim, num_fields)

        # transformer blocks
        self.transformer_blocks = nn.ModuleList(
            LightweightTransformerLayer(
                latent_dim,
                num_heads,
                dropout_rate,
                activation,
                use_norms=use_norms,
            )
            for _ in range(num_blocks)
        )

    def update_dropout_rate(self, new_rate):
        self.dropout_rate = new_rate
        for block in self.transformer_blocks:
            block.update_dropout_rate(new_rate)

    def f(self, psi_hat, z, oriented_areas, flip=False):
        # get u_i and u_j and project into latent space
        u_i = self.u_embedding(psi_hat[self.indexer][:, 0])
        u_j = self.u_embedding(psi_hat[self.indexer][:, 1])
        if flip:
            u_i_u_j = torch.cat([u_j, u_i], dim=1)
        else:
            u_i_u_j = torch.cat([u_i, u_j], dim=1)

        # project each of the oriented areas to a latent space
        oriented_areas = self.oriented_areas_embedding(oriented_areas)

        # cat these to u_i_u_j
        u_i_u_j = torch.cat([u_i_u_j, oriented_areas], dim=1)

        # embed z
        z = self.z_embedding(z).unsqueeze(0)

        for block in self.transformer_blocks:
            u_i_u_j = block(u_i_u_j, z)

        if flip:
            return self.final_projection(u_i_u_j) * torch.nn.functional.tanh(
                psi_hat[self.indexer][:, 0] - psi_hat[self.indexer][:, 1]
            )
        else:
            return self.final_projection(u_i_u_j)

    def forward(self, psi_hat, z, oriented_areas):
        if len(z.shape) == 1:
            return self.f(psi_hat, z, oriented_areas)
        else:
            return torch.vmap(self.f, randomness="different")(
                psi_hat, z, oriented_areas
            )


class W_NN_transformer(nn.Module):
    def __init__(
        self,
        Npou,  # desired number of POUs *not* including boundary POUs
        num_nodes,  # number of nodes on the fine mesh
        num_input_params,
        node_positions,  # tensor of shape (num_nodes, num_dimension)
        boundary_mask=None,  # tensor with True if the node is a dirichlet boundary node
        boundary_groups=None,
        num_blocks=3,  # number of transformer blocks
        hidden_layer_width=128,
        num_heads=4,
        dropout_rate=0,
        activation=nn.GELU(),
        use_norms=True,
        output_source=False,
    ):
        super().__init__()

        self.Npou = Npou
        self.activation = activation
        self.num_input_params = num_input_params
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.output_source = output_source

        self.problem_dim = node_positions.shape[1]
        self.z_dim = num_input_params
        self.latent_dim = hidden_layer_width
        self.num_nodes = num_nodes
        self.node_positions = node_positions.clone()

        self.dropout_rate = dropout_rate

        # Scale node positions to [-1, 1]
        for dim in range(self.problem_dim):
            self.node_positions[:, dim] = (
                self.node_positions[:, dim] - self.node_positions[:, dim].min()
            ) / (self.node_positions[:, dim].max() - self.node_positions[:, dim].min())
            self.node_positions[:, dim] = 2 * self.node_positions[:, dim] - 1

        # Initial embeddings
        self.x_embedding = nn.Linear(self.problem_dim, self.latent_dim)
        self.z_embedding = nn.Linear(self.z_dim, self.latent_dim)

        # Transformer blocks
        self.transformer_blocks = nn.ModuleList(
            [
                LightweightTransformerLayer(
                    d_model=self.latent_dim,
                    num_heads=num_heads,
                    dropout_rate=dropout_rate,
                    activation=activation,
                    use_norms=use_norms,
                )
                for _ in range(num_blocks)
            ]
        )

        # Final projection for class probabilities
        self.final_projection = nn.Linear(self.latent_dim, self.Npou)

        # Final projection for source term
        if output_source:
            self.source_projection = nn.Linear(self.latent_dim, 1)

        # Boundary handling
        self.boundary_mask = boundary_mask
        if boundary_mask is not None:
            self.W_mask = boundary_mask.flatten().repeat(Npou, 1)
            self.bc_pous_add_on = torch.zeros(
                len(boundary_groups),
                num_nodes,
                device=boundary_mask.device,
            )
            for k, v in boundary_groups.items():
                self.bc_pous_add_on[k - 1, v] = 1.0
            self.non_boundary_node_indices = (~self.W_mask[0]).nonzero().squeeze()
        self.actual_Npou = Npou + (
            self.bc_pous_add_on.shape[0] if self.boundary_mask is not None else 0
        )

    def single_forward(self, z):
        # Initial embeddings
        x_emb = self.x_embedding(self.node_positions)  # [num_nodes, latent_dim]
        z_emb = self.z_embedding(z).unsqueeze(0)  # [1, latent_dim]

        # Process through transformer blocks
        for block in self.transformer_blocks:
            x_emb = block(x_emb, z_emb)

        # Option 1: Apply the final projection and transpose to get [Npou, num_nodes]
        W = self.final_projection(x_emb).T

        if self.output_source:
            source = self.source_projection(x_emb)
            return source

        # Handle boundaries if needed
        if self.boundary_mask is None:
            return torch.softmax(W, dim=0)
        else:
            shortened_W = W[~self.W_mask].reshape(self.Npou, -1)
            shortened_W = torch.softmax(shortened_W, dim=0)
            full_W = torch.zeros_like(W)
            full_W[:, self.non_boundary_node_indices] = shortened_W
            return torch.cat([full_W, self.bc_pous_add_on], dim=0)

    def forward(self, x):
        if len(x.shape) == 1:
            return self.single_forward(x)
        else:
            return torch.vmap(self.single_forward, randomness="different")(x)

    def update_dropout_rate(self, new_rate):
        self.dropout_rate = new_rate
        for block in self.transformer_blocks:
            block.update_dropout_rate(new_rate)

    def to(self, *args, **kwargs):
        # Call the parent class's to() method
        device, dtype, non_blocking, convert_to_format = torch._C._nn._parse_to(
            *args, **kwargs
        )

        if dtype is not None:
            self = super().to(dtype=dtype, non_blocking=non_blocking, **kwargs)
        if device is not None:
            self = super().to(device=device, non_blocking=non_blocking, **kwargs)

        # Move custom tensors
        self.node_positions = self.node_positions.to(
            device=device, dtype=dtype, non_blocking=non_blocking
        )

        if self.boundary_mask is not None:
            self.boundary_mask = self.boundary_mask.to(
                device=device, dtype=dtype, non_blocking=non_blocking
            )
            self.W_mask = self.W_mask.to(
                device=device, dtype=dtype, non_blocking=non_blocking
            )
            self.bc_pous_add_on = self.bc_pous_add_on.to(
                device=device, dtype=dtype, non_blocking=non_blocking
            )
            self.non_boundary_node_indices = self.non_boundary_node_indices.to(
                device=device, dtype=torch.long, non_blocking=non_blocking
            )

        return self

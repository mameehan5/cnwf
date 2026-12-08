import torch
from typing import List, Union
import itertools


class NonlinearSolver:
    def __init__(
        self,
        M,
        K,
        W_model,
        num_fields=1,
        G: Union[torch.Tensor, List[torch.Tensor]] = None,
        flux_model=None,
        source_model=None,
        default_dir_bcs=None,
        num_iters=50,
        tol=1e-12,
        phi_evaluated_sparse=None,
        grad_phi_evaluated_sparse=None,
        projection_matrix=None,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    ):
        self.device = device
        self.W_model = W_model.to(device)

        self.flux_model = flux_model.to(device) if flux_model is not None else None
        self.source_model = (
            source_model.to(device) if source_model is not None else None
        )

        self.K = K.to(device).to_sparse_csr()
        self.M = M.to(device).to_sparse_csr()

        self.G = self._process_G(G)

        self.Npou = self.W_model.Npou
        self.actual_Npou = self.W_model.actual_Npou
        self.num_fields = num_fields

        self.setup_bc_masks()
        self.construct_delta0()

        if self.actual_Npou == self.Npou:
            self.default_dir_bcs = None
        elif default_dir_bcs is None:
            self.default_dir_bcs = torch.zeros(
                self.actual_Npou - self.Npou, self.num_fields, device=self.device
            )
        else:
            self.default_dir_bcs = default_dir_bcs.to(device)

        self.models = [
            self.W_model,
            self.flux_model,
            self.source_model,
        ]

        self.num_iters = num_iters
        self.tol = tol

        # --- robustness knobs (defaults preserve existing behavior) ----------
        # Levenberg-Marquardt damping for the Newton step: solve
        # (J + lm_damping * diag(|J|)) delta = -H  instead of  J delta = -H.
        # 0.0 => pure Newton (unchanged).
        self.lm_damping = 0.0
        # Tolerance for INCLUDING a sample in the training loss. If None, falls
        # back to max(tol, 1e-6) so samples that converge well (but not to the
        # very tight forward-solve `tol`) still contribute to the loss.
        self.loss_tol = None

        self.eval_mode = False

        self.phi_evaluated_sparse = (
            phi_evaluated_sparse.to(device).to_sparse_csr()
            if phi_evaluated_sparse is not None
            else None
        )
        self.grad_phi_evaluated_sparse = grad_phi_evaluated_sparse
        if self.grad_phi_evaluated_sparse is not None:
            if not isinstance(self.grad_phi_evaluated_sparse, list):
                self.grad_phi_evaluated_sparse = [
                    self.grad_phi_evaluated_sparse.to(device).to_sparse_csr()
                ]
            self.grad_phi_evaluated_sparse = [
                grad_phi.to(device).to_sparse_csr()
                for grad_phi in self.grad_phi_evaluated_sparse
            ]

        self.projection_matrix = (
            projection_matrix.to(device).to_sparse_csr()
            if projection_matrix is not None
            else None
        )

    def train(self):
        """Set all models to training mode."""
        self.eval_mode = False
        for model in self.models:
            if model is not None and hasattr(model, "train"):
                model.train()

    def eval(self):
        """Set all models to evaluation mode."""
        self.eval_mode = True
        for model in self.models:
            if model is not None and hasattr(model, "eval"):
                model.eval()

    def _process_G(self, G):
        if G is None:
            return None
        elif isinstance(G, torch.Tensor):
            return [G.to(self.device)]
        elif isinstance(G, list):
            return [g.to(self.device) for g in G]
        else:
            raise ValueError(
                "G must be None, a torch.Tensor, or a list of torch.Tensor"
            )

    def setup_bc_masks(self):
        self.psi_boundary_keys = torch.arange(self.actual_Npou)[self.Npou :]
        self.psi_boundary_mask = torch.zeros(
            self.actual_Npou, dtype=torch.bool, device=self.device
        )
        self.psi_boundary_mask[self.psi_boundary_keys] = True

        self.psi_boundary_mask = self.psi_boundary_mask.repeat(self.num_fields)
        self.psi_boundary_keys = self.psi_boundary_mask.nonzero().reshape(-1)

        self.overwrite_mask = torch.zeros(
            self.num_fields * self.actual_Npou,
            self.num_fields * self.actual_Npou,
            dtype=torch.bool,
        ).to(self.device)
        self.overwrite_mask[self.psi_boundary_keys, :] = True

    def construct_delta0(self):
        num_0forms = self.actual_Npou
        num_1forms = num_0forms * (num_0forms - 1) // 2
        delta0 = torch.zeros(num_1forms, num_0forms, device=self.device)
        cnt = 0
        for i in range(num_0forms):
            for j in range(i + 1, num_0forms):
                delta0[cnt, i] = -1
                delta0[cnt, j] = 1
                cnt += 1
        self.delta0 = delta0
        if self.num_fields > 1:
            self.delta0_block_diag = torch.kron(
                torch.eye(self.num_fields, device=self.device), delta0
            )

    def compute_psi_1_integrals(self, G, W):
        indices_to_pull_out = torch.ones(
            self.actual_Npou, self.actual_Npou, dtype=torch.bool, device=self.device
        ).triu(diagonal=1)
        G_psi = W @ G @ W.T - W @ G.T @ W.T
        return G_psi[indices_to_pull_out]

    def compute_oriented_areas(self, W):
        if self.G is None:
            return None

        psi_1_integrals = [
            torch.vmap(lambda W: self.compute_psi_1_integrals(G, W))(W) for G in self.G
        ]
        oriented_areas = torch.stack(psi_1_integrals, dim=-1)
        return oriented_areas.abs()

    def compute_M1(self, W):
        psi_evaluated = W @ self.phi_evaluated_sparse
        grad_psi_evaluated = [
            W @ grad_phi for grad_phi in self.grad_phi_evaluated_sparse
        ]
        psi_evaluated_unsqueezed = psi_evaluated.unsqueeze(-2)
        grad_psi_evaluated_unsqueezed = [
            grad_phi.unsqueeze(-3) for grad_phi in grad_psi_evaluated
        ]
        mixed_terms = [
            psi_evaluated_unsqueezed * grad_psi
            for grad_psi in grad_psi_evaluated_unsqueezed
        ]
        one_forms = [
            mixed_term - mixed_term.transpose(-2, -3) for mixed_term in mixed_terms
        ]
        indexer = torch.tensor(list(itertools.combinations(range(self.actual_Npou), 2)))
        M1 = [
            one_form[:, indexer[:, 0], indexer[:, 1]]
            @ one_form[:, indexer[:, 0], indexer[:, 1]].transpose(-1, -2)
            for one_form in one_forms
        ]
        return torch.stack(M1, dim=0).sum(dim=0)

    def _extra_H_args(self, W, z):
        """Hook returning a tuple of extra per-sample tensors to be appended to
        every ``self.H(...)`` call (and vmapped over the batch dimension).

        The base solver needs none; subclasses (e.g. the Robin solver) override
        this to thread quantities such as boundary POU traces into ``H``.
        Each returned tensor must have shape ``(batch, ...)``.
        """
        return ()

    def H(
        self,
        psi_hat,
        z,
        oriented_areas,
        K_psi,
        M_psi,
        M1_psi,
        source_psi,
        neu_bcs_psi,
        dir_bcs,
        *extra,
    ):
        batched = len(z.shape) > 1

        if batched:
            psi_hat_reshaped = psi_hat.reshape(
                z.shape[0], self.num_fields, -1
            ).transpose(-2, -1)
        else:
            psi_hat_reshaped = psi_hat.reshape(self.num_fields, -1).transpose(-2, -1)

        lhs = K_psi @ psi_hat_reshaped

        if self.flux_model:
            flux = self.flux_model(psi_hat_reshaped, z, oriented_areas)
            # flux = self.flux_model(M_psi.unsqueeze(-1) * psi_hat, z, oriented_areas)
            lhs += self.delta0.T @ M1_psi @ flux

        if self.source_model:
            q_psi = self.source_model(z)
            rhs = M_psi @ q_psi
            lhs -= rhs

        if hasattr(self, "source_terms"):
            lhs -= source_psi

        if batched:
            lhs = lhs.transpose(-2, -1).reshape(z.shape[0], -1)
        else:
            lhs = lhs.transpose(-2, -1).reshape(-1)

        lhs -= neu_bcs_psi

        lhs = torch.where(
            self.psi_boundary_mask,
            torch.zeros_like(lhs),
            lhs,
        )

        lhs += (
            torch.where(
                self.overwrite_mask,
                torch.eye(self.num_fields * self.actual_Npou, device=self.device),
                0.0,
            )
            @ psi_hat
        )

        rhs = torch.zeros_like(psi_hat)
        rhs[self.psi_boundary_keys] = dir_bcs.T.reshape(-1)

        lhs -= rhs

        return lhs, lhs

    def jacobian_at_solution(
        self,
        z,
        dir_bcs=[],
        neu_bcs=[],
        parameters_initial=None,
        num_iters=None,
        tol=None,
    ):
        """Run a forward solve and return the reduced Jacobian J = d H / d psi_hat
        evaluated at the converged state, along with the final residual H and
        the per-sample residual norm. Intended for health diagnostics; it does
        not build the autograd graph (everything is under no_grad).

        Returns
        -------
        J : (batch, n, n) tensor
        H : (batch, n) tensor (final residual)
        H_error : (batch,) tensor (RMS residual per sample)
        psi_hat : (batch, n) tensor (converged reduced state)
        """
        if num_iters is None:
            num_iters = self.num_iters
        if tol is None:
            tol = self.tol

        batch_size = z.shape[0]

        if isinstance(dir_bcs, list) and self.default_dir_bcs is not None:
            dir_bcs = self.default_dir_bcs.expand(
                batch_size, *self.default_dir_bcs.shape
            )

        with torch.no_grad():
            W = self.W_model(z)

            if self.source_model:
                source_psi = self.source_model(z)
            elif hasattr(self, "source_terms"):
                source_psi = W @ self.source_terms
            else:
                source_psi = torch.zeros(batch_size, device=self.device)

            K_psi = W @ self.K @ W.transpose(1, 2)
            M_psi = W @ self.M @ W.transpose(1, 2)
            M1_psi = self.compute_M1(W)

            if self.G is not None:
                oriented_areas = self.compute_oriented_areas(W)
            else:
                oriented_areas = torch.zeros(batch_size, device=self.device)

            if len(neu_bcs) == 0:
                neu_bcs_psi = torch.zeros(
                    batch_size, self.num_fields * self.actual_Npou
                ).to(self.device)
            else:
                neu_bcs_psi = (W @ neu_bcs).transpose(2, 1).reshape(batch_size, -1)

            extra_H_args = self._extra_H_args(W, z)

            if parameters_initial is None:
                parameters = torch.randn(
                    batch_size,
                    self.num_fields * self.actual_Npou,
                    device=self.device,
                ).clamp(-10.0, 10.0)
            else:
                parameters = parameters_initial.clone().to(self.device)

            psi_hat = parameters.clone()
            if not isinstance(dir_bcs, list):
                psi_hat[:, self.psi_boundary_keys] = dir_bcs.transpose(2, 1).reshape(
                    batch_size, -1
                )

            eta = torch.ones(batch_size, device=self.device)
            for itrs in range(num_iters):
                J, H = torch.vmap(
                    torch.func.jacrev(self.H, has_aux=True),
                    randomness="different",
                )(
                    psi_hat,
                    z,
                    oriented_areas,
                    K_psi,
                    M_psi,
                    M1_psi,
                    source_psi,
                    neu_bcs_psi,
                    dir_bcs,
                    *extra_H_args,
                )
                H_error = H.square().mean(dim=-1).sqrt()
                if H_error.max() < tol:
                    break
                if itrs > 0:
                    improved = (
                        H.square().mean(dim=-1).sqrt()
                        < old_H.square().mean(dim=-1).sqrt()
                    )
                    eta = torch.where(improved, 1.0, 0.5 * eta)
                    psi_hat = torch.where(
                        improved.unsqueeze(-1), psi_hat, old_psi_hat
                    )
                delta_psi_hat = -torch.linalg.solve(J, H)
                old_psi_hat = psi_hat.clone()
                if itrs == 0:
                    old_H = H.clone()
                else:
                    old_H = torch.where(improved.unsqueeze(-1), H, old_H)
                psi_hat = psi_hat + eta.unsqueeze(-1) * delta_psi_hat

        return J, H, H_error, psi_hat

    def compute_pou_masses(self, W):
        """Integrated mass of each coarse 0-form (POU): m_i = (W M 1)_i.

        W is (batch, actual_Npou, num_nodes). Returns (batch, actual_Npou).
        A POU collapsing shows up as its mass fraction -> 0.
        """
        ones = torch.ones(W.shape[-1], device=self.device, dtype=W.dtype)
        m_fine = self.M @ ones  # (num_nodes,) lumped fine mass
        return W @ m_fine  # (batch, actual_Npou)

    def health(self, W, J=None):
        """Lightweight diagnostics for detecting POU collapse / singular J.

        Returns a dict of float scalars safe to print each epoch:
          min_pou_max_mass_frac : over interior POUs, the smallest value of
                              each POU's *best* mass fraction across the batch
                              (-> 0 means a POU is dead for ALL parameters,
                              i.e. truly collapsed; a POU that is zero for some
                              parameters but large for others is NOT flagged)
          min_eff_active_pous : smallest per-parameter effective number of
                              active POUs, 1 / sum_i frac_i^2 (-> 1 means that
                              parameter's W is near rank-1 -> singular J)
          max_pou_overlap   : largest off-diagonal of the normalized interior
                              POU Gram W M W^T (-> 1 indicates two POUs merging)
          min_sigma_J       : smallest singular value of J over the batch
                              (-> 0 indicates a singular coarse Jacobian)
          cond_J            : largest condition number of J over the batch
        J is optional; pass it to populate the Jacobian diagnostics.
        """
        out = {}
        with torch.no_grad():
            masses = self.compute_pou_masses(W)[:, : self.Npou]
            total = masses.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            frac = masses / total  # (batch, Npou)
            # True collapse: a POU dead even at its most favorable parameter.
            out["min_pou_max_mass_frac"] = float(frac.max(dim=0).values.min())
            # Per-parameter conditioning: effective number of active POUs.
            eff = 1.0 / frac.square().sum(dim=-1).clamp_min(1e-30)
            out["min_eff_active_pous"] = float(eff.min())

            # Normalized overlap between interior POUs: W M W^T scaled by the
            # geometric mean of the diagonals. self.M is a sparse CSR tensor
            # which cannot multiply a batched (3-D) dense tensor, so apply it
            # per-batch-row on the 2-D transpose instead.
            M = self.M
            MWt = torch.stack([M @ W[b].transpose(0, 1) for b in range(W.shape[0])])
            gram = W @ MWt
            gram = gram[:, : self.Npou, : self.Npou]
            diag = torch.diagonal(gram, dim1=-2, dim2=-1).clamp_min(1e-30)
            denom = (diag.unsqueeze(-1) * diag.unsqueeze(-2)).sqrt()
            norm_gram = gram / denom
            eye = torch.eye(self.Npou, device=self.device).bool()
            off = norm_gram.masked_fill(eye, 0.0)
            out["max_pou_overlap"] = float(off.abs().max())

            if J is not None:
                svals = torch.linalg.svdvals(J)
                out["min_sigma_J"] = float(svals.min())
                out["cond_J"] = float(
                    (svals[:, 0] / svals[:, -1].clamp_min(1e-30)).max()
                )
        return out

    def loss(self, psi_hat, projected_WT, comparison_solns):
        batched = len(projected_WT.shape) > 2

        if batched:
            nodal_solns = projected_WT @ psi_hat.reshape(
                psi_hat.shape[0], self.num_fields, -1
            ).transpose(-2, -1)
        else:
            nodal_solns = projected_WT @ psi_hat.reshape(self.num_fields, -1).T

        mse_loss = torch.nn.functional.mse_loss(
            nodal_solns, comparison_solns, reduction="mean"
        )
        # smooth_l1_loss = torch.nn.functional.smooth_l1_loss(
        #     nodal_solns, comparison_solns, reduction="mean", beta=0.1
        # )

        return mse_loss
        # return smooth_l1_loss

    def solve_multifield(
        self,
        z,
        comparison_solns=None,
        dir_bcs=[],
        neu_bcs=[],
        parameters_initial=None,
        num_iters=None,
        tol=None,
    ):
        if num_iters is None:
            num_iters = self.num_iters
        if tol is None:
            tol = self.tol

        batch_size = z.shape[0]

        if comparison_solns is None:
            self.ignore_comparison = True
        else:
            self.ignore_comparison = False

        # Use Dirichlet BCs if provided, otherwise use default_dir_bcs (if available)
        # Note we are using an empty list to signify no BCs, since PyTorch doesn't like Nones in dataloaders
        if isinstance(dir_bcs, list) and self.default_dir_bcs is not None:
            dir_bcs = self.default_dir_bcs.expand(
                batch_size, *self.default_dir_bcs.shape
            )
        elif not isinstance(dir_bcs, list):
            assert dir_bcs.shape == (
                batch_size,
                self.actual_Npou - self.Npou,
                self.num_fields,
            ), "Invalid Dirichlet BCs shape"

        W = self.W_model(z)

        if self.source_model:
            source_psi = self.source_model(z)
        elif hasattr(self, "source_terms"):
            source_psi = W @ self.source_terms
        else:
            source_psi = torch.zeros(batch_size, device=self.device)

        K_psi = W @ self.K @ W.transpose(1, 2)
        M_psi = W @ self.M @ W.transpose(1, 2)

        M1_psi = self.compute_M1(W)

        if self.G is not None:
            oriented_areas = self.compute_oriented_areas(W)
        else:
            oriented_areas = torch.zeros(batch_size, device=self.device)

        if self.projection_matrix is not None:
            projected_WT = (W @ self.projection_matrix).transpose(1, 2)
        else:
            projected_WT = W.transpose(1, 2)

        # This pattern is repeated frequently. Because all the fields are expressed using the same set of POUs,
        # we can use W @ "vector", where "vector" is indexed like [batch index, node index, field index];
        # this applies the W matrix to each field's coefficients separately and collects these products
        # into the columns of the result---this is just how matrix multiplication works. The result is then
        # (batch index, POU index, field index), which we then transpose to (batch index, field index, POU index)
        # and flatten in order to get the correct shape for adding to the right-hand side of the equation.
        if len(neu_bcs) == 0:
            neu_bcs_psi = torch.zeros(
                batch_size, self.num_fields * self.actual_Npou
            ).to(self.device)
        else:
            neu_bcs_psi = (W @ neu_bcs).transpose(2, 1).reshape(batch_size, -1)

        extra_H_args = self._extra_H_args(W, z)

        if parameters_initial is None:
            parameters = torch.randn(
                batch_size, self.num_fields * self.actual_Npou, device=self.device
            )
            parameters = parameters.clamp(-10.0, 10.0)
        else:
            parameters = parameters_initial.clone().to(self.device)

        # psi_hat is a single vector that contains the coefficient for each field and each POU, *in that order*;
        # e.g., let's say there are two fields and three POUs, then psi_hat looks like this:
        # [psi-hat field 1, POU 1;
        #  psi-hat field 1, POU 2;
        #  psi-hat field 1, POU 3;
        #  psi-hat field 2, POU 1;
        #  psi-hat field 2, POU 2;
        #  psi-hat field 2, POU 3]
        # This convention is necessary for the nonlinear equation we solve, because we apply
        # the diffusion operator independently to each field (so "K" is a block diagonal matrix) but
        # allow the fields to interact through the learned flux operator.
        # If multi-field data is indexed like [batch index, POU index, field index], then in order to match the above
        # specification, we must swap the last two dimensions, *then* flatten.
        psi_hat = parameters.clone()
        if not isinstance(dir_bcs, list):
            psi_hat[:, self.psi_boundary_keys] = dir_bcs.transpose(2, 1).reshape(
                batch_size, -1
            )

        eta = torch.ones(batch_size, device=self.device)
        with torch.no_grad():
            # forward solve
            for itrs in range(num_iters):
                J, H = torch.vmap(
                    torch.func.jacrev(self.H, has_aux=True),
                    randomness="different",
                )(
                    psi_hat,
                    z,
                    oriented_areas,
                    K_psi,
                    M_psi,
                    M1_psi,
                    source_psi,
                    neu_bcs_psi,
                    dir_bcs,
                    *extra_H_args,
                )
                H_error = H.square().mean(dim=-1).sqrt()
                if H_error.max() < tol:
                    break
                if itrs > 0:
                    improved = (
                        H.square().mean(dim=-1).sqrt()
                        < old_H.square().mean(dim=-1).sqrt()
                    )
                    # On improvement, ramp the step length back up gradually
                    # (capped at 1) rather than snapping to the full Newton
                    # step, which otherwise causes big-step/bad-step
                    # oscillations and loss spikes. On stagnation, halve.
                    eta = torch.where(
                        improved,
                        1.0,
                        # torch.clamp(2.0 * eta, max=1.0),
                        0.5 * eta,
                    )
                    psi_hat = torch.where(improved.unsqueeze(-1), psi_hat, old_psi_hat)
                delta_psi_hat = -torch.linalg.solve(J, H)
                old_psi_hat = psi_hat.clone()
                if itrs == 0:
                    old_H = H.clone()
                else:
                    old_H = torch.where(improved.unsqueeze(-1), H, old_H)
                psi_hat = psi_hat + eta.unsqueeze(-1) * delta_psi_hat
            if not self.ignore_comparison:
                loss_partials = torch.vmap(torch.func.jacrev(self.loss))(
                    psi_hat, projected_WT, comparison_solns
                )
                lhs = torch.where(
                    ~self.overwrite_mask.T,
                    J.transpose(2, 1),
                    torch.eye(self.num_fields * self.actual_Npou, device=self.device),
                )
                lambdas = -torch.linalg.solve(lhs, loss_partials)

        if self.ignore_comparison:
            nodal_solns = projected_WT @ psi_hat.reshape(
                batch_size, self.num_fields, -1
            ).transpose(2, 1)
            return nodal_solns, psi_hat, W, itrs, H_error

        _, H = torch.vmap(
            self.H,
            randomness="different",
        )(
            psi_hat,
            z,
            oriented_areas,
            K_psi,
            M_psi,
            M1_psi,
            source_psi,
            neu_bcs_psi,
            dir_bcs,
            *extra_H_args,
        )
        loss = torch.vmap(self.loss)(
            psi_hat, projected_WT, comparison_solns
        ) + torch.linalg.vecdot(
            lambdas[:, ~self.psi_boundary_mask], H[:, ~self.psi_boundary_mask]
        )
        # zero out the loss for elements of the batch which did not converge
        loss = [l for l, h in zip(loss, H_error) if h < tol]
        loss = (
            torch.stack(loss).mean()
            if len(loss) > 0
            else torch.tensor(0.0, device=self.device, requires_grad=True)
        )

        with torch.no_grad():
            nodal_solns = projected_WT @ psi_hat.reshape(
                batch_size, self.num_fields, -1
            ).transpose(2, 1)
            mse_loss = torch.nn.functional.mse_loss(nodal_solns, comparison_solns)
        return loss, mse_loss, nodal_solns, psi_hat, W, itrs, lambdas, H

    def state_dict(self):
        state = {
            "W_model": self.W_model.state_dict(),
            "K": self.K,
            "M": self.M,
            "G": self.G,
            "Npou": self.Npou,
            "actual_Npou": self.actual_Npou,
            "psi_boundary_keys": self.psi_boundary_keys,
            "psi_boundary_mask": self.psi_boundary_mask,
            "overwrite_mask": self.overwrite_mask,
            "delta0": self.delta0,
            "default_dir_bcs": self.default_dir_bcs,
            "num_iters": self.num_iters,
            "tol": self.tol,
        }

        if self.flux_model is not None:
            state["flux_model"] = self.flux_model.state_dict()

        if self.source_model is not None:
            state["source_model"] = self.source_model.state_dict()

        return state

    def load_state_dict(self, state_dict):
        self.W_model.load_state_dict(state_dict["W_model"])
        self.K = state_dict["K"].to(self.device)
        self.M = state_dict["M"].to(self.device)
        self.G = state_dict["G"]
        self.G = [g.to(self.device) for g in self.G] if self.G is not None else None
        self.Npou = state_dict["Npou"]
        self.actual_Npou = state_dict["actual_Npou"]
        self.psi_boundary_keys = state_dict["psi_boundary_keys"].to(self.device)
        self.psi_boundary_mask = state_dict["psi_boundary_mask"].to(self.device)
        self.overwrite_mask = state_dict["overwrite_mask"].to(self.device)
        self.delta0 = state_dict["delta0"].to(self.device)
        self.default_dir_bcs = state_dict["default_dir_bcs"].to(self.device)
        self.num_iters = state_dict["num_iters"]
        self.tol = state_dict["tol"]

        if "flux_model" in state_dict and self.flux_model is not None:
            self.flux_model.load_state_dict(state_dict["flux_model"])

        if "source_model" in state_dict and self.source_model is not None:
            self.source_model.load_state_dict(state_dict["source_model"])

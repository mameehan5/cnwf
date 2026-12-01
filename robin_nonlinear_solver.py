"""Robin-boundary extension of the H(grad) Whitney-form NonlinearSolver.

``RobinNonlinearSolver`` keeps the left endpoint as a strong Dirichlet POU row
and turns a named "Robin" POU row into a natural (flux) condition:

    F(x_R) = Bi * (u(x_R) - u_R),       u_R = robin_reference_value.

In the coarse H(grad) residual the physical row for the Robin boundary POU is

    [K_psi @ psi + delta0.T M1_psi @ flux]_robin ,

which discretely represents the outgoing total flux through that boundary.
Setting it equal to the Robin law gives the retained-plus-rank-one row

    [K_psi @ psi + delta0.T M1_psi @ flux]_robin - Bi * (psi_hat_robin - u_R) = 0.

This mirrors the H(div) ``RobinMixedROM``: the Dirichlet end is imposed by
replacement, while the Robin end adds a rank-one boundary term weighted by the
Biot number.  ``Bi`` is read from a configurable column of the parameter row
``z`` (default column 1), so the solver never needs to know the physical
meaning of any parameter.
"""

import torch

from nonlinear_solver import NonlinearSolver


class RobinNonlinearSolver(NonlinearSolver):
    def __init__(
        self,
        *args,
        dirichlet_groups=(1,),
        robin_groups=(2,),
        robin_param_index=1,
        robin_reference_value=0.0,
        robin_weight_fn=None,
        **kwargs,
    ):
        """
        Parameters
        ----------
        dirichlet_groups : iterable[int]
            Boundary-group ids (1-based, matching ``process_boundary_groups``)
            imposed strongly by replacement, as in the base solver.
        robin_groups : iterable[int]
            Boundary-group ids carrying the Robin law.  Their appended POU rows
            keep their physical residual and receive the rank-one Robin term.
        robin_param_index : int
            Column of the parameter row ``z`` holding the Biot number ``Bi``.
        robin_reference_value : float
            The far-field value ``u_R`` in ``F = Bi (u - u_R)``.
        robin_weight_fn : callable or None
            Maps a parameter batch ``z`` of shape ``(batch, p)`` to a weight of
            shape ``(batch,)`` that multiplies ``(u - u_R)``.  Defaults to
            ``z[:, robin_param_index]`` (i.e. the weight is ``Bi`` itself).
        """
        self._dirichlet_groups = tuple(int(g) for g in dirichlet_groups)
        self._robin_groups = tuple(int(g) for g in robin_groups)
        self.robin_param_index = int(robin_param_index)
        self.robin_reference_value = float(robin_reference_value)
        self.robin_weight_fn = robin_weight_fn
        super().__init__(*args, **kwargs)

    def setup_bc_masks(self):
        # Boundary POU rows are appended after the Npou interior rows, one per
        # boundary group, in ascending group-id order: group g occupies row
        # Npou + (g - 1).
        self.robin_group_rows = torch.tensor(
            [self.Npou + (g - 1) for g in self._robin_groups],
            dtype=torch.long,
            device=self.device,
        )
        self.dirichlet_group_rows = torch.tensor(
            [self.Npou + (g - 1) for g in self._dirichlet_groups],
            dtype=torch.long,
            device=self.device,
        )

        # Strong (replacement) rows are only the Dirichlet boundary POUs.
        dir_mask = torch.zeros(
            self.actual_Npou, dtype=torch.bool, device=self.device
        )
        dir_mask[self.dirichlet_group_rows] = True

        robin_mask = torch.zeros(
            self.actual_Npou, dtype=torch.bool, device=self.device
        )
        robin_mask[self.robin_group_rows] = True

        # All appended boundary rows (Dirichlet + Robin). We keep these as the
        # base class's "psi_boundary_*" set so that (a) the base solver seeds
        # psi_hat for every appended boundary POU, (b) the dir_bcs shape
        # assertion in solve_multifield passes unchanged, and (c) the adjoint
        # excludes all boundary rows from the loss-multiplier dot product.
        all_boundary_mask = dir_mask | robin_mask

        # Repeat across fields.
        self.psi_dirichlet_mask = dir_mask.repeat(self.num_fields)
        self.psi_robin_mask = robin_mask.repeat(self.num_fields)
        self.psi_boundary_mask = all_boundary_mask.repeat(self.num_fields)
        self.psi_boundary_keys = self.psi_boundary_mask.nonzero().reshape(-1)

        # Keys within the full (field-repeated) state.
        self.dirichlet_keys = self.psi_dirichlet_mask.nonzero().reshape(-1)
        self.robin_keys = self.psi_robin_mask.nonzero().reshape(-1)

        # overwrite_mask performs strong row replacement in H, but only the
        # Dirichlet rows are replaced; the Robin rows keep their physical
        # equation plus the rank-one Robin term.
        self.overwrite_mask = torch.zeros(
            self.num_fields * self.actual_Npou,
            self.num_fields * self.actual_Npou,
            dtype=torch.bool,
            device=self.device,
        )
        self.overwrite_mask[self.dirichlet_keys, :] = True

        # Position of each Dirichlet key inside the ordered list of all
        # appended boundary keys, so we can pull the right columns out of the
        # full-size dir_bcs that the base solver assembles.
        all_keys_list = self.psi_boundary_keys.tolist()
        self.dirichlet_within_boundary = torch.tensor(
            [all_keys_list.index(int(k)) for k in self.dirichlet_keys],
            dtype=torch.long,
            device=self.device,
        )

    def _robin_weight(self, z):
        if self.robin_weight_fn is not None:
            return self.robin_weight_fn(z)
        return z[..., self.robin_param_index]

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

        # --- Robin term -------------------------------------------------------
        # Standard weak form for u' - eps u'' = 0 tested with psi_i gives the
        # boundary contribution -eps u'(1) psi_i(1) at the outflow end. With the
        # total flux F = u - eps u', this natural term is
        #     -eps u'(1) = F(1) - u(1).
        # Imposing the Robin law F(1) = Bi (u(1) - u_R) turns the retained
        # physical residual row for the Robin POU into
        #     (K_psi u + delta0^T M1 flux)_robin + Bi (u(1) - u_R) - u(1) = 0,
        # where u(1) = psi_hat_robin because the boundary POU indicator traces
        # to 1 at the Robin end. The -u(1) piece is the advective boundary
        # contribution from integrating u' psi by parts and must not be dropped.
        weight = self._robin_weight(z)  # scalar (unbatched) or (batch,) under vmap
        u_robin = psi_hat[self.robin_keys]
        robin_values = weight * (u_robin - self.robin_reference_value) - u_robin
        robin_add = torch.zeros_like(lhs).index_add(
            -1, self.robin_keys, robin_values
        )
        lhs = lhs + robin_add

        # --- Strong Dirichlet rows (replacement) ------------------------------
        # Zero only the Dirichlet rows' physical residual (NOT the Robin rows,
        # whose equation we keep), then write psi_hat - u_D there.
        lhs = torch.where(
            self.psi_dirichlet_mask,
            torch.zeros_like(lhs),
            lhs,
        )

        lhs = lhs + (
            torch.where(
                self.overwrite_mask,
                torch.eye(self.num_fields * self.actual_Npou, device=self.device),
                0.0,
            )
            @ psi_hat
        )

        # dir_bcs holds a value for every appended boundary POU (Dirichlet and
        # Robin). Only the Dirichlet entries are used as strong data.
        dir_bcs_flat = dir_bcs.T.reshape(-1)
        rhs = torch.zeros_like(psi_hat)
        rhs[self.dirichlet_keys] = dir_bcs_flat[self.dirichlet_within_boundary]

        lhs = lhs - rhs

        return lhs, lhs
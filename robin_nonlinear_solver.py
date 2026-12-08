"""Robin-boundary extension of the H(grad) Whitney-form NonlinearSolver.

``RobinNonlinearSolver`` keeps the left endpoint as a strong Dirichlet POU row
and treats the Robin endpoint as a *natural* boundary: there is NO appended
boundary POU at the Robin end and NO lift.  The interior partition-of-unity
functions extend all the way to the Robin node, so the boundary value

    u(x_R) = sum_i u_hat_i * psi_i(x_R)

is free and reconstructed from all contributing POUs (exactly as for a natural /
Neumann outflow).  The Robin law

    F(x_R) = Bi * (u(x_R) - u_R),       u_R = robin_reference_value,

is imposed weakly.  Testing the strong form ``u' - eps u'' = 0`` with ``psi_i``
and integrating by parts yields the natural boundary contribution at the
outflow end

    -eps u'(x_R) psi_i(x_R) = (F(x_R) - u(x_R)) psi_i(x_R).

Substituting the Robin law gives, for every POU ``i`` with support at x_R,

    (Bi (u(x_R) - u_R) - u(x_R)) * psi_i(x_R),

which is added to the physical residual row of POU ``i``.  The trace
``psi_i(x_R) = W[i, node_R]`` distributes the boundary term across all POUs
rather than dumping it onto a single orphan DOF.

The Dirichlet end is still imposed by strong replacement.  ``Bi`` is read from a
configurable column of the parameter row ``z`` (default column 1), so the solver
never needs to know the physical meaning of any parameter.

Formulation note: under this (natural) construction the Robin end must NOT be
passed to ``W_model`` as a lifted boundary group.  Only the Dirichlet node(s)
should appear in ``boundary_groups``; the Robin node is supplied here directly
via ``robin_node_indices``.
"""

import torch

from nonlinear_solver import NonlinearSolver


class RobinNonlinearSolver(NonlinearSolver):
    def __init__(
        self,
        *args,
        dirichlet_groups=(1,),
        robin_node_indices=(-1,),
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
            imposed strongly by replacement, as in the base solver.  Only the
            Dirichlet end is lifted; the Robin end is natural.
        robin_node_indices : iterable[int]
            Fine-mesh node index/indices at which the Robin law is imposed
            (e.g. ``(-1,)`` for the last node, x=1).  These nodes must NOT be
            lifted boundary nodes in ``W_model`` -- the interior POUs must have
            support there so ``u(x_R)`` is free.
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
        self._robin_node_indices = tuple(int(n) for n in robin_node_indices)
        self.robin_param_index = int(robin_param_index)
        self.robin_reference_value = float(robin_reference_value)
        self.robin_weight_fn = robin_weight_fn
        super().__init__(*args, **kwargs)

    def setup_bc_masks(self):
        # Only Dirichlet ends are lifted. Their boundary POU rows are appended
        # after the Npou interior rows, one per Dirichlet group, in ascending
        # group-id order: group g occupies row Npou + (g - 1). There is NO
        # appended Robin POU -- the Robin end is natural.
        self.dirichlet_group_rows = torch.tensor(
            [self.Npou + (g - 1) for g in self._dirichlet_groups],
            dtype=torch.long,
            device=self.device,
        )

        dir_mask = torch.zeros(
            self.actual_Npou, dtype=torch.bool, device=self.device
        )
        dir_mask[self.dirichlet_group_rows] = True

        # The base class's "psi_boundary_*" set is exactly the Dirichlet rows:
        # these are the rows the base solver seeds from dir_bcs, replaces
        # strongly, and excludes from the adjoint loss-multiplier dot product.
        self.psi_dirichlet_mask = dir_mask.repeat(self.num_fields)
        self.psi_boundary_mask = self.psi_dirichlet_mask.clone()
        self.psi_boundary_keys = self.psi_boundary_mask.nonzero().reshape(-1)
        self.dirichlet_keys = self.psi_dirichlet_mask.nonzero().reshape(-1)

        # overwrite_mask performs strong row replacement in H for Dirichlet
        # rows only.
        self.overwrite_mask = torch.zeros(
            self.num_fields * self.actual_Npou,
            self.num_fields * self.actual_Npou,
            dtype=torch.bool,
            device=self.device,
        )
        self.overwrite_mask[self.dirichlet_keys, :] = True

        # Dirichlet keys map 1:1 to the appended boundary rows, in order.
        self.dirichlet_within_boundary = torch.arange(
            len(self.dirichlet_keys), dtype=torch.long, device=self.device
        )

        # Resolve Robin node indices (allow negative indexing) against the fine
        # mesh node count inferred from W_model.
        num_nodes = self.W_model.num_nodes
        self.robin_node_indices = torch.tensor(
            [n % num_nodes for n in self._robin_node_indices],
            dtype=torch.long,
            device=self.device,
        )

    def _extra_H_args(self, W, z):
        # Per-sample POU traces at the Robin node(s): psi_i(x_R) = W[:, i, R].
        # Shape (batch, n_robin_nodes, actual_Npou). Threaded into H so the
        # Robin natural term can be distributed across all POUs by their trace.
        traces = W[:, :, self.robin_node_indices].transpose(1, 2)
        return (traces,)

    def robin_boundary_value(self, z, parameters_initial=None):
        """Diagnostic: the reconstructed Robin boundary value(s)
        u(x_R) = sum_i u_hat_i psi_i(x_R) at convergence.

        Returns
        -------
        u_robin : (batch, n_robin_nodes) reconstructed u(x_R)
        """
        J, H, H_error, psi_hat = self.jacobian_at_solution(
            z, parameters_initial=parameters_initial
        )
        batch_size = z.shape[0]
        with torch.no_grad():
            W = self.W_model(z)
            # psi_hat is (batch, num_fields * actual_Npou); for a single field
            # this is just the coarse coefficients. Reconstruct the trace.
            coeffs = psi_hat.reshape(batch_size, self.num_fields, -1)
            traces = W[:, :, self.robin_node_indices]  # (batch, Npou, n_robin)
            # u(x_R) per field: sum_i coeffs[:,f,i] * traces[:,i,R]
            u_robin = torch.einsum("bfi,bir->bfr", coeffs, traces)
            # collapse field dim for the common single-field case
            u_robin = u_robin.reshape(batch_size, -1)
        return u_robin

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
        traces,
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

        # --- Robin natural term -----------------------------------------------
        # Testing u' - eps u'' = 0 with psi_i and integrating by parts gives the
        # natural boundary contribution at the outflow end
        #     -eps u'(x_R) psi_i(x_R) = (F(x_R) - u(x_R)) psi_i(x_R).
        # Substituting the Robin law F(x_R) = Bi (u(x_R) - u_R):
        #     (Bi (u(x_R) - u_R) - u(x_R)) psi_i(x_R).
        # Here u(x_R) = sum_j u_hat_j psi_j(x_R) is reconstructed from ALL POUs
        # (no orphan boundary DOF), and the term is distributed to row i by its
        # trace psi_i(x_R) = traces[r, i].
        #
        # Under vmap this runs per-sample: psi_hat is (n,), traces is
        # (n_robin_nodes, actual_Npou). For a single field u_hat == psi_hat.
        weight = self._robin_weight(z)  # scalar under vmap
        if self.num_fields == 1:
            u_hat = psi_hat  # (actual_Npou,)
        else:
            u_hat = psi_hat.reshape(self.num_fields, -1)  # (num_fields, Npou)
        # u(x_R) at each Robin node: (n_robin_nodes,) [single field] or
        # (num_fields, n_robin_nodes).
        if self.num_fields == 1:
            u_at_robin = traces @ u_hat  # (n_robin_nodes,)
            scalar = (
                weight * (u_at_robin - self.robin_reference_value) - u_at_robin
            )  # (n_robin_nodes,)
            # Distribute to each POU row by its trace and sum over Robin nodes.
            robin_add = scalar @ traces  # (actual_Npou,)
        else:
            u_at_robin = torch.einsum("ri,fi->fr", traces, u_hat)
            scalar = (
                weight * (u_at_robin - self.robin_reference_value) - u_at_robin
            )  # (num_fields, n_robin_nodes)
            robin_add = torch.einsum("fr,ri->fi", scalar, traces).reshape(-1)
        lhs = lhs + robin_add

        # --- Strong Dirichlet rows (replacement) ------------------------------
        # Zero only the Dirichlet rows' physical residual, then write
        # psi_hat - u_D there. The Robin end has no replaced row.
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

        # dir_bcs holds a value for every appended (Dirichlet) boundary POU.
        dir_bcs_flat = dir_bcs.T.reshape(-1)
        rhs = torch.zeros_like(psi_hat)
        rhs[self.dirichlet_keys] = dir_bcs_flat[self.dirichlet_within_boundary]

        lhs = lhs - rhs

        return lhs, lhs
import numpy as np
import scipy
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


def process_boundary_groups(boundary_group_ids):
    boundary_groups = {}
    for group_id in range(1, boundary_group_ids.max().item() + 1):
        this_group_boundary_nodes = (
            (boundary_group_ids == group_id).nonzero().reshape(-1)
        )
        boundary_groups[group_id] = this_group_boundary_nodes
    return boundary_groups


class SupervisedSolnsDataset(Dataset):
    def __init__(self, solns, parameters, boundary_groups=None, neumann_bcs=None):
        if len(solns.shape) == 2:
            # for single scalar field solutions, append a dummy "field" diemnsion to the end
            solns = solns.reshape(solns.shape[0], -1, 1)
        self.solns = solns
        if len(parameters.shape) == 1:
            # same for the parameters---a scalar parameter is treated as a 1D parameter "vector"
            parameters = parameters.reshape(-1, 1)
        self.parameters = parameters
        self.dirichlet_bcs = self._process_dirichlet_bcs(boundary_groups)
        if neumann_bcs is not None:
            assert solns.shape == neumann_bcs.shape
            if len(neumann_bcs.shape) == 2:
                neumann_bcs = neumann_bcs.reshape(neumann_bcs.shape[0], -1, 1)
        self.neumann_bcs = neumann_bcs

    def _process_dirichlet_bcs(self, boundary_groups):
        if boundary_groups is None or len(boundary_groups) == 0:
            return None
        bc_values = [
            self.solns[:, boundary_groups[i].to(self.solns.device), :]
            for i in range(1, len(boundary_groups) + 1)
        ]
        unique_bc_values = []
        for i in range(len(bc_values)):
            if bc_values[i].unique(dim=1).shape[1] != 1:
                raise ValueError(
                    f"Boundary group {i+1} has more than one unique value in training dataset: it has {bc_values[i].unique(dim=1).shape[1]}."
                )
            else:
                unique_bc_values.append(bc_values[i].unique(dim=1))
        unique_bc_values = torch.cat(unique_bc_values, dim=1)
        return unique_bc_values

    def __len__(self):
        return len(self.solns)

    def __getitem__(self, idx):
        if self.dirichlet_bcs is not None:
            dir_bcs = self.dirichlet_bcs[idx]
        else:
            dir_bcs = []
        if self.neumann_bcs is not None:
            neu_bcs = self.neumann_bcs[idx]
        else:
            neu_bcs = []
        return self.solns[idx], self.parameters[idx], dir_bcs, neu_bcs, idx

    def to(self, device):
        self.solns = self.solns.to(device)
        self.parameters = self.parameters.to(device)
        if self.dirichlet_bcs is not None:
            self.dirichlet_bcs = self.dirichlet_bcs.to(device)
        if self.neumann_bcs is not None:
            self.neumann_bcs = self.neumann_bcs.to(device)
        return self


def evaluate_basis_sparse(
    basis, weight_exponent=0.25, premultiply_weights=True, return_support_area=False
):
    """
    Evaluates basis functions and their gradients at quadrature points, storing results in sparse tensors.

    Args:
        basis: Basis object with interpolation capabilities and quadrature weights

    Returns:
        tuple: (phi_evaluated, grad_phi_evaluated) where phi_evaluated is a sparse tensor
              and grad_phi_evaluated is a list of sparse tensors
    """
    n_basis = basis.N
    global_quadrature_weights = basis.dx.reshape(-1)
    n_points = len(global_quadrature_weights)
    weights = global_quadrature_weights**weight_exponent

    # Get dimension
    x = np.zeros(n_basis)
    dim = basis.X.shape[0]

    # Lists to store indices and values for phi_evaluated
    phi_rows = []
    phi_cols = []
    phi_values = []

    # Lists of lists for grad_phi_evaluated (one per dimension)
    # Each inner list will store indices and values for that dimension
    grad_rows = [[] for _ in range(dim)]
    grad_cols = [[] for _ in range(dim)]
    grad_values = [[] for _ in range(dim)]

    support_area = np.zeros(n_basis)  # To store the support area of each basis function

    # Build up sparse matrices column by column
    for i in tqdm(range(n_basis)):
        x = np.zeros(n_basis)
        x[i] = 1.0
        interpolant = basis.interpolate(x)

        # Handle phi_evaluated
        if premultiply_weights:
            this_phi = interpolant.value.reshape(-1) * weights
        else:
            this_phi = interpolant.value.reshape(-1)
        nonzero_indices = np.nonzero(this_phi)[0]

        support_area[i] = (
            (interpolant.value.reshape(-1) > 0) * global_quadrature_weights
        ).sum()

        if len(nonzero_indices) > 0:
            phi_rows.extend([i] * len(nonzero_indices))
            phi_cols.extend(nonzero_indices)
            phi_values.extend(this_phi[nonzero_indices])

        # Handle grad_phi_evaluated
        if premultiply_weights:
            this_grad = interpolant.grad.reshape(dim, -1) * weights
        else:
            this_grad = interpolant.grad.reshape(dim, -1)

        for d in range(dim):
            nonzero_indices = np.nonzero(this_grad[d])[0]
            if len(nonzero_indices) > 0:
                grad_rows[d].extend([i] * len(nonzero_indices))
                grad_cols[d].extend(nonzero_indices)
                grad_values[d].extend(this_grad[d][nonzero_indices])

    # Create sparse tensor for phi_evaluated
    indices = torch.tensor([phi_rows, phi_cols], dtype=torch.long)
    values = torch.tensor(phi_values)
    phi_evaluated_sparse = torch.sparse_coo_tensor(
        indices, values, size=(n_basis, n_points)
    ).coalesce()

    # Create list of sparse tensors for grad_phi_evaluated
    grad_phi_evaluated_sparse = []
    for d in range(dim):
        indices = torch.tensor([grad_rows[d], grad_cols[d]], dtype=torch.long)
        values = torch.tensor(grad_values[d])
        grad_sparse = torch.sparse_coo_tensor(
            indices, values, size=(n_basis, n_points)
        ).coalesce()
        grad_phi_evaluated_sparse.append(grad_sparse)

    # Create support_area tensor
    support_area = torch.tensor(support_area, dtype=torch.float64)

    if premultiply_weights:
        if not return_support_area:
            return (
                phi_evaluated_sparse,
                grad_phi_evaluated_sparse,
            )
        else:
            return (
                phi_evaluated_sparse,
                grad_phi_evaluated_sparse,
                support_area,
            )
    else:
        if not return_support_area:
            return (
                phi_evaluated_sparse,
                grad_phi_evaluated_sparse,
                global_quadrature_weights,
            )
        else:
            return (
                phi_evaluated_sparse,
                grad_phi_evaluated_sparse,
                global_quadrature_weights,
                support_area,
            )


def analytic_sod_soln(eval_points, Ul, Ur, gamma):
    rhol, jl, El = Ul
    rhor, jr, Er = Ur

    ul = jl / rhol
    ur = jr / rhor
    pl = (gamma - 1.0) * (El - 0.5 * rhol * ul**2)
    pr = (gamma - 1.0) * (Er - 0.5 * rhor * ur**2)

    cl = np.sqrt(gamma * pl / rhol)
    cr = np.sqrt(gamma * pr / rhor)

    def phil(p):
        if p <= pl:
            u = ul + 2 * cl / (gamma - 1) * (
                1.0 - (p / pl) ** ((gamma - 1) / (2 * gamma))
            )
        else:
            u = ul + (
                2
                * cl
                / np.sqrt(2 * gamma * (gamma - 1))
                * (1.0 - p / pl)
                / np.sqrt(1 + p / pl * (gamma + 1) / (gamma - 1))
            )
        return u

    def phir(p):
        if p <= pr:
            u = ur - 2 * cr / (gamma - 1) * (
                1.0 - (p / pr) ** ((gamma - 1) / (2 * gamma))
            )
        else:
            u = ur - (
                2
                * cr
                / np.sqrt(2 * gamma * (gamma - 1))
                * (1.0 - p / pr)
                / np.sqrt(1 + p / pr * (gamma + 1) / (gamma - 1))
            )
        return u

    def phi(p):
        return phir(p) - phil(p)

    ps = scipy.optimize.root_scalar(phi, x0=pr, x1=pl).root
    us = phil(ps)
    rhosr = (
        (1 + (gamma + 1) / (gamma - 1) * ps / pr)
        / (ps / pr + (gamma + 1) / (gamma - 1))
        * rhor
    )
    rhosl = (ps / pl) ** (1.0 / gamma) * rhol

    s = (rhosr * us - rhor * ur) / (rhosr - rhor)

    csl = np.sqrt(gamma * ps / rhosl)
    laml = ul - cl
    lamsl = us - csl

    xtr = torch.reshape(eval_points, (-1, 2))

    u = torch.zeros(xtr.shape[0], 3)

    for i, xti in enumerate(xtr):
        if xti[0] < 1e-12:
            if xti[1] < 0:
                rho = rhol
                v = ul
                p = pl
            else:
                rho = rhor
                v = ur
                p = pr
        else:
            xi = xti[1] / xti[0]
            if xi <= laml:
                rho = rhol
                v = ul
                p = pl
            elif xi > laml and xi <= lamsl:
                v = ((gamma - 1) * ul + 2 * (cl + xi)) / (gamma + 1)
                rho = (rhol**gamma * (v - xi) ** 2 / (gamma * pl)) ** (
                    1.0 / (gamma - 1)
                )
                p = (pl / rhol**gamma) * rho**gamma
            elif xi > lamsl and xi <= us:
                rho = rhosl
                v = us
                p = ps
            elif xi > us and xi <= s:
                rho = rhosr
                v = us
                p = ps
            else:
                rho = rhor
                v = ur
                p = pr

        u[i, 0] = rho
        u[i, 1] = rho * v
        u[i, 2] = p / (gamma - 1) + 0.5 * rho * v**2

    u = u.reshape(eval_points.shape[:-1] + (3,))

    return u


def conducting_sphere_potential_analytic_soln(x_charge, y_charge, x, y, q=1, R=1):
    # Calculate the distance of the real charge from the center
    r_prime = np.sqrt(x_charge**2 + y_charge**2)

    # Calculate the distance of the image charge from the center
    r_image = R**2 / r_prime

    # Calculate the coordinates of the image charge
    x_image = (R**2 / r_prime**2) * x_charge
    y_image = (R**2 / r_prime**2) * y_charge

    # Calculate the distance from the observation point (x, y) to the real charge
    r = np.sqrt((x - x_charge) ** 2 + (y - y_charge) ** 2)

    # Calculate the distance from the observation point (x, y) to the image charge
    r_i = np.sqrt((x - x_image) ** 2 + (y - y_image) ** 2)

    # Calculate the magnitude of the image charge
    q_image = -q * (R / r_prime)

    # Calculate the potential using the corrected method of images formula
    # Φ(r) = (1/4πε₀) [q/|r - r'| + q'/|r - r_i|]
    # We omit the constant factor (1/4πε₀) for simplicity
    return q / r + q_image / r_i

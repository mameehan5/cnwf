"""Utilities for interfacing with Scikit-FEM

These functions provide definitions for bilinear forms
and simple basis assembly functions for 1D lines, 2D
triangles, and 3D tetrahedrons. Run an example by
calling main(), which solves the 2D poisson on an auto-
generated mesh and displays the solution.

Within scikit fem we use numpy / scipy sparse. Before
saving all arrays are converted to torch tensors.

Simplest use case:

"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.animation import ArtistAnimation
from matplotlib import ticker
import scipy.sparse as sp
import torch

import skfem as fem
from skfem.helpers import dot, grad
import skfem.visuals.matplotlib as femplot
import utils as utils


def mesh_and_element_from_dim(dim):
    """Return tuple of appropriate mesh and element for a given dimension"""
    mesh_element_dict = {
        1: (fem.MeshLine, fem.ElementLineP1),
        2: (fem.MeshTri, fem.ElementTriP1),
        3: (fem.MeshTet, fem.ElementTetP1),
    }
    return mesh_element_dict[dim]


@fem.BilinearForm
def stiffness_form(phi_i, phi_j, _):
    """Bilinear form for assembling stiffness matrix"""
    return dot(grad(phi_i), grad(phi_j))


@fem.BilinearForm
def mass_form(phi_i, phi_j, _):
    """Bilinear form for assembling mass matrix"""
    return phi_i * phi_j


def get_partial_gradient_bilinear_form(dim_index):
    """Returns a 'mixed' bilinear form with the partial on the specified spatial dimension"""

    @fem.BilinearForm
    def mixed_bilinear_form(phi_i, phi_j, _):
        return phi_i * grad(phi_j)[dim_index]

    return mixed_bilinear_form


def construct_basis(points, elements, quad_order=2):
    """Construct a basis from points and elements"""
    dim = elements.shape[1]
    mesh_class, element_class = mesh_and_element_from_dim(dim)

    mesh = mesh_class(points, elements)
    element = element_class()

    # precompute global basis at quadrature points
    basis = fem.Basis(mesh, element, intorder=quad_order)
    return basis


def assemble(basis):
    """Assemble mass and stiffness matrices from a basis"""
    k_mat = stiffness_form.assemble(basis)
    m_mat = mass_form.assemble(basis)
    return k_mat, m_mat


def assemble_mixed_matrices(basis):
    """Use the partial gradient mixed forms to assemble the mixed matrices

    Compute the phi_i * grad_k phi_j for k in {problem dimension} and return
    as a list of sparse scipy matrices

    Args:
        basis

    Returns:
        A list of sparse scipy matrices
    """
    dim = basis.mesh.p.shape[0]
    g_mat_list = []  # list of sparse scipy arrays
    for i in range(dim):
        bilinear_form = get_partial_gradient_bilinear_form(i)
        g_mat_dim = bilinear_form.assemble(basis)
        g_mat_list.append(g_mat_dim)
    return g_mat_list


def find_boundary_nodes(basis):
    """Return a list of boundary nodes from a basis"""
    return basis.get_dofs().all(["u"])


def get_binary_boundary_list(basis):
    """Return list with 1 on boundary and 0 on interior nodes"""
    boundary_nodes = find_boundary_nodes(basis)
    n_nodes = basis.mesh.p.shape[1]
    binary_boundary_list = np.zeros(n_nodes)
    binary_boundary_list[boundary_nodes] = 1
    return binary_boundary_list


def dirichlet_bc(basis, k_mat, m_mat):
    """Apply Dirichlet BCs on K and M, not very general implementation"""
    boundary_nodes = find_boundary_nodes(basis)
    k_mat = k_mat.copy()
    m_mat = m_mat.copy()
    # on each boundary node, delete the row in both K and M
    # and place a 1 on the diagonal
    for node in boundary_nodes:
        k_mat[node, :] = 0
        k_mat[node, node] = 1
        m_mat[node, :] = 0
        m_mat[node, node] = 1

    return k_mat, m_mat


def describe_mesh(basis):
    """Return points and elements from a basis"""
    points = basis.mesh.p.T
    elements = basis.mesh.t.T
    return points, elements


def scipy_sparse_to_torch_sparse(scipy_sparse_matrix):
    """Converts a scipy sparse array to a torch sparse tensor"""
    # copied from Brooks
    # Convert to COO format
    coo = scipy_sparse_matrix.tocoo()

    # Get indices and values
    indices = torch.LongTensor([coo.row, coo.col])
    values = torch.DoubleTensor(coo.data)

    # Create PyTorch sparse tensor
    torch_sparse = torch.sparse_coo_tensor(
        indices, values, size=scipy_sparse_matrix.shape
    )

    return torch_sparse


def save_fine_scale_mesh_data(basis, filename):
    construct_fine_scale_mesh_data(basis, filename)


def construct_fine_scale_mesh_data(basis, filename=None):
    """construct a description of a fine mesh needed for training, optionally save"""
    k_mat, m_mat = assemble(basis)
    k_mat = scipy_sparse_to_torch_sparse(k_mat)
    m_mat = scipy_sparse_to_torch_sparse(m_mat)
    g_mat_list = assemble_mixed_matrices(basis)
    # need to make this a 3d sparse tensor but oh well
    g_mat_list = [scipy_sparse_to_torch_sparse(g_mat) for g_mat in g_mat_list]
    points, elements = describe_mesh(basis)
    points = torch.tensor(points)
    elements = torch.tensor(elements)
    node_is_boundary = torch.tensor(get_binary_boundary_list(basis))
    mesh_dict = {
        "node_positions": points,
        "element_nodes": elements,
        "node_is_boundary": node_is_boundary,
        "M": m_mat,
        "K": k_mat,
        "G": g_mat_list,
    }
    if filename is not None:
        torch.save(
            mesh_dict,
            filename,
        )
    return mesh_dict


def save_training_data(
    parameters, u_soln_dataset, filename="datasets/training_data.pt"
):
    """Save training data over a parameter sweep"""
    # sweep over the parameters; this would be like [N_examples, num_parameters]
    parameters = torch.tensor(parameters)
    # fine-scale solution for each parameter value, [N_examples, N_nodes]
    u_soln_dataset = torch.tensor(u_soln_dataset)
    torch.save(
        {
            "parameters": torch.tensor(parameters),
            "fine_scale_mesh_solns": u_soln_dataset,
        },
        filename,
    )


def read_basis(filename, dim):
    """Read in a basis from a filename, requires dimension specified"""
    mesh_class, element_class = mesh_and_element_from_dim(dim)

    mesh = mesh_class.load(filename)
    element = element_class()

    # precompute global basis at quadrature points
    basis = fem.Basis(mesh, element, intorder=2)
    return basis


def demo_basis(dim, refinements=3):
    """Use a generic refined mesh in the specified dimension"""
    mesh_class, element_class = mesh_and_element_from_dim(dim)

    mesh = mesh_class().refined(refinements)
    element = element_class()

    # precompute global basis at quadrature points
    basis = fem.Basis(mesh, element, intorder=2)
    return basis


def demo_mesh_shape(shape="l", refinements=2):
    """Make some fun shapes, L or cirlce"""
    if shape == "l":
        mesh = fem.MeshTri.init_lshaped().refined(refinements)
    elif shape == "circle":
        mesh = fem.MeshTri.init_circle().refined(refinements)
    else:
        # square mesh
        mesh = fem.MeshTri().refined(refinements)
    element = fem.ElementTriP1()
    basis = fem.Basis(mesh, element, intorder=2)
    return basis


def solution_mesh_plot(local_basis, sol, title="", show_mesh=True, filename=None):
    if show_mesh:
        axis = femplot.draw(local_basis.mesh)
        femplot.plot(
            local_basis, sol, ax=axis, colorbar=True, cmap="plasma", shading="gouraud"
        )
    else:
        femplot.plot(local_basis, sol, colorbar=True, cmap="plasma", shading="gouraud")
    plt.title(title)
    if filename is not None:
        plt.savefig(f"{filename}.png")
        plt.clf()


def solution_mesh_animation(
    basis, solutions, titles=None, show_mesh=True, filename=None
):
    mesh_field_animation(
        basis.mesh.p,
        basis.mesh.t,
        solutions,
        show_mesh=show_mesh,
        titles=titles,
        filename=filename,
    )


def mesh_field_animation(
    points,
    elements,
    solutions,
    titles=None,
    show_mesh=True,
    show_cbar=True,
    filename=None,
):
    mpl.use("Agg")

    solutions = utils.create_subsampled_list(solutions, 50)

    if titles is None:
        titles = range(0, 1 + len(solutions))

    triang = mpl.tri.Triangulation(points[0], points[1], elements.T)

    u_min = np.min(solutions)
    u_max = np.max(solutions)

    if not show_cbar:
        fig, ax = plt.subplots(figsize=(4, 4))
    else:
        fig, ax = plt.subplots(figsize=(5, 4))

    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

    if show_cbar:
        cmap = plt.get_cmap("plasma")
        norm = plt.Normalize(vmin=u_min, vmax=u_max)

        # Add colorbar axis and colorbar itself
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])  # Only needed for the colorbar
        cbar = fig.colorbar(sm, ax=ax)
        # cbar.set_label("Solution Value", rotation=270, labelpad=15)
        formatter = ticker.ScalarFormatter(useMathText=True)
        formatter.set_powerlimits(
            (-2, 2)
        )  # Apply scientific notation for values < 1e-2 or > 1e2
        cbar.ax.yaxis.set_major_formatter(formatter)

    frames = []
    for i, solution in enumerate(solutions):
        tripcolor = ax.tripcolor(
            triang,
            solution,
            cmap="plasma",
            vmin=u_min,
            vmax=u_max,
        )
        title = plt.text(
            0.5,
            1.01,
            titles[i],
            ha="center",
            va="bottom",
            transform=ax.transAxes,
        )
        if show_mesh:
            mesh_triplot = ax.triplot(triang, color="black", linewidth=0.5)
            frame_artists = [tripcolor, title, *mesh_triplot]
        else:
            frame_artists = [tripcolor, title]
        frames.append(frame_artists)

    # Create the artist animation
    animation = ArtistAnimation(fig, frames, interval=100, repeat=False)

    if filename is not None:
        animation.save(f"{filename}.gif", writer="ffmpeg")

    return animation


def nodal_plot(points, elements, nodal_vals, title="", filename=None):
    triang = mpl.tri.Triangulation(points[0], points[1], elements.T)

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

    ax.tripcolor(
        triang,
        nodal_vals,
        cmap="plasma",
    )
    fig.suptitle(title)
    if filename is not None:
        plt.savefig(f"{filename}.png")
        plt.clf()


def main():
    """Load a mesh and compute matrices"""
    # example simple usage, or just call construct_fine_mesh_data
    filename = "meshes/square_sample_mesh.msh"
    mesh_class, element_class = mesh_and_element_from_dim(dim=2)
    mesh = mesh_class().load(filename)
    basis = fem.Basis(mesh, element_class(), intorder=2)
    k_mat, m_mat = assemble(basis)
    gx_mat, gy_mat = assemble_mixed_matrices(basis)
    # maybe plot something ... oh well


if __name__ == "__main__":
    main()

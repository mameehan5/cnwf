import torch


def build_p1_boundary_flux_operator(mesh, device=None, dtype=None):
    if device is None:
        device = torch.device("cpu")
    if dtype is None:
        dtype = torch.get_default_dtype()

    points = torch.as_tensor(mesh.p.T, device=device, dtype=dtype)
    triangles = torch.as_tensor(mesh.t.T, device=device, dtype=torch.long)
    flux_operator = torch.zeros(points.shape[0], device=device, dtype=dtype)

    edge_to_triangle = {}
    for tri_index, tri in enumerate(triangles.tolist()):
        for local_i, local_j in ((0, 1), (1, 2), (2, 0)):
            node_i = tri[local_i]
            node_j = tri[local_j]
            key = tuple(sorted((node_i, node_j)))
            edge_to_triangle.setdefault(key, []).append((tri_index, node_i, node_j))

    for edge_entries in edge_to_triangle.values():
        if len(edge_entries) != 1:
            continue

        tri_index, node_i, node_j = edge_entries[0]
        tri_nodes = triangles[tri_index]
        tri_points = points[tri_nodes]
        edge_start = points[node_i]
        edge_end = points[node_j]
        tangent = edge_end - edge_start
        edge_length = torch.linalg.vector_norm(tangent)
        if edge_length == 0:
            continue

        normal = torch.stack((tangent[1], -tangent[0])) / edge_length
        midpoint = 0.5 * (edge_start + edge_end)
        if torch.dot(normal, midpoint) < 0:
            normal = -normal

        design = torch.cat(
            (
                torch.ones(3, 1, device=device, dtype=dtype),
                tri_points,
            ),
            dim=1,
        )
        # coeffs maps the three nodal values on this triangle to
        # (constant term, x-gradient, y-gradient).
        coeffs = torch.linalg.inv(design)
        grad_weights = normal @ coeffs[1:, :]
        flux_weights = -edge_length * grad_weights
        flux_operator[tri_nodes] += flux_weights

    return flux_operator


def p1_boundary_flux(values, flux_operator):
    if values.ndim == 1:
        return values @ flux_operator
    return values @ flux_operator


def p1_flux_balance(values, flux_operator, expected_outward_flux=1.0):
    outward_flux = p1_boundary_flux(values, flux_operator)
    residual = outward_flux - expected_outward_flux
    return {
        "outward_flux": outward_flux,
        "residual": residual,
        "rmse": residual.square().mean().sqrt(),
        "mean_abs": residual.abs().mean(),
        "max_abs": residual.abs().max(),
    }

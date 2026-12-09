from .domain import enclosing_box, exact_perturbation, project_endpoint


def _project_endpoint(exact, direction):
    # Kept for the documented module responsibility; delegates to the single
    # rounding implementation shared by both coordinate conventions.
    return project_endpoint(exact, direction)


def perturbation(center, radius, *, scales=None, domain=None):
    """Build the enclosing floating-point box for a scaled L-infinity ball."""
    exact = exact_perturbation(center, radius, scales=scales, domain=domain)
    return enclosing_box(exact)

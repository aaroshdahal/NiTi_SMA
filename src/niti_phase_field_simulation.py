#!/usr/bin/env python3
"""
NiTi Shape Memory Alloy Phase-Field Simulation using Finite Element Method

This code implements a FEM analogue of the phase-field model described in:
X. Xie et al., "Phase field modeling for cyclic phase transition of NiTi shape memory
alloy single crystal with super-elasticity", Computational Materials Science 143 (2018) 212–224.

Physical Model:
---------------
- 12 martensitic variant order parameters (phi_i) representing different transformation variants
- Landau free energy with gradient energy for phase-field evolution
- Defect field with cyclic evolution to capture degradation and hysteresis
- Small-strain cubic anisotropic elasticity with transformation eigenstrain: sum(phi_i * E0_i)
- Strain-controlled cyclic tension-unloading (triangle wave loading pattern)

Implementation Differences from Paper:
--------------------------------------
- Paper uses semi-implicit Fourier-spectral method with fully periodic boundary conditions
- This implementation: FEM with linear Lagrange elements (CG1) + standard Dirichlet BCs on top/bottom
- Constraint enforcement via pointwise clipping and renormalization

Author: [Your Name]
License: MIT
Date: 2026

Usage:
------
This script should be run from the project root directory:
    python src/niti_phase_field_simulation.py

Or with MPI for parallel execution:
    mpirun -n 4 python src/niti_phase_field_simulation.py
"""

import argparse
import os
import math
import numpy as np
from dolfinx import mesh, fem, io, geometry, default_real_type
from dolfinx.io import gmshio, XDMFFile
import dolfinx.fem.petsc
import numpy as np
from petsc4py.PETSc import ScalarType
from petsc4py import PETSc
from mpi4py import MPI
from petsc4py import PETSc
import sys

import ufl
from dolfinx import mesh, fem, io
from dolfinx.io import gmshio

# --------------------------
# Utilities
# --------------------------

def mpi_min(comm, val):
    """
    Compute global minimum across all MPI processes.

    Parameters
    ----------
    comm : MPI.Comm
        MPI communicator
    val : float
        Local value on this process

    Returns
    -------
    float
        Global minimum value across all processes
    """
    return comm.allreduce(val, op=MPI.MIN)

def mpi_max(comm, val):
    """
    Compute global maximum across all MPI processes.

    Parameters
    ----------
    comm : MPI.Comm
        MPI communicator
    val : float
        Local value on this process

    Returns
    -------
    float
        Global maximum value across all processes
    """
    return comm.allreduce(val, op=MPI.MAX)

def triangle_wave_strain(t, emax, strain_rate):
    """
    Generate triangular wave strain loading pattern for cyclic testing.

    Implements a symmetric loading-unloading cycle: strain ramps linearly from 0 to emax,
    then back down to 0. This mimics typical mechanical testing of shape memory alloys.

    Parameters
    ----------
    t : float
        Current simulation time (seconds)
    emax : float
        Maximum applied strain (dimensionless)
    strain_rate : float
        Loading/unloading rate (strain per second)

    Returns
    -------
    eps : float
        Current applied strain at time t
    T : float
        Period of one complete cycle = 2*emax/strain_rate
    inc : bool
        True if currently in loading phase (increasing strain), False if unloading
    """
    T = 2.0 * emax / strain_rate
    tau = t % T
    half = 0.5 * T
    if tau <= half:
        eps = strain_rate * tau
        inc = True
    else:
        eps = emax - strain_rate * (tau - half)
        inc = False
    return eps, T, inc

def build_cubic_sigma(C11, C12, C44, eps):
    """
    Construct stress tensor for cubic anisotropic linear elasticity.

    For materials with cubic crystal symmetry (like austenitic NiTi), the constitutive
    relation involves three independent elastic constants: C11, C12, and C44.

    Constitutive Relations:
    -----------------------
    Normal stresses:
        sigma_ii = C11*eps_ii + C12*sum_{j!=i} eps_jj
    Shear stresses:
        sigma_ij = 2*C44*eps_ij  (for i != j)

    Parameters
    ----------
    C11 : float
        Longitudinal elastic constant (Pa)
    C12 : float
        Cross-coupling elastic constant (Pa)
    C44 : float
        Shear elastic constant (Pa)
    eps : ufl.Tensor
        Small-strain tensor (symmetric 3x3), NOT engineering strain
        eps = sym(grad(u)) = 0.5*(grad(u) + grad(u)^T)

    Returns
    -------
    ufl.Tensor
        Cauchy stress tensor (3x3, symmetric)
    """
    e00 = eps[0, 0]
    e11 = eps[1, 1]
    e22 = eps[2, 2]

    s00 = C11 * e00 + C12 * (e11 + e22)
    s11 = C11 * e11 + C12 * (e00 + e22)
    s22 = C11 * e22 + C12 * (e00 + e11)

    s01 = 2.0 * C44 * eps[0, 1]
    s02 = 2.0 * C44 * eps[0, 2]
    s12 = 2.0 * C44 * eps[1, 2]

    return ufl.as_tensor([[s00, s01, s02],
                          [s01, s11, s12],
                          [s02, s12, s22]])

def clip_and_renormalize_phis(phi_list, lo=0.0, hi=1.0, sum_cap=1.0):
    """
    Enforce physical constraints on phase-field order parameters.

    Phase-field order parameters must satisfy:
    1. Individual bounds: 0 <= phi_i <= 1 (each variant fraction between 0 and 1)
    2. Sum constraint: sum_i(phi_i) <= 1 (total martensite fraction cannot exceed 100%)

    The paper enforces these constraints inherently through their spectral method.
    Here we use explicit pointwise enforcement via clipping and scaling.

    Algorithm:
    ----------
    1. Clip each phi_i to [lo, hi] interval
    2. Compute sum of all phi_i at each node
    3. Where sum > sum_cap, scale all phi_i proportionally to satisfy constraint

    Parameters
    ----------
    phi_list : list of fem.Function
        List of 12 phase-field functions (one per martensitic variant)
    lo : float, optional
        Lower bound for individual phi_i (default: 0.0)
    hi : float, optional
        Upper bound for individual phi_i (default: 1.0)
    sum_cap : float, optional
        Maximum allowed sum of all phi_i (default: 1.0)

    Note
    ----
    This function modifies phi_list in-place and performs scatter operations
    to ensure ghost values are updated in parallel.
    """
    # clip components
    for ph in phi_list:
        a = ph.x.array
        np.clip(a, lo, hi, out=a)
        ph.x.scatter_forward()

    # enforce sum <= sum_cap by scaling down where needed (pointwise)
    # NOTE: This uses dof-wise scaling on nodal values (CG1). It's a practical FEM approximation.
    n = len(phi_list)
    sums = np.zeros_like(phi_list[0].x.array)
    for ph in phi_list:
        sums += ph.x.array

    mask = sums > sum_cap
    if np.any(mask):
        scale = np.ones_like(sums)
        scale[mask] = sum_cap / sums[mask]
        for ph in phi_list:
            ph.x.array[:] *= scale
            ph.x.scatter_forward()

def project_to_DG0(expr, V_dg0, dx):
    """
    Project a UFL expression onto discontinuous piecewise-constant (DG0) space.

    Performs L2 projection by solving: find p in DG0 such that
        ∫ p*w dx = ∫ expr*w dx  for all test functions w in DG0

    This yields cellwise-constant values useful for defect field storage,
    as defects are treated as cell-based quantities.

    Parameters
    ----------
    expr : ufl.core.expr.Expr
        UFL expression to project (e.g., a CG1 function or combination)
    V_dg0 : fem.FunctionSpace
        Discontinuous Galerkin (DG) function space of order 0
    dx : ufl.Measure
        Integration measure over the domain

    Returns
    -------
    fem.Function
        Projected function in DG0 space with cellwise-constant values
    """
    w = ufl.TestFunction(V_dg0)
    p = ufl.TrialFunction(V_dg0)
    a = ufl.inner(p, w) * dx
    L = ufl.inner(expr, w) * dx
    problem = fem.petsc.LinearProblem(
        a, L,
        petsc_options={"ksp_type": "preonly", "pc_type": "lu",
                      "pc_factor_mat_solver_type": "mumps"}
    )
    out = problem.solve()
    out.x.scatter_forward()
    return out

# =============================================================================
# MAIN SIMULATION SETUP
# =============================================================================

# -----------------------------------------------------------------------------
# Simulation Parameters
# -----------------------------------------------------------------------------
mesh_file = "mesh/niti_cube.msh"    # Path to Gmsh mesh file (relative to project root)
outdir = "output"                    # Output directory for results
cycles = 3                           # Number of loading-unloading cycles
emax = 0.045                         # Maximum applied strain (4.5%)
strain_rate = 5.4e-4                 # Strain rate (s^-1)
dt_hat = 0.001                       # Dimensionless time step
k_hat = 0.5                          # Gradient energy coefficient multiplier
T = 296.0                            # Temperature (Kelvin)
T0 = 271.0                           # Equilibrium transformation temperature (K)
Q = 110e6                            # Latent heat parameter (J/m^3)
l0 = 13.8e-9                         # Characteristic interface width (meters)
defect_k = 2.0                       # Defect accumulation coefficient
seed = 1                             # Random seed for reproducibility
write_every = 1                      # Output frequency (write every N steps)

# -----------------------------------------------------------------------------
# MPI Setup
# -----------------------------------------------------------------------------
comm = MPI.COMM_WORLD                # MPI communicator for parallel execution
rank = comm.rank                     # Process rank (0 for serial, 0..N-1 for parallel)

# PETSc solver options: direct LU solve with MUMPS (robust for small-medium problems)
petsc_options = {"ksp_type": "preonly","pc_type": "lu","pc_factor_mat_solver_type": "mumps", "ksp_monitor": None}

# -----------------------------------------------------------------------------
# Load Mesh
# -----------------------------------------------------------------------------
# Read Gmsh mesh file and extract domain geometry, cell markers, and facet markers
domain, cell_tags, facet_tags = gmshio.read_from_msh(mesh_file, comm, 0, gdim=3)[:3]


# Create mesh connectivity for facet-to-cell relationships (needed for BCs)
domain.topology.create_connectivity(domain.topology.dim - 1, domain.topology.dim)

# Extract mesh geometry and compute domain dimensions
x = domain.geometry.x                                  # Nodal coordinates
zmin = mpi_min(comm, np.min(x[:, 2]))                 # Global minimum z-coordinate
zmax = mpi_max(comm, np.max(x[:, 2]))                 # Global maximum z-coordinate
xmin = mpi_min(comm, np.min(x[:, 0]))                 # Global minimum x-coordinate
ymin = mpi_min(comm, np.min(x[:, 1]))                 # Global minimum y-coordinate
Lz = zmax - zmin                                       # Height of domain (loading direction)

# Integration measure for variational forms
dx = ufl.Measure("dx", domain=domain)

# -----------------------------------------------------------------------------
# Material Parameters (from Xie et al. 2018)
# -----------------------------------------------------------------------------

# Elastic constants for cubic austenite phase (Pa)
C11 = 162e9                          # Longitudinal modulus
C12 = 129e9                          # Cross-coupling modulus
C44 = 35e9                           # Shear modulus

# Landau free energy polynomial coefficients (dimensionless)
# These control the energy landscape: double-well potential favoring phi=0 or phi=1
A1 = 1.0                             # Quadratic coefficient
B1 = -5.0                            # Quartic coefficient (negative for double-well)
C1c = 3.0                            # Coupling coefficient between variants

# Stress threshold for forward transformation (Pa)
# Represents energy barrier that must be overcome to nucleate martensite
sigma_tr = 0.5e9                     # 0.5 GPa

# Chemical driving force (Eq. 24 from paper)
# Positive Du0 means austenite->martensite is favorable below T0
Du0 = Q * (T - T0) / T0              # J/m^3

# Gradient energy coefficient (controls interface width)
k_grad = k_hat * Du0 * (l0 ** 2)     # J/m (energy per unit interface area)

# -----------------------------------------------------------------------------
# Time Discretization
# -----------------------------------------------------------------------------
# Physical time for one complete loading cycle: ramp up + ramp down
cycle_time = 2.0 * emax / strain_rate                  # seconds
dt = dt_hat * cycle_time                               # Physical time step (s)

if rank == 0:
    print(f"\n")
    print("-" * 45)
    print("=== Parameters ===")
    print(f"Du0           = {Du0:.4e} J/m^3")
    print(f"k_grad        = {k_grad:.4e} (SI units ~ J/m)")
    print(f"cycle_time    = {cycle_time:.4e} s")
    print(f"dt_hat        = {dt_hat:.4e}")
    print(f"dt            = {dt:.4e} s")
    print(f"steps/cycle ~  = {1.0/dt_hat:.1f}")
    print("-" * 45)
    print(f"\n")
    sys.stdout.flush()

# Kinetic modulus for phase-field evolution (relates physical to dimensionless time)
# From time scaling: t_hat = t*Du0/s_tr => s_tr = Du0 * cycle_time
s_tr = Du0 * cycle_time              # J*s/m^3

# -----------------------------------------------------------------------------
# Transformation Strain Tensors (Eq. 23 from paper)
# -----------------------------------------------------------------------------
# NiTi undergoes B2 (cubic austenite) -> B19' (monoclinic martensite) transformation
# 12 crystallographically equivalent variants with specific strain tensors

# Strain tensor components (dimensionless)
alpha = 0.0243                       # Normal strain along habit plane
rho   = -0.0427                      # Perpendicular normal strain (accommodates volume change)
theta = -0.0437                      # Shear strain component 1
tau   = 0.058                        # Shear strain component 2

# Construct 12 transformation strain matrices E0_i (symmetric 3x3 tensors)
# Each variant represents a different crystallographic correspondence
E0 = []
E0.append(np.array([[alpha,  theta,  theta],
                    [theta,  rho,    tau  ],
                    [theta,  tau,    rho  ]], dtype=float))
E0.append(np.array([[alpha, -theta, -theta],
                    [-theta, rho,    tau  ],
                    [-theta, tau,    rho  ]], dtype=float))
E0.append(np.array([[alpha, -theta,  theta],
                    [-theta, rho,   -tau  ],
                    [theta, -tau,   rho  ]], dtype=float))
E0.append(np.array([[alpha,  theta, -theta],
                    [theta,  rho,   -tau  ],
                    [-theta, -tau,  rho  ]], dtype=float))

E0.append(np.array([[rho,    theta,  tau ],
                    [theta,  alpha,  theta],
                    [tau,    theta,  rho ]], dtype=float))
E0.append(np.array([[rho,   -theta,  tau ],
                    [-theta, alpha, -theta],
                    [tau,   -theta,  rho ]], dtype=float))
E0.append(np.array([[rho,   -theta, -tau ],
                    [-theta, alpha,  theta],
                    [-tau,   theta,  rho ]], dtype=float))
E0.append(np.array([[rho,    theta, -tau ],
                    [theta,  alpha, -theta],
                    [-tau,  -theta,  rho ]], dtype=float))

E0.append(np.array([[rho,    tau,    theta],
                    [tau,    rho,    theta],
                    [theta,  theta,  alpha]], dtype=float))
E0.append(np.array([[rho,    tau,   -theta],
                    [tau,    rho,   -theta],
                    [-theta, -theta, alpha]], dtype=float))
E0.append(np.array([[rho,   -tau,    theta],
                    [-tau,   rho,    theta],
                    [theta,  theta,  alpha]], dtype=float))
E0.append(np.array([[rho,   -tau,   -theta],
                    [-tau,   rho,   -theta],
                    [-theta, -theta, alpha]], dtype=float))

# Convert numpy arrays to UFL tensors for use in variational forms
E0_ufl = [ufl.as_tensor(E0i) for E0i in E0]

# -----------------------------------------------------------------------------
# Function Spaces and Solution Fields
# -----------------------------------------------------------------------------
# Use continuous Lagrange (CG) elements of order 1 for displacement and phase fields
Vu = fem.functionspace(domain, ("Lagrange", 1, (3,)))    # Vector space for displacement u
Vphi = fem.functionspace(domain, ("Lagrange", 1))        # Scalar space for each phi_i
Vdg0 = fem.functionspace(domain, ("DG", 0))              # Discontinuous space for defects

# Solution fields
u = fem.Function(Vu, name="u")                            # Displacement vector field

# Phase-field order parameters: phi_i represents volume fraction of variant i
phis = [fem.Function(Vphi, name=f"phi_{i+1}") for i in range(12)]
phis_sum = fem.Function(Vphi, name="phi_sum")            # Sum of all variants (for output)

# Defect fields: cellwise-constant accumulated defect density for each variant
# These evolve cyclically to capture residual martensite and hysteresis
f_hat = [fem.Function(Vdg0, name=f"fhat_{i+1}") for i in range(12)]

# -----------------------------------------------------------------------------
# Initial Conditions
# -----------------------------------------------------------------------------
# Start in austenite phase (phi_i ≈ 0) with thermal fluctuations and initial defects
rng = np.random.default_rng(seed + rank * 12345)         # Random generator (rank-dependent seed)

kB = 1.380649e-23                                         # Boltzmann constant (J/K)

# Initial defect variance from thermal fluctuations (dimensionless)
# From fluctuation-dissipation: Var(f_hat) = 2*kB*T / (Du0*l0^3)
var_fhat = 2.0 * kB * T / (Du0 * (l0 ** 3))
std_fhat = math.sqrt(var_fhat)

# Initialize defect fields with Gaussian white noise (represents microstructural imperfections)
for i in range(12):
    f_hat[i].x.array[:] = rng.normal(loc=0.0, scale=std_fhat, size=f_hat[i].x.array.size)
    f_hat[i].x.scatter_forward()

# Initialize phase fields near austenite (phi ≈ 0) with small perturbations
# Small noise helps break symmetry and seed nucleation events
for i in range(12):
    phis[i].x.array[:] = np.maximum(0.0, 1e-6 * rng.normal(size=phis[i].x.array.size))
    phis[i].x.scatter_forward()

# -----------------------------------------------------------------------------
# Boundary Conditions (Strain-Controlled Uniaxial Loading)
# -----------------------------------------------------------------------------
# Impose displacement boundary conditions to simulate tensile testing:
#   - Bottom face (z=zmin): u_z = 0 (fixed)
#   - Top face (z=zmax):    u_z = eps(t)*Lz (time-dependent displacement)
#   - Edges at x=0, y=0:    u_x = 0 or u_y = 0 (prevent rigid body motion)
def on_bottom(x):
    return np.isclose(x[2], zmin, atol=1e-10)

def on_top(x):
    return np.isclose(x[2], zmax, atol=1e-10)

bottom_facets = mesh.locate_entities_boundary(domain, domain.topology.dim - 1, on_bottom)
top_facets = mesh.locate_entities_boundary(domain, domain.topology.dim - 1, on_top)

# u_z component dofs
dofs_bottom_z = fem.locate_dofs_topological(Vu.sub(2), domain.topology.dim - 1, bottom_facets)
dofs_top_z = fem.locate_dofs_topological(Vu.sub(2), domain.topology.dim - 1, top_facets)

bc_bottom_z = fem.dirichletbc(PETSc.ScalarType(0.0), dofs_bottom_z, Vu.sub(2))

# time-varying top displacement (Constant)
top_disp = fem.Constant(domain, PETSc.ScalarType(0.0))
bc_top_z = fem.dirichletbc(top_disp, dofs_top_z, Vu.sub(2))

# Pin one vertex at (xmin,ymin,zmin) in x and y to kill rigid body modes
def bottom_corner_vertex(x):
    return (np.isclose(x[0], xmin, atol=1e-10) &
            np.isclose(x[1], ymin, atol=1e-10) &
            np.isclose(x[2], zmin, atol=1e-10))


def bottom_edge_x0(x):
    return (np.isclose(x[0], 0, atol=1e-10) &
            np.isclose(x[2], 0, atol=1e-10))

def bottom_edge_y0(x):
    return (np.isclose(x[1], 0, atol=1e-10) &
            np.isclose(x[2], 0, atol=1e-10))

edge_verts_x0 = mesh.locate_entities(domain, 0, bottom_edge_x0)
dofs_edge_x0 = fem.locate_dofs_topological(Vu.sub(0), 0, edge_verts_x0)
bc_edge_x0 = fem.dirichletbc(PETSc.ScalarType(0.0), dofs_edge_x0, Vu.sub(0))

edge_verts_y0 = mesh.locate_entities(domain, 0, bottom_edge_y0)
dofs_edge_y0 = fem.locate_dofs_topological(Vu.sub(1), 0, edge_verts_y0)
bc_edge_y0 = fem.dirichletbc(PETSc.ScalarType(0.0), dofs_edge_y0, Vu.sub(1))

bcs_u = [bc_bottom_z, bc_top_z, bc_edge_x0, bc_edge_y0]

# ---- Prebuild elasticity bilinear form (matrix constant)
du = ufl.TrialFunction(Vu)
v = ufl.TestFunction(Vu)

eps_du = ufl.sym(ufl.grad(du))
sig_du = build_cubic_sigma(C11, C12, C44, eps_du)
a_u = ufl.inner(sig_du, ufl.sym(ufl.grad(v))) * dx

# Volume for homogenization
one = fem.Constant(domain, PETSc.ScalarType(1.0))
vol = fem.assemble_scalar(fem.form(one * dx))
vol = comm.allreduce(vol, op=MPI.SUM)

# -----------------------------------------------------------------------------
# Output File Setup
# -----------------------------------------------------------------------------
# NOTE: This script should be run from the project root directory
if rank == 0:
    with open("output/stress_strain.csv", "w") as f:
        f.write("t,eps_applied,sig_zz_avg,phi_sum_avg\n")

# xdmf_path = os.path.join(args.outdir, "fields.xdmf")
# xdmf = io.XDMFFile(comm, xdmf_path, "w")
# xdmf.write_mesh(domain)

# -----------------------------------------------------------------------------
# TIME STEPPING LOOP
# -----------------------------------------------------------------------------
# Simulate multiple loading-unloading cycles
total_time = cycles * cycle_time                         # Total simulation time
nsteps = int(math.ceil(total_time / dt))                 # Number of time steps

# Track cycle transitions for defect updates
prev_cycle_idx = -1

for step in range(nsteps + 1):
    # -------------------------------------------------------------------------
    # Update Loading Conditions
    # -------------------------------------------------------------------------
    t = step * dt
    if t > total_time + 1e-12:
        break

    # Compute current applied strain from triangle wave loading pattern
    eps_app, Tcyc, inc = triangle_wave_strain(t, emax, strain_rate)
    top_disp.value = PETSc.ScalarType(eps_app * Lz)      # Update top displacement BC

    # Store current phase fields for semi-implicit time integration
    # This ensures nonlinear terms are evaluated at old time level for stability
    phis_old = []
    for i in range(12):
        tmp = fem.Function(Vphi)
        tmp.x.array[:] = phis[i].x.array
        tmp.x.scatter_forward()
        phis_old.append(tmp)

    # -------------------------------------------------------------------------
    # Step 1: Solve Mechanical Equilibrium
    # -------------------------------------------------------------------------
    # Compute total transformation strain: etr = sum_i phi_i * E0_i
    # This represents the stress-free strain due to phase transformation
    etr = ufl.as_tensor([[0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0]])
    for i in range(12):
        etr = etr + phis_old[i] * E0_ufl[i]

    # Solve linear elasticity with transformation strain as inhomogeneous term:
    # Weak form: ∫ C:eps(u):eps(v) dx = ∫ C:etr:eps(v) dx
    # This gives displacement field u that equilibrates applied strain and transformation strain
    eps_etr = etr                                         # etr is already a strain tensor
    sig_etr = build_cubic_sigma(C11, C12, C44, eps_etr)
    L_u = ufl.inner(sig_etr, ufl.sym(ufl.grad(v))) * dx

    if rank == 0:
        print("-" * 45)
        print("Solving DISPLACEMENT subproblem...")
        sys.stdout.flush()

    prob_u = fem.petsc.LinearProblem(
        a_u, L_u, bcs=bcs_u,
        petsc_options=petsc_options
    )
    u = prob_u.solve()
    u.name = "u"
    u.x.scatter_forward()

    # Compute stress field: sigma = C:(eps(u) - etr)
    # Elastic strain = total strain - transformation strain
    eps_u = ufl.sym(ufl.grad(u))
    sigma = build_cubic_sigma(C11, C12, C44, eps_u - etr)
    sig_zz = sigma[2, 2]                                  # Axial stress component

    # Compute volume-averaged stress (for output/plotting)
    sigzz_avg = fem.assemble_scalar(fem.form(sig_zz * dx))
    sigzz_avg = comm.allreduce(sigzz_avg, op=MPI.SUM) / vol

    # Compute volume-averaged martensite fraction (for output/plotting)
    phi_sum_expr = 0.0
    for i in range(12):
        phi_sum_expr = phi_sum_expr + phis_old[i]
    phi_sum_avg = fem.assemble_scalar(fem.form(phi_sum_expr * dx))
    phi_sum_avg = comm.allreduce(phi_sum_avg, op=MPI.SUM) / vol

    # -------------------------------------------------------------------------
    # Step 2: Update Phase Fields (Semi-Implicit Time Integration)
    # -------------------------------------------------------------------------
    # Allen-Cahn evolution with transformation kinetics and defects
    # Time discretization: implicit in diffusion, explicit in nonlinear driving forces
    # Compute derivative of Landau free energy: u0'(phi_i)
    # u0'(phi_i) = Du0 * (2*A1*phi_i + 4*B1*phi_i^3 + 6*C1*(sum(phi^2))^2 * phi_i)
    sum_phi2 = 0.0
    for i in range(12):
        sum_phi2 = sum_phi2 + phis_old[i] * phis_old[i]

    phi_new = [fem.Function(Vphi, name=f"phi_{i+1}") for i in range(12)]

    # Trial and test functions for scalar phase-field equations
    p = ufl.TrialFunction(Vphi)
    w = ufl.TestFunction(Vphi)

    # Solve evolution equation for each variant independently
    for i in range(12):
        phi_i = phis_old[i]

        # Chemical driving force from Landau energy (resists or promotes transformation)
        u0prime_i = Du0 * (2.0 * A1 * phi_i
                            + 4.0 * B1 * (phi_i**3)
                            + 6.0 * C1c * (sum_phi2**2) * phi_i)

        # Total driving force for variant i:
        # pf = -u0' (chemical) + sigma:E0_i (mechanical) + f_hat_i (defect)
        pf_loc_i = (-u0prime_i + ufl.inner(sigma, E0_ufl[i]) + Du0 * f_hat[i])

        # Stress threshold for forward transformation (nucleation barrier)
        Yfor_i = max(sigma_tr * E0[i][2, 2], 0.0)

        # Evolution switch: m_i = 1 if transforming, 0 if dormant
        # Allows evolution only when driving force exceeds threshold or is reverse transforming
        m_i = ufl.conditional(ufl.ge(pf_loc_i, Yfor_i), 1.0,
                            ufl.conditional(ufl.le(pf_loc_i, 0.0), 1.0, 0.0))

        # Weak form of Allen-Cahn equation with gradient energy:
        # phi^{n+1} - dt*k/s_tr*Laplacian(phi^{n+1}) = phi^n + dt/s_tr * driving_force^n
        a_phi = (ufl.inner(p, w) * dx
                    + m_i * (dt * k_grad / s_tr) * ufl.inner(ufl.grad(p), ufl.grad(w)) * dx)

        rhs_source = (-u0prime_i + ufl.inner(sigma, E0_ufl[i]) + Du0 * f_hat[i])

        L_phi = (ufl.inner(phi_i, w) * dx
                    + m_i * (dt / s_tr) * ufl.inner(rhs_source, w) * dx)
        if rank == 0:
            print("-" * 45)
            print("Solving PHASE-FIELD subproblem...")
            sys.stdout.flush()

        prob_phi = fem.petsc.LinearProblem(
            a_phi, L_phi,
            petsc_options=petsc_options
        )
        phi_new[i] = prob_phi.solve()
        phi_new[i].x.scatter_forward()

    # Write stress-strain data to CSV file (only root process)
    if rank == 0:
        with open("output/stress_strain.csv", "a") as f:
            f.write(f"{t:.8e},{eps_app:.8e},{sigzz_avg:.8e},{phi_sum_avg:.8e}\n")

    # Update phase fields with new values
    for i in range(12):
        phis[i].x.array[:] = phi_new[i].x.array
        phis[i].x.scatter_forward()

    # Enforce physical constraints: 0 <= phi_i <= 1 and sum(phi_i) <= 1
    clip_and_renormalize_phis(phis, lo=0.0, hi=1.0, sum_cap=1.0)

    # Compute total martensite fraction for visualization
    phis_sum.x.array[:] = 0.0
    for i in range(12):
        phis_sum.x.array[:] += phis[i].x.array
    phis_sum.x.scatter_forward()

    # -------------------------------------------------------------------------
    # Step 3: Update Defect Fields (Cyclic Accumulation)
    # -------------------------------------------------------------------------
    # At the end of each loading cycle, residual martensite leads to defect accumulation
    # This captures functional degradation and increased hysteresis over cycles
    cycle_idx = int(math.floor(t / cycle_time + 1e-12))
    if cycle_idx != prev_cycle_idx and cycle_idx > 0:
        # Cycle just completed (strain returned to zero)
        # Accumulate defects proportional to residual transformation: f_i += k*(exp(phi_i) - 1)
        for i in range(12):
            # Project phi_i to DG0 for cellwise defect update
            phi_dg0 = project_to_DG0(phis[i], Vdg0, dx)
            f_hat[i].x.array[:] += defect_k * (np.exp(phi_dg0.x.array) - 1.0)
            f_hat[i].x.scatter_forward()

        prev_cycle_idx = cycle_idx

    # -------------------------------------------------------------------------
    # Output Results for Visualization
    # -------------------------------------------------------------------------
    if (step % write_every) == 0:
        # Write displacement and phase fields to XDMF for ParaView
        file_results = XDMFFile(domain.comm, f"paraview/model_{step}.xdmf", "w")
        file_results.write_mesh(domain)
        file_results.write_function(u, t)
        file_results.write_function(phis_sum, t)
        file_results.close()

    if rank == 0:
        print(f"Simulation done for t = {t:.7e}")
        print(f"\n")
        sys.stdout.flush()

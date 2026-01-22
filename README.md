# NiTi Shape Memory Alloy Phase-Field Modeling

A finite element method (FEM) implementation for simulating cyclic phase transformations in NiTi shape memory alloy single crystals with super-elasticity.

## Overview

This project implements a phase-field model based on the work by X. Xie et al., "Phase field modeling for cyclic phase transition of NiTi shape memory alloy single crystal with super-elasticity", *Computational Materials Science* 143 (2018) 212–224.

The simulation captures:
- **12 martensitic variants** represented by order parameters φᵢ
- **Landau free energy** with gradient energy terms
- **Cyclic defect evolution** modeling accumulation over multiple loading cycles
- **Cubic anisotropic elasticity** with transformation strain
- **Strain-controlled cyclic loading** (tension-unloading triangle wave)

### Key Features

- Uses FEniCS/DOLFINx for finite element discretization
- Semi-implicit time integration for phase-field evolution
- Strain-controlled boundary conditions for realistic loading
- Defect field evolution to capture hysteresis and cyclic degradation
- Parallel execution with MPI support

## Physical Model

### Material Parameters

The model uses material constants for NiTi at T = 296K:

- **Elastic constants** (cubic symmetry):
  - C₁₁ = 162 GPa
  - C₁₂ = 129 GPa
  - C₄₄ = 35 GPa

- **Transformation strains**: 12 variants with specific strain tensors (Eq. 23 in reference)
  - α = 0.0243
  - ρ = -0.0427
  - θ = -0.0437
  - τ = 0.058

- **Energy parameters**:
  - Chemical driving force: ΔU₀ = Q(T-T₀)/T₀
  - Q = 110 MPa (latent heat parameter)
  - T₀ = 271 K (equilibrium temperature)
  - Gradient coefficient: k = k̂·ΔU₀·l₀²
  - Interface width: l₀ = 13.8 nm

- **Kinetic parameters**:
  - Stress threshold: σₜᵣ = 0.5 GPa
  - Strain rate: 5.4×10⁻⁴ s⁻¹
  - Maximum strain: 4.5%

## Requirements

### System Dependencies

- Python 3.8+
- FEniCS/DOLFINx (latest version)
- PETSc with MUMPS solver
- MPI (OpenMPI or MPICH)
- Gmsh (for mesh generation)

### Python Packages

See `requirements.txt` for complete list:
- `fenics-dolfinx`
- `numpy`
- `petsc4py`
- `mpi4py`

## Installation

### 1. Install FEniCS/DOLFINx

Follow the official installation instructions at [FEniCS Project](https://fenicsproject.org/download/).

**Recommended**: Use conda/mamba:
```bash
conda create -n fenicsx
conda activate fenicsx
conda install -c conda-forge fenics-dolfinx mpich petsc=*=complex* python=3.12
```

### 2. Install Gmsh (for mesh generation)

```bash
conda install -c conda-forge gmsh
# or
pip install gmsh
```

### 3. Clone and Setup

```bash
git clone https://github.com/yourusername/NiTi_SMA.git
cd NiTi_SMA
pip install -r requirements.txt
```

## Usage

### 1. Generate Mesh

First, generate the computational mesh using Gmsh:

```bash
gmsh mesh/niti_cube.geo -3
```

This creates a structured hexahedral mesh of a cubic domain with 32³ elements.

### 2. Run Simulation

Execute the main simulation script:

```bash
# Serial execution
python src/niti_phase_field_simulation.py

# Parallel execution with MPI
mpirun -n 4 python src/niti_phase_field_simulation.py
```

### 3. Configure Parameters

Edit the parameter section in `niti_phase_field_simulation.py`:

```python
mesh_file = "mesh/niti_cube.msh"    # Mesh file path
cycles = 3                           # Number of loading cycles
emax = 0.045                         # Maximum applied strain (4.5%)
strain_rate = 5.4e-4                 # Strain rate (s⁻¹)
dt_hat = 0.001                       # Dimensionless time step
write_every = 1                      # Output frequency
```

## Output

The simulation generates:

1. **stress_strain.csv**: Time history data
   - Column 1: Time (s)
   - Column 2: Applied strain
   - Column 3: Average σ_zz stress (Pa)
   - Column 4: Average total martensite fraction

2. **paraview/** directory: XDMF files for visualization
   - Displacement field `u`
   - Total phase fraction `phi_sum`
   - Can be opened in ParaView for 3D visualization

## Visualization

### Using ParaView

1. Open ParaView
2. Load `paraview/model_*.xdmf` files
3. Apply "Warp by Vector" filter to visualize deformation
4. Color by "phi_sum" to see martensite distribution

### Plotting Stress-Strain Curves

```python
import numpy as np
import matplotlib.pyplot as plt

data = np.loadtxt('stress_strain.csv', delimiter=',', skiprows=1)
eps = data[:, 1]
sig = data[:, 2] / 1e9  # Convert to GPa

plt.figure(figsize=(8, 6))
plt.plot(eps * 100, sig, linewidth=2)
plt.xlabel('Strain (%)')
plt.ylabel('Stress (GPa)')
plt.title('NiTi Superelastic Stress-Strain Response')
plt.grid(True)
plt.tight_layout()
plt.savefig('stress_strain_curve.png', dpi=300)
plt.show()
```

## Project Structure

```
NiTi_SMA/
├── README.md                          # This file
├── LICENSE                            # License information
├── requirements.txt                   # Python dependencies
├── .gitignore                        # Git ignore rules
├── src/
│   └── niti_phase_field_simulation.py # Main simulation code
├── mesh/
│   ├── niti_cube.geo                 # Gmsh geometry definition
│   └── niti_cube.msh                 # Generated mesh (excluded from git)
├── output/                            # Simulation results (excluded from git)
│   └── .gitkeep
└── paraview/                          # ParaView visualization files (excluded from git)
    └── .gitkeep
```

## Implementation Details

### Differences from Reference Paper

This FEM implementation differs from the paper's spectral method approach:

- **Spatial discretization**: Standard FEM with linear Lagrange elements (CG1) instead of Fourier spectral
- **Boundary conditions**: Dirichlet BCs on top/bottom surfaces instead of fully periodic
- **Constraint enforcement**: Pointwise clipping and renormalization for 0 ≤ φᵢ ≤ 1 and Σφᵢ ≤ 1
- **Time integration**: Semi-implicit scheme with explicit nonlinear terms

### Numerical Scheme

1. **Elasticity problem**: Linear system solved with MUMPS direct solver
   ```
   ∇·σ = 0, where σ = C:(ε(u) - εₜᵣ)
   εₜᵣ = Σᵢ φᵢ E₀ᵢ (transformation strain)
   ```

2. **Phase-field update**: Semi-implicit in Laplacian, explicit in nonlinear terms
   ```
   φᵢⁿ⁺¹ - dt·k·∇²φᵢⁿ⁺¹ = φᵢⁿ + dt·μᵢ(φⁿ, σⁿ, fᵢⁿ)
   ```

3. **Defect evolution**: Updated at end of each cycle
   ```
   fᵢ ← fᵢ + k_defect(exp(φᵢ) - 1)
   ```

## Performance

- **Mesh size**: 32³ = 32,768 elements
- **DOFs**: ~100k displacement + ~400k phase-field
- **Time per step**: ~5-10 seconds (4 MPI processes)
- **Memory**: ~2-4 GB

For larger problems, consider:
- Using iterative solvers (GMRES + AMG)
- Adaptive time stepping
- Coarser meshes for parameter studies

## Citation

If you use this code in your research, please cite the original paper:

```bibtex
@article{xie2018phase,
  title={Phase field modeling for cyclic phase transition of NiTi shape memory alloy single crystal with super-elasticity},
  author={Xie, X. and Kang, G. and Kan, Q. and Yu, C. and Peng, Q.},
  journal={Computational Materials Science},
  volume={143},
  pages={212--224},
  year={2018},
  publisher={Elsevier}
}
```

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes with clear commit messages
4. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact

For questions or issues, please open an issue on GitHub or contact the repository maintainer.

## Acknowledgments

- Original phase-field model by X. Xie et al. (2018)
- FEniCS Project for the excellent finite element library
- PETSc for parallel linear algebra capabilities

# Cavity Flow and Heat Transport

A Python solver for unsteady, two-dimensional incompressible flow and passive heat transport in a square cavity. It offers five baffled cavities with inlet and outlet ports and one closed lid-driven cavity.

## References

1. S. M. H. Karimian and G. E. Schneider (1994). “Pressure-Based Computational Method for Compressible and Incompressible Flows.” *Journal of Thermophysics and Heat Transfer*, 8(2), 267–274. [DOI](https://doi.org/10.2514/3.533). Pressure-based numerical formulation.
2. U. Ghia, K. N. Ghia, and C. T. Shin (1982). “High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method.” *Journal of Computational Physics*, 48(3), 387–411. [DOI](https://doi.org/10.1016/0021-9991(82)90058-4). Steady lid-driven cavity benchmark.

The notes below describe the boundary treatments and scalar transport used in this Python release.

## Run the solver

The release was checked with Python 3.11. The dependency versions are recorded in [requirements.txt](requirements.txt).

```sh
python -m pip install -r requirements.txt
python cavity.py
```

Enter a geometry from [the cavity diagram](cavitytype.jpg). The square has a side length of 1 m and uses a 45 × 45 Cartesian nodal grid by default. The inlet for geometries **a–e** occupies the upper quarter of the left boundary. Choose an outlet condition separately from the geometry.

| Outlet option | Prescribed outlet pressure and velocity treatment |
| --- | --- |
| **a** | Extrapolate the vertical component `V` from the adjacent interior node. The continuity row determines the horizontal component. |
| **b** | Extrapolate the horizontal component `U` from the adjacent interior node. The continuity row determines the vertical component. |

Both options include the outward mass flux in continuity and apply their extrapolation at the port endpoints. Case **f** skips the outlet prompt and uses the supplied pressure as a gauge reference at one node.

### Example inputs

Enter the values in this order when prompted. The examples use the default grid and the configured iteration tolerance.

| Prompt | Closed lid-driven example | Open baffled example |
| --- | --- | --- |
| Geometry | `f` | `b` |
| Outlet condition | Skipped | `b` |
| Density (kg/m³) | `1` | `5` |
| Dynamic viscosity (Pa·s) | `0.01` | `1` |
| Horizontal lid or inlet velocity (m/s) | `1` | `10` |
| Vertical lid or inlet velocity (m/s) | `0` | `0` |
| Outlet or reference pressure (Pa) | `0` | `0` |
| Lid or inlet temperature above the wall reference (K) | `10` | `280` |
| End time (s) | `0.1` | `0.4` |
| Time step (s) | `0.1` | `0.2` |
| Maximum nonlinear iterations per step | `10` | `10` |

The closed example at Re = 100 met the nonlinear tolerance in eight iterations. The open example at Re = 50 reached the iteration cap in its first step, met the tolerance in eight iterations in its second step, and produced equal inlet and outlet mass flow rates to numerical precision. These short simulations verify execution and the reported checks. Ghia et al. provide reference data for separate steady-flow comparisons.

## Numerical method and outputs

- The control-volume finite-element method assembles continuity and momentum on node-centered sub-control volumes of bilinear quadrilateral elements. The solver computes nodal pressure and both velocity components together with a sparse direct solve at each nonlinear iteration. Time derivatives use backward Euler.
- A separate scalar solve advances temperature using the accepted flow’s conservative face mass flux, donor-cell convection and thermal diffusion. Temperature is relative to the stationary-wall reference and has no feedback on the flow. At the outlet the scalar uses zero diffusive flux and the inlet temperature for advective backflow.
- The printed quantities are the largest scaled velocity and pressure **changes between nonlinear iterates within a time step**. Both must be at or below `1e-4` to converge a step. At the iteration cap the solver warns and advances with the last finite iterate. Physical steady state is assessed by comparing accepted fields across time steps.
- At the final time the script displays a temperature contour, velocity vectors, and instantaneous streamlines over speed. Use an interactive Matplotlib backend to display the figures. The Tecplot export block is disabled by default.

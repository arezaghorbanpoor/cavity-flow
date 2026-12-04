"""Solve unsteady, two-dimensional incompressible cavity flow and heat transport.

References
----------
[1] S. M. H. Karimian and G. E. Schneider (1994). Pressure-Based
    Computational Method for Compressible and Incompressible Flows.
    Journal of Thermophysics and Heat Transfer, 8(2), 267-274.
    https://doi.org/10.2514/3.533
[2] U. Ghia, K. N. Ghia, and C. T. Shin (1982). High-Re solutions for
    incompressible flow using the Navier-Stokes equations and a multigrid
    method. Journal of Computational Physics, 48(3), 387-411.
    https://doi.org/10.1016/0021-9991(82)90058-4

The pressure-based CVFEM formulation follows [1] and the derivation in
cavity_report.pdf. Each bilinear quadrilateral contributes to four
node-centered sub-control volumes. Pressure and both velocity components
are solved together. The separate passive-scalar solve uses backward Euler,
donor-cell advection with the accepted face mass flux, and thermal diffusion.
Temperature is measured relative to the stationary-wall reference.

Reference [2] provides steady lid-driven cavity data. For dependencies,
geometry selection and reproducible startup examples, see README.md.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import RegularGridInterpolator
import matplotlib.pyplot as plt
import sys
import time

def Intersection(m1, x1, y1, m2, x2, y2):
    """Intersect two lines specified by slopes and one point on each line.

    Grid uses this construction to locate element centers from the lines
    through opposite edge midpoints (report p. 8). Parallel lines return
    two NaN coordinates.
    """
    
    b1 = 1; a1 = -m1; c1 = (m1*x1)-y1
    b2 = 1; a2 = -m2; c2 = (m2*x2)-y2
    
    det = a1*b2 - a2*b1
    if det == 0:
        return float('nan'), float('nan')
        
    xi = (b1*c2 - b2*c1)/det
    yi = (a2*c1 - a1*c2)/det
    
    return xi, yi

def Grid(Nx, Ny, Nnode, Nelem, H, W):
    """Build the Cartesian mesh and the element geometry used in assembly.

    X and Y store nodal coordinates, with x varying fastest. Each icorn row
    lists top-right, top-left, bottom-left and bottom-right node indices.
    Xm and Ym locate the element centers. The arrays x and y locate edge
    midpoints in top, left, bottom, right order. The arrays x_st and y_st
    locate the integration points halfway between each edge midpoint and
    its element center (report pp. 8 and 12).
    """
    
    Yn = np.zeros(Ny)
    Xn = np.zeros(Nx)

    dx = W/(Nx-1)
    k = 0
    for i in range(Nx):
        Xn[i] = k
        k = k + dx

    dy = H/(Ny-1)
    k = 0
    for i in range(Ny):
        Yn[i] = k
        k = k + dy

    X = np.zeros(Nnode, dtype=np.float32)
    Y = np.zeros(Nnode, dtype=np.float32)
    k = 0
    for i in range(Ny):
        b1 = 1; a1 = 0; c1 = -Yn[i]
        for j in range(Nx):
            b2 = 0; a2 = 1; c2 = -Xn[j]
            xi = (b1*c2 - b2*c1)/(a1*b2 - a2*b1)
            yi = (a2*c1 - a1*c2)/(a1*b2 - a2*b1)
            X[k] = xi
            Y[k] = yi
            k = k + 1

    # Map each element to its four global nodes.
    icorn = np.zeros((Nelem, 4), dtype=int)
    k = 0
    c = 1
    row_el = Nx - 1
    row_c = Nx - 1
    
    for i in range(Nelem):
        # Skip the extra node at the end of each row of elements.
        i_mat = i + 1
        
        icorn[i, 0] = i_mat + k + Nx + 1 - 1
        icorn[i, 1] = i_mat + k + Nx - 1
        icorn[i, 2] = i_mat + k - 1
        icorn[i, 3] = i_mat + k + 1 - 1
        
        if i_mat == row_c:
            k = k + 1
            c = c + 1
            row_c = row_el * c

    Xm = np.zeros(Nelem)
    Ym = np.zeros(Nelem)
    x = np.zeros((Nelem, 4))
    y = np.zeros((Nelem, 4))
    x_st = np.zeros((Nelem, 4))
    y_st = np.zeros((Nelem, 4))
    
    for ielem in range(Nelem):
        il = np.zeros(4, dtype=int)
        xl = np.zeros(4)
        yl = np.zeros(4)
        
        for j in range(4):
            il[j] = icorn[ielem, j]
            xl[j] = X[il[j]]
            yl[j] = Y[il[j]]
            
        x[ielem, 0] = (xl[0]+xl[1])/2; y[ielem, 0] = (yl[0]+yl[1])/2
        x[ielem, 1] = (xl[1]+xl[2])/2; y[ielem, 1] = (yl[1]+yl[2])/2
        x[ielem, 2] = (xl[2]+xl[3])/2; y[ielem, 2] = (yl[2]+yl[3])/2
        x[ielem, 3] = (xl[0]+xl[3])/2; y[ielem, 3] = (yl[0]+yl[3])/2
        
        # Lines through opposite edge midpoints locate the element center.
        denom1 = x[ielem, 3] - x[ielem, 1]
        if denom1 == 0:
            slope1 = 999999999.0  # Finite approximation for a vertical line.
        else:
            slope1 = (y[ielem, 3] - y[ielem, 1]) / denom1
            if slope1 == float('inf'): slope1 = 999999999.0
            if slope1 == float('-inf'): slope1 = -999999999.0
            
        denom2 = x[ielem, 2] - x[ielem, 0]
        if denom2 == 0:
            slope2 = 999999999.0
        else:
            slope2 = (y[ielem, 2] - y[ielem, 0]) / denom2
            if slope2 == float('inf'): slope2 = 999999999.0
            if slope2 == float('-inf'): slope2 = -999999999.0
            
        xi, yi = Intersection(slope1, x[ielem, 1], y[ielem, 1], slope2, x[ielem, 0], y[ielem, 0])
        Xm[ielem] = xi
        Ym[ielem] = yi
        
        for j in range(4):
            x_st[ielem, j] = (x[ielem, j] + xi)/2
            y_st[ielem, j] = (y[ielem, j] + yi)/2
            
    return X, Y, Xm, Ym, x, y, x_st, y_st, icorn

def DNDXY(sm, tm, xl, yl):
    """Evaluate physical gradients of the bilinear shape functions.

    sm and tm are the reference coordinates of four evaluation points.
    xl and yl contain the physical corner coordinates in Grid order.
    The two gradient arrays are indexed by evaluation point and local
    node. Jacob stores the mapping determinant at each point. Its
    magnitude at the sub-control-volume centers gives their area on the
    Cartesian mesh for unit depth (report pp. 13-14).
    """
    dNdx = np.zeros((4, 4))
    dNdy = np.zeros((4, 4))
    dNds = np.zeros(4)
    dNdt = np.zeros(4)
    Jacob = np.zeros(4)
    
    for ip in range(4):
        s = sm[ip]
        t = tm[ip]
        
        dNds[0]=(1+t)/4; dNds[1]=-(1+t)/4
        dNds[2]=-(1-t)/4; dNds[3]=(1-t)/4
        
        dNdt[0]=(1+s)/4; dNdt[1]=(1-s)/4
        dNdt[2]=-(1-s)/4; dNdt[3]=-(1+s)/4
        
        dxds = np.dot(dNds, xl)
        dyds = np.dot(dNds, yl)
        dxdt = np.dot(dNdt, xl)
        dydt = np.dot(dNdt, yl)
        
        J = dxds*dydt - dyds*dxdt
        Jacob[ip] = J
        
        for i in range(4):
            dNdx[ip, i] = (1/J)*((dydt*dNds[i]) + (-dyds*dNdt[i]))
            dNdy[ip, i] = (1/J)*((-dxdt*dNds[i]) + (dxds*dNdt[i]))
            
    return dNdx, dNdy, Jacob

def dS(x, y, Xm, Ym, l):
    """Return outward face-vector components for the four sub-control volumes.

    For element l, x and y give the edge midpoints. The segments from the
    center to those midpoints form the internal faces. Each row refers to
    a local node's two faces, j and k. The returned order is dSxj, dSxk,
    dSyj, dSyk. Small transverse components are zeroed on this Cartesian
    mesh (report pp. 15-16).
    """
    dSxj = np.zeros(4)
    dSyj = np.zeros(4)
    dSxk = np.zeros(4)
    dSyk = np.zeros(4)
    
    for ip in range(4):
        if ip == 0:
            j=0; k=3
        elif ip == 1:
            j=1; k=0
        elif ip == 2:
            j=2; k=1
        elif ip == 3:
            j=3; k=2
            
        dSxj[ip] = Ym[l] - y[j]
        dSyj[ip] = x[j] - Xm[l]
        dSxk[ip] = y[k] - Ym[l]
        dSyk[ip] = Xm[l] - x[k]
        
        if abs(dSxj[ip]) < 0.00001: dSxj[ip] = 0
        if abs(dSxk[ip]) < 0.00001: dSxk[ip] = 0
        if abs(dSyj[ip]) < 0.00001: dSyj[ip] = 0
        if abs(dSyk[ip]) < 0.00001: dSyk[ip] = 0
        
    return dSxj, dSxk, dSyj, dSyk

def Bi_linear(sm, tm):
    """Evaluate the four quadrilateral shape functions at (sm, tm).

    Rows correspond to evaluation points and columns to corners in Grid
    order. Multiplication by the four nodal values interpolates the
    field to those points (report pp. 13-14).
    """
    N = np.zeros((4, 4))
    for ip in range(4):
        s = sm[ip]
        t = tm[ip]
        N[ip, 0] = ((1+s)*(1+t))/4
        N[ip, 1] = ((1-s)*(1+t))/4
        N[ip, 2] = ((1-s)*(1-t))/4
        N[ip, 3] = ((1+s)*(1-t))/4
    return N

def Upwind(ul, vl, x_st, y_st, xl, yl):
    """Trace upstream to an edge of the Cartesian element.

    When the supplied face velocity is zero, use a horizontal reference
    direction to define the upstream distance and interpolation weights.
    """
    cupw = np.zeros((4, 4))
    px_upw = np.empty(4)
    py_upw = np.empty(4)
    xmin, xmax = float(xl[1]), float(xl[0])
    ymin, ymax = float(yl[2]), float(yl[0])

    for ip, (u, v) in enumerate(zip(ul, vl)):
        speed_scale = max(abs(u), abs(v))
        if speed_scale == 0:
            u, v = 1.0, 0.0
        else:
            u, v = u / speed_scale, v / speed_scale

        x_edge = xmin if u > 0 else xmax
        y_edge = ymin if v > 0 else ymax
        tx = (x_st[ip] - x_edge) / u if u else np.inf
        ty = (y_st[ip] - y_edge) / v if v else np.inf

        if tx <= ty:
            px_upw[ip] = x_edge
            py_upw[ip] = min(ymax, max(ymin, y_st[ip] - tx * v))
            bottom, top = (2, 1) if u > 0 else (3, 0)
            fraction = (py_upw[ip] - ymin) / (ymax - ymin)
            cupw[ip, bottom], cupw[ip, top] = 1 - fraction, fraction
        else:
            px_upw[ip] = min(xmax, max(xmin, x_st[ip] - ty * u))
            py_upw[ip] = y_edge
            left, right = (2, 3) if v > 0 else (1, 0)
            fraction = (px_upw[ip] - xmin) / (xmax - xmin)
            cupw[ip, left], cupw[ip, right] = 1 - fraction, fraction

    return cupw, px_upw, py_upw


def UVHAT(ro, mu, Dsj, Dsk, L2dj, L2dk, dNdxj, dNdxk, dNdyj, dNdyk,
          uij, uik, vij, vik, Nj, Nk, dSxj, dSxk, dSyj, dSyk, Vj, Vk,
          pnl, unj, unk, vnj, vnk, uil, vil, *, include_flux_operator=False):
    """Assemble continuity coefficients and pressure-corrected face fluxes.

    Face coefficients aj and ak combine a local advective coefficient
    rho * speed / upstream_distance with mu / diffusion_length**2.
    Bilinear velocity and pressure gradients enter the face correction in report Eq. (3). The chcu and
    chcv arrays multiply the nodal velocities, chpu and chpv multiply
    pressure, and dhcu and dhcv contribute to the right-hand side
    (Eqs. (4)-(9)).

    The k-face mass fluxes are the corresponding j-face fluxes with
    reversed normals. This gives neighboring sub-control volumes a common
    internal flux. The solver passes these fluxes and the corrected speed
    arrays Vj and Vk to UVMomentum. The returned uhat/vhat arrays are
    intermediate values. When requested, the flux operator gives the
    change in j-face flux for a nodal (P, U, V) update at fixed
    linearization coefficients.
    """
          
    aj = np.zeros(4); ak = np.zeros(4)
    Bj = np.zeros(4); Bk = np.zeros(4)
    wj = np.zeros(4); wk = np.zeros(4)
    chcu = np.zeros((4, 4)); chcv = np.zeros((4, 4))
    chpu = np.zeros((4, 4)); chpv = np.zeros((4, 4))
    dhcu = np.zeros(4); dhcv = np.zeros(4)
    vmdotj = np.zeros(4); vmdotk = np.zeros(4)
    uhatj = np.zeros(4); uhatk = np.zeros(4)
    vhatj = np.zeros(4); vhatk = np.zeros(4)
    
    for i in range(4):
        aj[i] = ((ro*Vj[i])/Dsj[i]) + (mu/L2dj[i])
        ak[i] = ((ro*Vk[i])/Dsk[i]) + (mu/L2dk[i])
        
        a = np.dot(dNdyj[i, :], vil)
        b = np.dot(dNdyj[i, :], uil)
        c = np.dot(dNdyk[i, :], vil)
        d = np.dot(dNdyk[i, :], uil)
        
        Bj[i] = ro*((uij[i]*a) - (vij[i]*b))
        Bk[i] = ro*((uik[i]*c) - (vik[i]*d))
        
        e = np.dot(dNdxj[i, :], uil)
        f = np.dot(dNdxj[i, :], vil)
        g = np.dot(dNdxk[i, :], uil)
        h = np.dot(dNdxk[i, :], vil)
        
        wj[i] = ro*((vij[i]*e) - (uij[i]*f))
        wk[i] = ro*((vik[i]*g) - (uik[i]*h))
        
        o = np.dot(dNdxj[i, :], pnl)
        p = np.dot(dNdxk[i, :], pnl)
        q = np.dot(dNdyj[i, :], pnl)
        r = np.dot(dNdyk[i, :], pnl)
        
        if aj[i] != 0:
            uhatj[i] = unj[i] - (1/aj[i])*(-ro*((uij[i]*a) - (vij[i]*b)) + o)
            vhatj[i] = vnj[i] - (1/aj[i])*(-ro*((vij[i]*e) - (uij[i]*f)) + q)
        if ak[i] != 0:
            uhatk[i] = unk[i] - (1/ak[i])*(-ro*((uik[i]*c) - (vik[i]*d)) + p)
            vhatk[i] = vnk[i] - (1/ak[i])*(-ro*((vik[i]*g) - (uik[i]*h)) + r)
            
        vmdotj[i] = ro*(uhatj[i]*dSxj[i] + vhatj[i]*dSyj[i])
        
    # The same internal face has opposite outward normals in adjacent volumes.
    vmdotk[0] = -vmdotj[3]
    vmdotk[1] = -vmdotj[0]
    vmdotk[2] = -vmdotj[1]
    vmdotk[3] = -vmdotj[2]
    
    for i in range(4):
        Vj[i] = np.sqrt(uhatj[i]**2 + vhatj[i]**2)
        
    Vk[0] = Vj[3]
    Vk[1] = Vj[0]
    Vk[2] = Vj[1]
    Vk[3] = Vj[2]
    
    for i in range(4):
        for m in range(4):
            chcu[i, m] = (ro*dSxj[i]*Nj[i, m]) + (ro*dSxk[i]*Nk[i, m])
            chcv[i, m] = (ro*dSyj[i]*Nj[i, m]) + (ro*dSyk[i]*Nk[i, m])
            
            if aj[i] != 0 and ak[i] != 0:  # Both denominators belong to the integration faces.
                chpu[i, m] = -((ro*dSxj[i]*dNdxj[i, m]/aj[i]) + (ro*dSxk[i]*dNdxk[i, m]/ak[i]))
                chpv[i, m] = -((ro*dSyj[i]*dNdyj[i, m]/aj[i]) + (ro*dSyk[i]*dNdyk[i, m]/ak[i]))
        
        if aj[i] != 0 and ak[i] != 0:
            dhcu[i] = (ro*dSxj[i]*Bj[i]/aj[i]) + (ro*dSxk[i]*Bk[i]/ak[i])
            dhcv[i] = (ro*dSyj[i]*wj[i]/aj[i]) + (ro*dSyk[i]*wk[i]/ak[i])
            
    result = (chcu, chcv, chpu, chpv, dhcu, dhcv, vmdotj, vmdotk,
              Vj, Vk, uhatj, uhatk, vhatj, vhatk)
    if include_flux_operator:
        # Complete the same face-flux formula with the solved nodal values.
        normal_x, normal_y = ro*dSxj[:, None], ro*dSyj[:, None]
        pressure_gradient = -(normal_x*dNdxj + normal_y*dNdyj)
        pressure_gradient = np.divide(
            pressure_gradient, aj[:, None], out=np.zeros_like(pressure_gradient),
            where=aj[:, None] != 0,
        )
        flux_operator = np.stack((pressure_gradient, normal_x*Nj, normal_y*Nj), axis=-1)
        return (*result, flux_operator)
    return result

def TRANS(ro, vsub, Dt, uol, vol, tol):
    """Build backward-Euler mass coefficients and previous-step sources.

    The diagonal of ct is rho * vsub / Dt. The source vectors ddu, ddv
    and ddt multiply that coefficient by the previous accepted values of
    U, V and T, respectively. The flow and temperature systems reuse the
    same mass coefficient (report pp. 20 and 23).
    """
    ct = np.zeros((4, 4))
    ddu = np.zeros(4)
    ddv = np.zeros(4)
    ddt = np.zeros(4)
    
    for ip in range(4):
        ddu[ip] = ((ro*vsub[ip])/Dt)*uol[ip]
        ddv[ip] = ((ro*vsub[ip])/Dt)*vol[ip]
        ddt[ip] = ((ro*vsub[ip])/Dt)*tol[ip]
        ct[ip, ip] = (ro*vsub[ip])/Dt
        
    return ct, ddu, ddv, ddt

def DIFUSS(mu, dNdxj, dNdxk, dNdyj, dNdyk, dSxj, dSxk, dSyj, dSyk):
    """Assemble the viscous diffusion matrix from the two internal faces.

    cd integrates minus mu times the gradient of each basis function
    dotted with the outward face vector. The temperature assembly scales
    cd by (K/Cp)/mu to use the thermal coefficient K/Cp (report Eq. (15)
    and p. 23).
    """
    cd = np.zeros((4, 4))
    for ip in range(4):
        for m in range(4):
            cd[ip, m] = -mu*((dNdxj[ip, m]*dSxj[ip]) + (dNdyj[ip, m]*dSyj[ip]) + 
                             (dNdxk[ip, m]*dSxk[ip]) + (dNdyk[ip, m]*dSyk[ip]))
    return cd

def UVMomentum(ro, Vj, Vk, L2dj, L2dk, mu, Dsj, Dsk, Cupwj, Cupwk,
               dNdxj, dNdxk, dNdyj, dNdyk, Nj, Nk, vmdotj, vmdotk):
    """Build PIS convection and its pressure coupling for momentum.

    Each face blends upstream and bilinear interpolation using its Peclet
    number and the ratio of squared upstream distance to squared diffusion
    length. The corrected mass flux weights the contribution. The matrix
    cc acts on velocity. The matrices cpu and cpv act on nodal pressure
    through the pressure-gradient term in the momentum
    interpolation (report Eqs. (16)-(17), pp. 20-23).
    """
    cc = np.zeros((4, 4))
    cpu = np.zeros((4, 4))
    cpv = np.zeros((4, 4))
    
    for ip in range(4):
        if L2dj[ip] != 0: Rj = Dsj[ip]*Dsj[ip]/L2dj[ip]
        else: Rj = 0
        
        if L2dk[ip] != 0: Rk = Dsk[ip]*Dsk[ip]/L2dk[ip]
        else: Rk = 0
        
        Pej = ro*Vj[ip]*Dsj[ip]/mu
        Pek = ro*Vk[ip]*Dsk[ip]/mu
        
        for m in range(4):
            denomj = Rj + Pej
            denomk = Rk + Pek
            
            termj = 0
            if denomj != 0:
                termj = vmdotj[ip]*((Pej/denomj)*Cupwj[ip, m] + (Rj/denomj)*Nj[ip, m])
                
            termk = 0
            if denomk != 0:
                termk = vmdotk[ip]*((Pek/denomk)*Cupwk[ip, m] + (Rk/denomk)*Nk[ip, m])
                
            cc[ip, m] = termj + termk
            
            term_u_j = 0
            term_v_j = 0
            if denomj != 0:
                common = vmdotj[ip]*((Dsj[ip]*Dsj[ip]/mu)/denomj)
                term_u_j = common * dNdxj[ip, m]
                term_v_j = common * dNdyj[ip, m]
                
            term_u_k = 0
            term_v_k = 0
            if denomk != 0:
                common = vmdotk[ip]*((Dsk[ip]*Dsk[ip]/mu)/denomk)
                term_u_k = common * dNdxk[ip, m]
                term_v_k = common * dNdyk[ip, m]
                
            cpu[ip, m] = term_u_j + term_u_k
            cpv[ip, m] = term_v_j + term_v_k
            
    return cc, cpu, cpv

def scalar_advection(face_fluxes):
    """Assemble donor-cell transport for the four oriented j-face mass fluxes.

    Each face joins local sub-control volumes i and (i + 1) modulo four.
    Its flux is positive out of i and enters the two rows with opposite signs.
    """
    matrix = np.zeros((4, 4))
    for i, flux in enumerate(face_fluxes):
        neighbor = (i + 1) % 4
        donor = i if flux >= 0 else neighbor
        matrix[i, donor] += flux
        matrix[neighbor, donor] -= flux
    return matrix


def PRESS(Nj, Nk, dSxj, dSxk, dSyj, dSyk):
    """Integrate the direct pressure term over the two internal faces.

    dpu and dpv are the pressure-force coefficients for the x- and
    y-momentum rows. The assembly adds them to the convection-related
    pressure coefficients from UVMomentum (report Eqs. (18)-(19)).
    """
    dpu = np.zeros((4, 4))
    dpv = np.zeros((4, 4))
    for ip in range(4):
        for m in range(4):
            dpu[ip, m] = (Nj[ip, m]*dSxj[ip] + Nk[ip, m]*dSxk[ip])
            dpv[ip, m] = (Nj[ip, m]*dSyj[ip] + Nk[ip, m]*dSyk[ip])
    return dpu, dpv

def vertical_port_weights(y, lower, upper):
    """Return the rows on a vertical port and their integration widths.

    Interfaces lie halfway between consecutive port nodes. The first
    and last control faces end at the physical port limits, so the
    widths sum to the port height even when a limit lies between nodes.
    """
    rows = np.flatnonzero((y >= lower) & (y <= upper))
    levels = y[rows].astype(float)
    edges = np.r_[lower, (levels[:-1] + levels[1:]) / 2, upper]
    return rows, np.diff(edges)


def scaled_flow_updates(current, previous, velocity_scale, pressure_scale):
    """Return dimensionless infinity norms of the velocity and pressure updates.

    The vectors contain interleaved P, U and V at each node. The velocity
    norm covers both velocity components. These measures track changes
    between nonlinear iterates at a fixed physical time.
    """
    changes = np.abs(current - previous).reshape(-1, 3)
    velocity_update = np.max(changes[:, 1:]) / velocity_scale
    pressure_update = np.max(changes[:, 0]) / pressure_scale
    if not np.isfinite(velocity_update) or not np.isfinite(pressure_update):
        raise FloatingPointError("The nonlinear flow iteration produced a non-finite update.")
    return velocity_update, pressure_update

def plot_streamlines(x, y, u, v, solid_elements):
    """Plot instantaneous streamlines over speed at the final time (report Fig. 6).

    The velocity arrays are indexed by y then x. The solid cell mask uses
    the same ordering and identifies the baffle excluded from the flow solve.
    """
    # Matplotlib requires uniformly spaced coordinates. Rebuild the axes
    # from their endpoints to avoid rounding in the float32 mesh coordinates.
    x = np.linspace(x[0], x[-1], x.size, dtype=float)
    y = np.linspace(y[0], y[-1], y.size, dtype=float)
    if solid_elements.any():
        # Split each plotting cell in two along each axis to place a masked
        # node inside each solid cell and keep shared fluid-wall nodes usable.
        solid_cells = solid_elements.reshape(y.size - 1, x.size - 1)
        refined_solid = solid_cells.repeat(2, axis=0).repeat(2, axis=1)
        neighbors = np.pad(refined_solid, 1, constant_values=True)
        solid_interior = (neighbors[:-1, :-1] & neighbors[:-1, 1:]
                          & neighbors[1:, :-1] & neighbors[1:, 1:])

        fine_x = np.linspace(x[0], x[-1], 2 * x.size - 1)
        fine_y = np.linspace(y[0], y[-1], 2 * y.size - 1)
        points = np.stack(np.meshgrid(fine_y, fine_x, indexing="ij"), axis=-1)
        interpolate = RegularGridInterpolator((y, x), np.stack((u, v), axis=-1))
        velocity = interpolate(points)
        x, y = fine_x, fine_y
        u = np.ma.array(velocity[..., 0], mask=solid_interior)
        v = np.ma.array(velocity[..., 1], mask=solid_interior)

    speed = np.hypot(u, v)
    fig, ax = plt.subplots(layout="constrained")
    contours = ax.contourf(x, y, speed, levels=32, cmap="turbo", corner_mask=False)
    fig.colorbar(contours, ax=ax, label="Speed (m/s)")
    if np.any(speed > 0):
        ax.streamplot(x, y, u, v, color="black", density=1.5, linewidth=0.65, arrowsize=0.7)
    ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), aspect="equal",
           xlabel="X (m)", ylabel="Y (m)", title="Final Flow Streamlines")


if __name__ == "__main__":
    print(" Amirkabir University of Technology")
    print(" Control-volume finite-element method presented by S.M.H. Karimian")
    print(" Converted to Python")
    
    # Cartesian mesh for the unit square cavity.
    H = 1.0
    W = 1.0
    Nx = 45
    Ny = 45
    Nnode = Nx * Ny
    Nelem = (Nx - 1) * (Ny - 1)
    
    print(f" Creating Grid using {Nx} * {Ny} points in X & Y direction respectively...")
    X, Y, Xm, Ym, x, y, x_st, y_st, icorn = Grid(Nx, Ny, Nnode, Nelem, H, W)
    Xm = Xm.astype(np.float32)
    Ym = Ym.astype(np.float32)
    
    # Geometry, outlet treatment, fluid properties and solver controls.
    print(" Which type of Cavity do you want to solve? ")
    q2 = input("Use cavitytype.jpg to select geometry a, b, c, d, e or f \n ").strip().lower()
    
    if q2 not in ('a', 'b', 'c', 'd', 'e', 'f'):
        raise SystemExit('Select a cavity geometry from a to f.')

    q3 = ''
    if q2 != 'f':
        print(" Which type of BC do you want to implement? ")
        print("BC type a (conservative pressure outlet with zero normal gradient of V) ")
        print("BC type b (Coupled outlet mass flux - zero normal gradient of U - prescribed P) ")
        q3 = input("Enter a or b \n ").strip().lower()
        if q3 not in ('a', 'b'):
            raise SystemExit('Select outlet type a or b.')
        
    Cp = 4181.0  # J/(kg K), converted from the report's 4.181 kJ/(kg K).
    K = 0.606  # W/(m K).
    try:
        ro = float(input(" Enter density (ro) \n "))
        mu = float(input(" Enter viscosity (mu) \n "))
        Uin = float(input(" Enter X-component of velocity (Uin) in boundary \n "))
        Vin = float(input(" Enter Y-component of velocity (Vin) in boundary \n "))
        Pin = float(input(" Enter Pressure (Pin) in boundary \n "))
        Tin = float(input(" Enter inlet/lid temperature relative to the solid walls, in K (Tin) \n "))
        
        Ntime = float(input(" Enter the desired time of solver (s) \n "))
        Dt = float(input(" Enter time step (Dt) \n "))
        Niter = int(input(" Enter the number of iteration in each time step \n "))
    except ValueError as error:
        raise SystemExit(f"Invalid solver input: {error}") from error

    if not np.isfinite([ro, mu, Uin, Vin, Pin, Tin, Ntime, Dt]).all():
        raise SystemExit("All solver inputs must be finite.")
    if min(ro, mu, Ntime, Dt) <= 0 or Niter < 1:
        raise SystemExit("Density, viscosity, duration, step size and iteration count must be positive.")
    if q2 == 'f' and Vin != 0:
        raise SystemExit("The closed cavity lid must have zero normal velocity.")
    Re = abs(Uin) * ro * H / mu

    tbl = H / 4
    center_column = (Nx - 1) // 2
    center_row = (Ny - 1) // 2
    element_rows, element_columns = np.divmod(np.arange(Nelem), Nx - 1)
    middle_strip = element_columns == center_column
    # One strip of cells represents the baffle on this Cartesian grid.
    if q2 == 'b':
        solid_elements = (element_rows == center_row) & (element_columns < center_column)
    elif q2 in ('a', 'c'):
        solid_elements = middle_strip & (Ym >= 2*tbl)
    elif q2 == 'd':
        solid_elements = middle_strip & (Ym <= 3*tbl)
    elif q2 == 'e':
        solid_elements = middle_strip & (Ym >= tbl) & (Ym <= 3*tbl)
    else:
        solid_elements = np.zeros(Nelem, dtype=bool)
    solid_nodes = np.unique(icorn[solid_elements])
    fluid_elements = np.flatnonzero(~solid_elements)

    Un = np.zeros(Nnode); Vn = np.zeros(Nnode)
    Ui = np.zeros(Nnode); Vi = np.zeros(Nnode)
    Uo = np.zeros(Nnode); Vo = np.zeros(Nnode)
    Fi = np.zeros(3 * Nnode); Fii = np.zeros(3 * Nnode)
    Pn = np.zeros(Nnode)
    Tn = np.zeros(Nnode); To = np.zeros(Nnode)
    
    # Initialize the flow and temperature fields at the prescribed boundaries.
    for i in range(Nnode):
        if q2 == 'a':
            if X[i] == 0:
                if Y[i] >= 3 * tbl:
                    Un[i] = Uin; Ui[i] = Uin; Uo[i] = Uin
                    Fi[(i*3) + 1] = Uin; Fii[(i*3) + 1] = Uin
                    
                    Vn[i] = Vin; Vi[i] = Vin; Vo[i] = Vin
                    Fi[(i*3) + 2] = Vin; Fii[(i*3) + 2] = Vin
                    
                    Tn[i] = Tin; To[i] = Tin
                    Pn[i] = Pin
                    Fi[(i*3)] = Pin; Fii[(i*3)] = Pin
            elif X[i] == W:
                if Y[i] >= 3 * tbl:
                    Pn[i] = Pin
                    Fi[(i*3)] = Pin; Fii[(i*3)] = Pin
        elif q2 == 'b':
            if X[i] == 0:
                if Y[i] >= 3 * tbl:
                    Un[i] = Uin; Ui[i] = Uin; Uo[i] = Uin
                    Fi[(i*3) + 1] = Uin; Fii[(i*3) + 1] = Uin
                    Vn[i] = Vin; Vi[i] = Vin; Vo[i] = Vin
                    Fi[(i*3) + 2] = Vin; Fii[(i*3) + 2] = Vin
                    Tn[i] = Tin; To[i] = Tin
                    Pn[i] = Pin
                    Fi[(i*3)] = Pin; Fii[(i*3)] = Pin
                elif Y[i] <= tbl:
                    Pn[i] = Pin
                    Fi[(i*3)] = Pin; Fii[(i*3)] = Pin
        elif q2 == 'c':
            if X[i] == 0:
                if Y[i] >= 3 * tbl:
                    Un[i] = Uin; Ui[i] = Uin; Uo[i] = Uin
                    Fi[(i*3) + 1] = Uin; Fii[(i*3) + 1] = Uin
                    Vn[i] = Vin; Vi[i] = Vin; Vo[i] = Vin
                    Fi[(i*3) + 2] = Vin; Fii[(i*3) + 2] = Vin
                    Tn[i] = Tin; To[i] = Tin
                    Pn[i] = Pin
                    Fi[(i*3)] = Pin; Fii[(i*3)] = Pin
            elif X[i] == W:
                if Y[i] <= tbl:
                    Pn[i] = Pin
                    Fi[(i*3)] = Pin; Fii[(i*3)] = Pin
        elif q2 == 'd':
            if X[i] == 0:
                if Y[i] >= 3 * tbl:
                    Un[i] = Uin; Ui[i] = Uin; Uo[i] = Uin
                    Fi[(i*3) + 1] = Uin; Fii[(i*3) + 1] = Uin
                    Vn[i] = Vin; Vi[i] = Vin; Vo[i] = Vin
                    Fi[(i*3) + 2] = Vin; Fii[(i*3) + 2] = Vin
                    Tn[i] = Tin; To[i] = Tin
                    Pn[i] = Pin
                    Fi[(i*3)] = Pin; Fii[(i*3)] = Pin
            elif X[i] == W:
                if Y[i] >= 3 * tbl:
                    Pn[i] = Pin
                    Fi[(i*3)] = Pin; Fii[(i*3)] = Pin
        elif q2 == 'e':
            if X[i] == 0:
                if Y[i] >= 3 * tbl:
                    Un[i] = Uin; Ui[i] = Uin; Uo[i] = Uin
                    Fi[(i*3) + 1] = Uin; Fii[(i*3) + 1] = Uin
                    Vn[i] = Vin; Vi[i] = Vin; Vo[i] = Vin
                    Fi[(i*3) + 2] = Vin; Fii[(i*3) + 2] = Vin
                    Tn[i] = Tin; To[i] = Tin
                    Pn[i] = Pin
                    Fi[(i*3)] = Pin; Fii[(i*3)] = Pin
                elif Y[i] <= tbl:
                    Pn[i] = Pin
                    Fi[(i*3)] = Pin; Fii[(i*3)] = Pin
        elif q2 == 'f':
            if Y[i] == H:
                Un[i] = Uin; Ui[i] = Uin; Uo[i] = Uin
                Fi[(i*3) + 1] = Uin; Fii[(i*3) + 1] = Uin
                Vn[i] = Vin; Vi[i] = Vin; Vo[i] = Vin
                Fi[(i*3) + 2] = Vin; Fii[(i*3) + 2] = Vin
                Tn[i] = Tin; To[i] = Tin
            if i == 0:
                Pn[i] = Pin
                Fi[(i*3)] = Pin; Fii[(i*3)] = Pin

    # Use the same baffle footprint for fluid cells and wall nodes.
    horizontal_wall = (Y == 0) | (Y == H)
    outer_nodes = np.flatnonzero(horizontal_wall | (X == 0) | (X == W))
    wall_nodes = np.union1d(outer_nodes, solid_nodes)
    # Integrate both ports over their physical opening lengths.
    if q2 != 'f':
        levels = Y[::Nx]
        inlet_rows, inlet_widths = vertical_port_weights(levels, 3*tbl, H)
        inlet_nodes = inlet_rows * Nx
        if q2 in ('a', 'd'):
            outlet_rows, outlet_widths = inlet_rows, inlet_widths
        else:
            outlet_rows, outlet_widths = vertical_port_weights(levels, 0, tbl)
        outlet_normal = -1 if q2 in ('b', 'e') else 1
        outlet_col = 0 if outlet_normal == -1 else Nx - 1
        outlet_nodes = outlet_rows * Nx + outlet_col
        wall_nodes = np.setdiff1d(wall_nodes, np.r_[inlet_nodes, outlet_nodes])
        inlet_corners = inlet_nodes[horizontal_wall[inlet_nodes]]
        Vn[inlet_corners] = Vi[inlet_corners] = Vo[inlet_corners] = 0
        Fi[3*inlet_corners+2] = Fii[3*inlet_corners+2] = 0
    else:
        lid_nodes = np.flatnonzero((Y == H) & (X != 0) & (X != W))

    # Fixed reference scales keep the stopping test independent of the pressure datum.
    # Use one input velocity unit when the inlet or lid is stationary.
    velocity_scale = np.hypot(Uin, Vin) or 1.0
    # Include inertial and viscous pressure scales for both high and low Re.
    pressure_scale = ro * velocity_scale**2 + mu * velocity_scale / min(H, W)
    iteration_tolerance = 1e-4

    current_time = 0.0
    itime = 0

    while current_time < Ntime:
        step_end = min((itime + 1) * Dt, Ntime)
        if Ntime - step_end <= 8 * np.spacing(Ntime):
            step_end = Ntime
        step_dt = step_end - current_time
        print(f"time = {step_end:.12g}")
        To = np.copy(Tn)  # Hold previous-step temperature fixed during assembly.
        
        for iiter in range(1, Niter + 1):
            start_time = time.time()
            print(f"iteration = {iiter}")
            
            thermal_elements = []
            
            A = sp.lil_matrix((3 * Nnode, 3 * Nnode))
            B = np.zeros(3 * Nnode)
            
            Fii = np.copy(Fi)
            
            for ielem in fluid_elements:
                # Gather this element's geometry and nodal fields.
                il = icorn[ielem, :]
                xl = X[il]
                yl = Y[il]
                unl = Un[il]
                vnl = Vn[il]
                pnl = Pn[il]
                uil = Ui[il]
                vil = Vi[il]
                Vil = np.sqrt(uil**2 + vil**2)
                uol = Uo[il]
                vol = Vo[il]
                tol = To[il]
                
                # Interpolate current and lagged velocity components to the j faces.
                sm_j = np.array([0, -0.5, 0, 0.5])
                tm_j = np.array([0.5, 0, -0.5, 0])
                Nj = Bi_linear(sm_j, tm_j)
                
                unj = np.dot(Nj, unl)
                
                uij = np.dot(Nj, uil)
                
                vnj = np.dot(Nj, vnl)
                
                vij = np.dot(Nj, vil)
                
                Vj_mag = np.dot(Nj, Vil)
                
                # Evaluate the paired k faces in local sub-control-volume order.
                sm_k = np.array([0.5, 0, -0.5, 0])
                tm_k = np.array([0, 0.5, 0, -0.5])
                Nk = Bi_linear(sm_k, tm_k)
                
                unk = np.dot(Nk, unl)
                
                uik = np.dot(Nk, uil)
                
                vnk = np.dot(Nk, vnl)
                
                vik = np.dot(Nk, vil)
                
                Vk_mag = np.dot(Nk, Vil)
                
                # Evaluate basis gradients on the internal faces.
                dNdxj, dNdyj, Jacob = DNDXY(sm_j, tm_j, xl, yl)
                Jacob = np.abs(Jacob)
                
                dNdxk, dNdyk, _ = DNDXY(sm_k, tm_k, xl, yl)
                
                # Use the Jacobian determinant to obtain each sub-control-volume area.
                sm_sub = np.array([0.5, -0.5, -0.5, 0.5])
                tm_sub = np.array([0.5, 0.5, -0.5, -0.5])
                _, _, vsub = DNDXY(sm_sub, tm_sub, xl, yl)
                vsub = np.abs(vsub)
                
                # Compute the squared diffusion length for the face correction.
                Dx = np.zeros(4); Dy = np.zeros(4)
                L2dj = np.zeros(4); L2dk = np.zeros(4)
                
                for i in range(4):
                    Dy[i] = np.sqrt((x[ielem, i] - Xm[ielem])**2 + (y[ielem, i] - Ym[ielem])**2)
                    if Dy[i] != 0: Dx[i] = Jacob[i]/Dy[i]
                    else: Dx[i] = 0
                    
                    if Dx[i] != 0 and Dy[i] != 0:
                        L2dj[i] = 1/((2/(Dx[i])**2) + (8/(3*(Dy[i]**2))))
                    else:
                        L2dj[i] = 0
                        
                L2dk[0] = L2dj[3]
                L2dk[1] = L2dj[0]
                L2dk[2] = L2dj[1]
                L2dk[3] = L2dj[2]
                
                # Outward area-vector components for flux integration.
                dSxj, dSxk, dSyj, dSyk = dS(x[ielem, :], y[ielem, :], Xm, Ym, ielem)
                
                # Recover upwind edge intersections and distances for PIS.
                Cupwj, px_upw, py_upw = Upwind(unj, vnj, x_st[ielem, :], y_st[ielem, :], xl, yl)
                
                Cupwk = np.zeros((4, 4))
                Cupwk[0, :] = Cupwj[3, :]
                Cupwk[1, :] = Cupwj[0, :]
                Cupwk[2, :] = Cupwj[1, :]
                Cupwk[3, :] = Cupwj[2, :]
                
                Dsj = np.zeros(4); Dsk = np.zeros(4)
                for i in range(4):
                    if i == 0: j=0; k=3
                    elif i == 1: j=1; k=0
                    elif i == 2: j=2; k=1
                    elif i == 3: j=3; k=2
                    
                    Dsj[i] = np.sqrt((x_st[ielem, j] - px_upw[j])**2 + (y_st[ielem, j] - py_upw[j])**2)
                    Dsk[i] = np.sqrt((x_st[ielem, k] - px_upw[k])**2 + (y_st[ielem, k] - py_upw[k])**2)
                    
                # Form continuity rows and the advecting mass fluxes.
                (chcu, chcv, chpu, chpv, dhcu, dhcv, vmdotj, vmdotk,
                 Vj_mag, Vk_mag, _, _, _, _, flux_operator) = UVHAT(
                    ro, mu, Dsj, Dsk, L2dj, L2dk, dNdxj, dNdxk, dNdyj, dNdyk,
                    uij, uik, vij, vik, Nj, Nk, dSxj, dSxk, dSyj, dSyk, Vj_mag, Vk_mag,
                    pnl, unj, unk, vnj, vnk, uil, vil, include_flux_operator=True,
                )
                          
                # Form transient, diffusion, convection and pressure terms.
                ct, ddu, ddv, ddt = TRANS(ro, vsub, step_dt, uol, vol, tol)
                cd = DIFUSS(mu, dNdxj, dNdxk, dNdyj, dNdyk, dSxj, dSxk, dSyj, dSyk)
                cc, cpu, cpv = UVMomentum(ro, Vj_mag, Vk_mag, L2dj, L2dk, mu, Dsj, Dsk, Cupwj, Cupwk,
                                          dNdxj, dNdxk, dNdyj, dNdyk, Nj, Nk, vmdotj, vmdotk)
                dpu, dpv = PRESS(Nj, Nk, dSxj, dSxk, dSyj, dSyk)
                
                # Assemble the coupled flow matrix in nodal P, U, V order.
                for j in range(4):
                    jj = il[j] * 3
                    
                    for k in range(4):
                        kk = il[k] * 3
                        
                        # Continuity is followed by the x- and y-momentum rows.
                        
                        A[jj+0, kk+0] += chpu[j, k] + chpv[j, k]
                        A[jj+0, kk+1] += chcu[j, k]             
                        A[jj+0, kk+2] += chcv[j, k]             
                        
                        A[jj+1, kk+0] += cpu[j, k] + dpu[j, k]
                        A[jj+1, kk+1] += cd[j, k] + cc[j, k]
                        
                        A[jj+2, kk+0] += cpv[j, k] + dpv[j, k]
                        A[jj+2, kk+2] += cd[j, k] + cc[j, k]
                        
                    A[jj+1, jj+1] += ct[j, j]
                    A[jj+2, jj+2] += ct[j, j]
                    
                    # Eq. (2) puts the velocity correction on the left of continuity.
                    B[jj] -= dhcu[j] + dhcv[j]
                    B[jj+1] += ddu[j]
                    B[jj+2] += ddv[j]
                    
                thermal_elements.append(
                    (il, ct + ((K/Cp)/mu)*cd, ddt, vmdotj, flux_operator)
                )

            # Impose inlet, outlet and solid-wall conditions after assembly.
            def set_dirichlet(idx, val, matrix, rhs):
                """Replace the row with a prescribed value for its own unknown."""
                matrix[idx, :] = 0
                matrix[idx, idx] = 1
                rhs[idx] = val

            for node in wall_nodes:
                set_dirichlet(3*node+1, 0, A, B)
                set_dirichlet(3*node+2, 0, A, B)

            if q2 == 'f':
                set_dirichlet(0, Pin, A, B)
                for node in lid_nodes:
                    set_dirichlet(3*node+1, Uin, A, B)
            else:
                for node in inlet_nodes:
                    set_dirichlet(3*node+1, Uin, A, B)
                    set_dirichlet(3*node+2, 0 if horizontal_wall[node] else Vin, A, B)

                B[3*inlet_nodes] += ro * inlet_widths * Uin
                for node, width in zip(outlet_nodes, outlet_widths):
                    pressure = 3*node
                    u = pressure + 1
                    v = pressure + 2
                    # Keep the local continuity row and include outward mass flux.
                    A[pressure, u] += ro * width * outlet_normal
                    # Prescribe pressure and copy V (a) or U (b) from the
                    # adjacent interior node, including at port endpoints.
                    extrapolated = v if q3 == 'a' else u
                    continuity = u if q3 == 'a' else v
                    A[continuity, :] = A[pressure, :]
                    B[continuity] = B[pressure]
                    set_dirichlet(pressure, Pin, A, B)
                    set_dirichlet(extrapolated, 0, A, B)
                    A[extrapolated, extrapolated - 3*outlet_normal] = -1

            # Solve the current linearization of the coupled flow system.
            A_csr = A.tocsr()
            Fi = spla.spsolve(A_csr, B)
            
            # Keep the current solution and the lagged velocity used by the linearization.
            for i in range(Nnode):
                Pn[i] = Fi[i*3]
                Un[i] = Fi[i*3+1]
                Vn[i] = Fi[i*3+2]
                Ui[i] = Fii[i*3+1]
                Vi[i] = Fii[i*3+2]
                
            velocity_update, pressure_update = scaled_flow_updates(
                Fi, Fii, velocity_scale, pressure_scale
            )
            print(f"Scaled iterate changes: velocity={velocity_update:.6e}, "
                  f"pressure={pressure_update:.6e}")

            if max(velocity_update, pressure_update) <= iteration_tolerance:
                print(f"Flow iterations converged at time {step_end:g} "
                      f"after {iiter} iterations.")
                break
        else:
            print(f"Warning: Flow iterations reached the limit ({Niter}) at time {step_end:g} "
                  f"before meeting the tolerance ({iteration_tolerance:.0e}). "
                  "Advancing with the last iterate.")

        # Evaluate the final linearized continuity flux at the accepted
        # flow iterate so the scalar assembly uses the same mass flux.
        flow_change = (Fi - Fii).reshape(-1, 3)
        AT = sp.lil_matrix((Nnode, Nnode))
        BT = np.zeros(Nnode)
        for nodes, diffusion_and_time, rhs, old_flux, operator in thermal_elements:
            accepted_flux = old_flux + np.einsum("fnp,np->f", operator, flow_change[nodes])
            C = diffusion_and_time + scalar_advection(accepted_flux)
            for local_row, row in enumerate(nodes):
                for local_col, col in enumerate(nodes):
                    AT[row, col] += C[local_row, local_col]
                BT[row] += rhs[local_row]

        # Use the final velocity iterate as history for the next time step.
        Uo = np.copy(Un)
        Vo = np.copy(Vn)
        
        # Impose wall and inlet temperatures, keeping outlet energy rows active.
        if q2 == 'f':
            for i in np.flatnonzero((Y == 0) | (Y == H) | (X == 0) | (X == W)):
                set_dirichlet(i, Tin if Y[i] == H else 0, AT, BT)
        else:
            for i in wall_nodes:
                set_dirichlet(i, 0, AT, BT)
            for i in inlet_nodes:
                set_dirichlet(i, Tin, AT, BT)

            # Outflow carries the local scalar. Backflow uses the inlet value.
            # The outlet diffusion flux is zero.
            for i, width in zip(outlet_nodes, outlet_widths):
                flux = ro * outlet_normal * Un[i] * width
                if flux >= 0:
                    AT[i, i] += flux
                else:
                    BT[i] -= flux * Tin

        AT_csr = AT.tocsr()
        Tn = spla.spsolve(AT_csr, BT)
        if not np.isfinite(Tn).all():
            raise FloatingPointError(f'The temperature solve at time {step_end:g} was non-finite.')
        
        # Optional Tecplot point export for each accepted step (disabled).
        """outlet_tag = f"-outlet-{q3}" if q3 else ""
        filename = f"Re={Re:g}-Grid={Nx}x{Ny}-case-{q2}{outlet_tag}-step={itime+1}.dat"
        with open(filename, "w", encoding="utf-8") as output:
            output.write('VARIABLES = "X", "Y", "U", "V", "Vbar", "P", "T_rel"\n')
            output.write(f"ZONE I={Nx}, J={Ny}, DATAPACKING=POINT, SOLUTIONTIME={step_end:.12g}\n")
            np.savetxt(output, np.column_stack((X, Y, Un, Vn, np.hypot(Un, Vn), Pn, Tn)), fmt="%.9g")"""

        current_time = step_end
        itime += 1
        
    # Reshape nodal fields in mesh order for plotting the final solution.
    U_contour = np.zeros((Ny, Nx))
    V_contour = np.zeros((Ny, Nx))
    T_contour = np.zeros((Ny, Nx))
    X_contour = np.zeros((Ny, Nx))
    Y_contour = np.zeros((Ny, Nx))
    
    l = 0
    for j in range(Ny):
        for i in range(Nx):
            U_contour[j, i] = Un[l]
            V_contour[j, i] = Vn[l]
            T_contour[j, i] = Tn[l]
            X_contour[j, i] = X[l]
            Y_contour[j, i] = Y[l]
            l += 1
            
    plt.figure()
    plt.contourf(X_contour, Y_contour, T_contour, 100)
    plt.colorbar()
    plt.title("Temperature Contour")
    
    plt.figure()
    plt.quiver(X, Y, Un, Vn)
    plt.title("Velocity Quiver")

    plot_streamlines(X_contour[0, :], Y_contour[:, 0], U_contour, V_contour, solid_elements)
    plt.show()

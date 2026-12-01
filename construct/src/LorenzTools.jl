"""
    LorenzTools

Basic numerical tools for the Lorenz system

    x' = sigma (y - x),   y' = r x - y - x z,   z' = x y - b z.

The module contains a fixed-step RK4 integrator with an optional
variational equation, the equilibria and the linearization at the
origin, crossings of horizontal planes, Newton shooting for the
periodic orbit around `Q_+`, and the unstable manifold of the origin.
All computations are in `Float64` arithmetic. They are used only for
the construction of the block and for figures, not in the proof.
"""
module LorenzTools

using LinearAlgebra
using StaticArrays

export LorenzParams, lorenz, lorenz_jac, rk4_step, flow, flow_var,
       equilibria, origin_eigen, find_po,
       po_trajectory, unstable_manifold_origin,
       cross_section

###############################################################################
#                                                                             #
#   Vector field and integrators                                              #
#                                                                             #
###############################################################################

"""
    LorenzParams(sigma, b, r)
    LorenzParams(; sigma=10.0, b=8/3, r=22.0)

The parameters of the Lorenz system.
"""
struct LorenzParams
    sigma::Float64
    b::Float64
    r::Float64
end
LorenzParams(; sigma=10.0, b=8/3, r=22.0) = LorenzParams(sigma, b, r)

"""
    lorenz(x, p) -> SVector{3,Float64}

The Lorenz vector field at `x`.
"""
@inline function lorenz(x::SVector{3,Float64}, p::LorenzParams)
    SVector(p.sigma*(x[2]-x[1]), p.r*x[1]-x[2]-x[1]*x[3], x[1]*x[2]-p.b*x[3])
end

"""
    lorenz_jac(x, p) -> SMatrix{3,3,Float64}

The Jacobian matrix of the Lorenz vector field at `x`.
"""
@inline function lorenz_jac(x::SVector{3,Float64}, p::LorenzParams)
    @SMatrix [-p.sigma  p.sigma  0.0;
              p.r-x[3]  -1.0    -x[1];
              x[2]       x[1]   -p.b]
end

"""
    rk4_step(x, p, h)

One classical Runge-Kutta step of size `h` from `x`.
"""
@inline function rk4_step(x, p::LorenzParams, h)
    k1 = lorenz(x, p)
    k2 = lorenz(x + 0.5h*k1, p)
    k3 = lorenz(x + 0.5h*k2, p)
    k4 = lorenz(x + h*k3, p)
    return x + (h/6)*(k1 + 2k2 + 2k3 + k4)
end

"""
    flow(x, p, T; h=1e-3)

Integrate from `x` for the time `T`.

The time `T` may be negative. The integration uses RK4 steps of size at
most `h`, and the function returns the end point.
"""
function flow(x::SVector{3,Float64}, p::LorenzParams, T; h=1e-3)
    #
    # Integrate the Lorenz system
    #

    n = max(1, ceil(Int, abs(T)/h))
    hh = T/n
    for _ in 1:n
        x = rk4_step(x, p, hh)
    end
    return x
end

# Right-hand side of the variational equation: The vector field, and the
# derivative of the fundamental matrix M

function _rhs_var(x, M, p)
    return lorenz(x, p), lorenz_jac(x, p)*M
end

"""
    flow_var(x, p, T; h=1e-3) -> (xT, M)

Integrate the Lorenz system together with its variational equation.

The function returns the end point `xT` and the fundamental matrix
`M = d phi_T / dx`, computed with RK4 on the 12-dimensional system.
"""
function flow_var(x::SVector{3,Float64}, p::LorenzParams, T; h=1e-3)
    #
    # Integrate the variational equation
    #

    n = max(1, ceil(Int, abs(T)/h))
    hh = T/n
    M = SMatrix{3,3,Float64}(I)
    for _ in 1:n
        k1x, k1M = _rhs_var(x, M, p)
        k2x, k2M = _rhs_var(x + 0.5hh*k1x, M + 0.5hh*k1M, p)
        k3x, k3M = _rhs_var(x + 0.5hh*k2x, M + 0.5hh*k2M, p)
        k4x, k4M = _rhs_var(x + hh*k3x, M + hh*k3M, p)
        x = x + (hh/6)*(k1x + 2k2x + 2k3x + k4x)
        M = M + (hh/6)*(k1M + 2k2M + 2k3M + k4M)
    end
    return x, M
end

###############################################################################
#                                                                             #
#   Equilibria, sections, and periodic orbits                                 #
#                                                                             #
###############################################################################

"""
    equilibria(p) -> (O, Cplus, Cminus)

The three equilibria of the Lorenz system.

These are the origin `O` and the two equilibria `Cplus` and `Cminus`
(called `Q_+` and `Q_-` in the paper) in the plane `z = r-1`.
"""
function equilibria(p::LorenzParams)
    #
    # Equilibria of the Lorenz system
    #

    c = sqrt(p.b*(p.r-1))
    return SVector(0.0,0,0), SVector(c, c, p.r-1), SVector(-c, -c, p.r-1)
end

"""
    origin_eigen(p) -> (vals, vecs)

Eigenvalues and eigenvectors of the linearization at the origin.

The real eigenvalues are sorted in descending order, i.e., unstable,
weak stable, and strong stable, and the columns of `vecs` are the
matching eigenvectors.
"""
function origin_eigen(p::LorenzParams)
    #
    # Linearization at the origin
    #

    J = Matrix(lorenz_jac(SVector(0.0,0,0), p))
    E = eigen(J)
    idx = sortperm(real.(E.values), rev=true)
    return real.(E.values[idx]), real.(E.vectors[:, idx])
end

"""
    cross_section(x0, p, zs; dir=1, h=1e-3, tmax=50.0) -> (point, time)

Integrate from `x0` until the next crossing of the plane `z = zs`.

Only crossings with `sign(z') = dir` count. The crossing is located by
a few Newton steps on the step size. The function returns the crossing
point and the time, or `(nothing, tmax)` if there is no crossing up to
the time `tmax`.
"""
function cross_section(x0, p::LorenzParams, zs; dir=1, h=1e-3, tmax=50.0)
    #
    # Next crossing of a horizontal plane
    #

    x = x0
    t = 0.0
    g(x) = x[3] - zs
    gprev = g(x)
    while t < tmax
        xn = rk4_step(x, p, h)
        gn = g(xn)
        if gprev != 0 && sign(gprev) != sign(gn) && sign(gn - gprev) == dir

            # Crossing within this step: Refine the step size s by Newton

            s = h * gprev/(gprev - gn)
            for _ in 1:6
                xs = rk4_step(x, p, s)
                s -= g(xs) / lorenz(xs, p)[3]
            end
            return rk4_step(x, p, s), t + s
        end
        x = xn
        gprev = gn
        t += h
    end
    return nothing, tmax
end

"""
    find_po(xguess, Tguess, p; h=1e-3, tol=1e-11, maxit=40) -> (x0, T, M)

Find the periodic orbit through a point of the plane `z = r-1`.

The function uses Newton shooting with the unknowns `(x, y, T)`, where
the point `(x, y, r-1)` lies in the plane through the equilibria. It
returns the point `x0` of the orbit in the plane, the period `T`, and
the monodromy matrix `M`.
"""
function find_po(xg::SVector{3,Float64}, Tg, p::LorenzParams; h=1e-3, tol=1e-11, maxit=40)
    #
    # Newton shooting for a periodic orbit
    #

    zs = p.r - 1
    x0 = SVector(xg[1], xg[2], zs)
    T = Tg
    for it in 1:maxit
        xT, M = flow_var(x0, p, T; h=h)
        F = xT - x0
        if norm(F) < tol
            return x0, T, M
        end

        # Newton step for F(x, y, T) = phi_T(x, y, zs) - (x, y, zs)

        f = lorenz(xT, p)
        Jm = hcat(M[:,1] - SVector(1.0,0,0), M[:,2] - SVector(0.0,1,0), f)
        d = Jm \ (-F)
        x0 = SVector(x0[1]+d[1], x0[2]+d[2], zs)
        T += d[3]
    end
    error("find_po: no convergence (r=$(p.r))")
end

"""
    po_trajectory(x0, T, p; n=400, h=1e-3) -> Vector

The `n+1` points at the times `kT/n`, `k = 0, ..., n`, along an orbit.
"""
function po_trajectory(x0, T, p::LorenzParams; n=400, h=1e-3)
    #
    # Points along a periodic orbit
    #

    pts = Vector{SVector{3,Float64}}(undef, n+1)
    x = x0
    pts[1] = x
    for k in 1:n
        x = flow(x, p, T/n; h=h)
        pts[k+1] = x
    end
    return pts
end

"""
    unstable_manifold_origin(p; sgn=1, eps=1e-6, T=8.0, n=2000, h=1e-3) -> Vector

A branch of the unstable manifold of the origin.

The branch starts at `sgn*eps*v_u`, where `v_u` is the unstable
eigenvector, and is sampled at the `n+1` times `kT/n`.
"""
function unstable_manifold_origin(p::LorenzParams; sgn=1, eps=1e-6, T=8.0, n=2000, h=1e-3)
    #
    # Branch of the unstable manifold of the origin
    #

    vals, vecs = origin_eigen(p)
    v = SVector{3}(vecs[:,1] ./ norm(vecs[:,1]))
    x = sgn*eps*v
    pts = [x]
    for _ in 1:n
        x = flow(x, p, T/n; h=h)
        push!(pts, x)
    end
    return pts
end

end # module

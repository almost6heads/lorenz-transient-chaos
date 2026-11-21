module LorenzTools
#
# Basic numerical tools for the Lorenz system
#
#   x' = sigma (y - x),  y' = r x - y - x z,  z' = x y - b z
#
# RK4 integrator (fixed step) with optional variational equation,
# equilibria, Floquet multipliers, shooting for periodic orbits
# around C+, continuation in r, and manifolds of the origin.
#
# Everything here is project code (not part of ConleyDynamics).

using LinearAlgebra
using StaticArrays

export LorenzParams, lorenz, lorenz_jac, rk4_step, flow, flow_var,
       equilibria, origin_eigen, find_po, continue_po, floquet,
       po_trajectory, unstable_manifold_origin, stable_manifold_origin,
       cross_section

struct LorenzParams
    sigma::Float64
    b::Float64
    r::Float64
end
LorenzParams(; sigma=10.0, b=8/3, r=22.0) = LorenzParams(sigma, b, r)

@inline function lorenz(x::SVector{3,Float64}, p::LorenzParams)
    SVector(p.sigma*(x[2]-x[1]), p.r*x[1]-x[2]-x[1]*x[3], x[1]*x[2]-p.b*x[3])
end

@inline function lorenz_jac(x::SVector{3,Float64}, p::LorenzParams)
    @SMatrix [-p.sigma  p.sigma  0.0;
              p.r-x[3]  -1.0    -x[1];
              x[2]       x[1]   -p.b]
end

@inline function rk4_step(x, p::LorenzParams, h)
    k1 = lorenz(x, p)
    k2 = lorenz(x + 0.5h*k1, p)
    k3 = lorenz(x + 0.5h*k2, p)
    k4 = lorenz(x + h*k3, p)
    return x + (h/6)*(k1 + 2k2 + 2k3 + k4)
end

"""
    flow(x, p, T; h=1e-3)

Integrate from `x` for time `T` (negative allowed) with RK4 steps of
size at most `h`. Returns the end point.
"""
function flow(x::SVector{3,Float64}, p::LorenzParams, T; h=1e-3)
    n = max(1, ceil(Int, abs(T)/h))
    hh = T/n
    for _ in 1:n
        x = rk4_step(x, p, hh)
    end
    return x
end

function _rhs_var(x, M, p)
    return lorenz(x, p), lorenz_jac(x, p)*M
end

"""
    flow_var(x, p, T; h=1e-3) -> (xT, M)

State and fundamental matrix M = d phi_T / dx (RK4 on the 12-dim system).
"""
function flow_var(x::SVector{3,Float64}, p::LorenzParams, T; h=1e-3)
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

"""
    equilibria(p) -> (O, Cplus, Cminus)
"""
function equilibria(p::LorenzParams)
    c = sqrt(p.b*(p.r-1))
    return SVector(0.0,0,0), SVector(c, c, p.r-1), SVector(-c, -c, p.r-1)
end

"""
    origin_eigen(p) -> (vals, vecs)

Real eigenvalues of the linearization at the origin sorted descending
(unstable, weak stable, strong stable) and the matching eigenvectors.
"""
function origin_eigen(p::LorenzParams)
    J = Matrix(lorenz_jac(SVector(0.0,0,0), p))
    E = eigen(J)
    idx = sortperm(real.(E.values), rev=true)
    return real.(E.values[idx]), real.(E.vectors[:, idx])
end

"""
    cross_section(x0, p, zs; dir=1, h=1e-3, tmax=50)

Integrate from x0 until the next crossing of the plane z = zs with
sign(z') = dir. Returns (point, time) or (nothing, tmax).
"""
function cross_section(x0, p::LorenzParams, zs; dir=1, h=1e-3, tmax=50.0)
    x = x0
    t = 0.0
    g(x) = x[3] - zs
    gprev = g(x)
    while t < tmax
        xn = rk4_step(x, p, h)
        gn = g(xn)
        if gprev != 0 && sign(gprev) != sign(gn) && sign(gn - gprev) == dir
            s = h * gprev/(gprev - gn)
            for _ in 1:6
                xs = rk4_step(x, p, s)
                s -= g(xs) / lorenz(xs, p)[3]
            end
            return rk4_step(x, p, s), t + s
        end
        x = xn; gprev = gn; t += h
    end
    return nothing, tmax
end

"""
    find_po(xguess, Tguess, p; h, tol, maxit) -> (x0, T, M)

Newton shooting for a periodic orbit through (x, y, zs), zs = r-1 (the
plane through the equilibria). Unknowns (x, y, T); M is the monodromy.
"""
function find_po(xg::SVector{3,Float64}, Tg, p::LorenzParams; h=1e-3, tol=1e-11, maxit=40)
    zs = p.r - 1
    x0 = SVector(xg[1], xg[2], zs)
    T = Tg
    for it in 1:maxit
        xT, M = flow_var(x0, p, T; h=h)
        F = xT - x0
        if norm(F) < tol
            return x0, T, M
        end
        f = lorenz(xT, p)
        Jm = hcat(M[:,1] - SVector(1.0,0,0), M[:,2] - SVector(0.0,1,0), f)
        d = Jm \ (-F)
        x0 = SVector(x0[1]+d[1], x0[2]+d[2], zs)
        T += d[3]
    end
    error("find_po: no convergence (r=$(p.r))")
end

"""
    floquet(M) -> eigenvalues of M sorted by modulus (descending)
"""
function floquet(M)
    v = eigvals(Matrix(M))
    return v[sortperm(abs.(v), rev=true)]
end

"""
    continue_po(r0, r1, dr, xguess, Tguess; sigma, b, h)

Natural continuation in r from r0 down to r1 (step dr>0).
Returns vector of NamedTuples (r, x0, T, mult).
"""
function continue_po(r0, r1, dr, xg, Tg; sigma=10.0, b=8/3, h=1e-3)
    out = NamedTuple[]
    x, T = xg, Tg
    for r in r0:-abs(dr):r1
        p = LorenzParams(sigma, b, r)
        x0, Tn, M = find_po(SVector(x[1], x[2], r-1), T, p; h=h)
        push!(out, (r=r, x0=x0, T=Tn, mult=floquet(M)))
        x, T = x0, Tn
    end
    return out
end

"""
    po_trajectory(x0, T, p; n=400, h=1e-3)

n+1 points along the orbit (both ends included).
"""
function po_trajectory(x0, T, p::LorenzParams; n=400, h=1e-3)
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
    unstable_manifold_origin(p; sgn=1, eps=1e-6, T=8, n=2000)

Branch of W^u(0) starting at sgn*eps*v_u, sampled at n+1 times.
"""
function unstable_manifold_origin(p::LorenzParams; sgn=1, eps=1e-6, T=8.0, n=2000, h=1e-3)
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

"""
    stable_manifold_origin(p; ntheta=120, eps=1e-3, T=1.2, nt=120)

Mesh of W^s(0): backward integration of a small circle in the stable
eigenplane. Returns a vector of rings (each a vector of points).
"""
function stable_manifold_origin(p::LorenzParams; ntheta=120, eps=1e-3, T=1.2, nt=120, h=5e-4)
    vals, vecs = origin_eigen(p)
    e1 = SVector{3}(vecs[:,2]); e2 = SVector{3}(vecs[:,3])
    rings = Vector{Vector{SVector{3,Float64}}}()
    pts = [eps*(cos(th)*e1 + sin(th)*e2) for th in range(0, 2pi, length=ntheta+1)]
    push!(rings, copy(pts))
    for k in 1:nt
        for j in eachindex(pts)
            pts[j] = flow(pts[j], p, -T/nt; h=h)
        end
        push!(rings, copy(pts))
    end
    return rings
end

end # module

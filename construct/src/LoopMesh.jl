module LoopMesh
#
# Flow-adapted mesh of a ring block around the periodic orbit Gamma_P of the
# Lorenz system (project code, builds on LorenzTools).
#
# Setting. Sigma = {z = r-1, zdot < 0}. The first return map F contracts onto
# an invariant curve Lambda (parametrised by y, c(y) = (xR(y), y, r-1)). The
# 1D map f(y) = y-coordinate of F(c(y)) is expanding near the fixed point.
# Ring mesh: slice a = i (sigma_i = i/I), column b = j. With window
# W = [ylo, yhi] and preimage window f^{-1}(W) (strictly smaller),
#     label  y_ij = (1-sigma_i) yhat_j + sigma_i f^{-1}(yhat_j),
#     point  X_ij = phi_{sigma_i T(y_ij)}( c(y_ij) )      (X_0j = c(yhat_j)),
# so that the last slab ends exactly on the first slice (closure), the
# u-sides are exit faces (window shrinks in label space) and the s-sides
# (offset +-h0 along the surface normal) are entrance faces (contraction).

using LinearAlgebra, StaticArrays, Interpolations
using ..LorenzTools

export LambdaCurve, build_lambda, ret_map, fmap, fpre, ring_vertex_coords, return_time, find_ystar,
       flux_profile, optimal_schedule, tube_flux_profile, tube_vertex_coords, adaptive_uvals

struct LambdaCurve
    p::LorenzParams
    zs::Float64
    ys::Vector{Float64}
    xs::Vector{Float64}
    Ts::Vector{Float64}
    xR
    Tint
    x0::SVector{3,Float64}      # Gamma_P crossing
    Tper::Float64
end

"""
    ret_map(p, q; h) -> (F(q), T(q))

First return of q in Sigma = {z=r-1} (downward) after leaving the plane.
"""
function ret_map(p::LorenzParams, q::SVector{3,Float64}; h=1e-3, tmax=60.0)
    zs = p.r - 1
    q1 = flow(q, p, 0.02; h=h)
    xr, t = cross_section(q1, p, zs; dir=-1, h=h, tmax=tmax)
    xr === nothing && return nothing, Inf
    return xr, t + 0.02
end

"""
    build_lambda(p, x0, Tper; smin, smax, ns, h)

Sample the invariant curve Lambda as F(l(s)), l(s) = s*(x0x, x0y, zs)
(a transversal line through the fixed point of F), sorted by y.
"""
function build_lambda(p::LorenzParams, x0::SVector{3,Float64}, Tper; smin=0.2, smax=1.8, ns=800, h=5e-4)
    zs = p.r - 1
    ss = exp.(range(log(smin), log(smax), length=ns))      # log-spaced: resolves the tail near the z-axis
    ys = Float64[]; xs = Float64[]; Ts = Float64[]
    for s in ss
        F, T = ret_map(p, SVector(s*x0[1], s*x0[2], zs); h=h)
        F === nothing && continue
        push!(ys, F[2]); push!(xs, F[1]); push!(Ts, T)
    end
    o = sortperm(ys); ys = ys[o]; xs = xs[o]; Ts = Ts[o]
    keep = [true; diff(ys) .> 1e-9]
    ys = ys[keep]; xs = xs[keep]; Ts = Ts[keep]
    # return times of the curve points c(y) themselves (not of the line points)
    Ts = [ret_map(p, SVector(xs[k], ys[k], zs); h=h)[2] for k in eachindex(ys)]
    xR = interpolate((ys,), xs, Gridded(Linear()))
    Tint = interpolate((ys,), Ts, Gridded(Linear()))
    return LambdaCurve(p, zs, ys, xs, Ts, xR, Tint, x0, Tper)
end

cpoint(L::LambdaCurve, y) = SVector(L.xR(y), y, L.zs)
return_time(L::LambdaCurve, y) = L.Tint(y)

"""
    fmap(L, y; h) -> y'   (y-coordinate of F(c(y)))
"""
function fmap(L::LambdaCurve, y; h=5e-4)
    F, T = ret_map(L.p, cpoint(L, y); h=h)
    return F[2]
end

"""
    fpre(L, yp; h) -> y with f(y) = yp, by bracketing + secant refinement
    around the fixed point branch (f increasing).
"""
function fpre(L::LambdaCurve, yp; h=5e-4, ylo=L.ys[1], yhi=L.ys[end])
    # (bracket must lie on the monotone branch y > y*)
    g(y) = fmap(L, y; h=h) - yp
    a, b = ylo, yhi
    ga, gb = g(a), g(b)
    (ga * gb > 0) && error("fpre: no bracket for $yp in [$a,$b]: g=($ga,$gb)")
    for _ in 1:80
        m = 0.5 * (a + b); gm = g(m)
        if ga * gm <= 0; b, gb = m, gm; else a, ga = m, gm; end
        abs(b - a) < 1e-12 && break
    end
    return 0.5 * (a + b)
end

"""
    slice_point(L, y, sig; h) -> (x, t)

Point where the orbit of label y crosses the plane through gamma(sig*Tper) with
normal f(gamma(sig*Tper)); `t` is the crossing time. For sig = 0 this is the orbit of
c(y) in Sigma continued (slightly) to the plane Pi_0 through x0 normal to f(x0).
"""
function slice_point(L::LambdaCurve, y, sig; h=5e-4, tguess=nothing)
    g0 = flow(L.x0, L.p, sig * L.Tper; h=h)
    nrm = normalize(lorenz(g0, L.p))
    T = return_time(L, y)
    tg = tguess === nothing ? (sig <= 0 ? 0.0 : sig * T) : tguess
    g(x) = dot(x - g0, nrm)
    # scan the orbit of c(y) for upward crossings of the plane, choose the one nearest to tguess
    hs = 0.004
    x = cpoint(L, y); t = 0.0
    nmax = ceil(Int, (2.0 * T + 0.2) / hs)
    gprev = g(x)
    best = nothing; bestdist = Inf
    for _ in 1:nmax
        xn = rk4_step(x, L.p, hs); gn = g(xn)
        if gprev < 0 <= gn || (sig <= 0 && gprev <= 0 <= gn)
            # refine by bisection on the step
            lo, hi = 0.0, hs
            for _ in 1:40
                mid = 0.5 * (lo + hi)
                if g(rk4_step(x, L.p, mid)) < 0; lo = mid; else hi = mid; end
            end
            tc = t + 0.5 * (lo + hi)
            d = abs(tc - tg)
            if d < bestdist; bestdist = d; best = (rk4_step(x, L.p, 0.5 * (lo + hi)), tc); end
        end
        x = xn; gprev = gn; t += hs
    end
    best === nothing && error("slice_point: orbit of label y=$y does not cross the plane sigma=$sig")
    # polish with a few Newton steps (flow is accurate for small corrections)
    xc, tc = best
    for _ in 1:3
        dt = -g(xc) / dot(lorenz(xc, L.p), nrm)
        abs(dt) < 1e-13 && break
        xc = flow(xc, L.p, dt; h=h); tc += dt
    end
    return xc, tc
end

"""
    ring_vertex_coords(L, I, J, K; ylo, yhi, h0, h) -> (coords, centerline)

Vertex coordinates in the order of `create_ring_complex(I,J,K)` (index
a*(J+1)(K+1) + b*(K+1) + c + 1). `centerline[i+1][j+1]` is X_ij.
"""
function ring_vertex_coords(L::LambdaCurve, I::Int, J::Int, K::Int; ylo, yhi, h0, h=5e-4,
                            sched = s -> s, bracket=(L.ys[1], L.ys[end]), sig0=0.6, stable_offsets=true, profile=true)
    yhat = [ylo + (yhi - ylo) * j / J for j in 0:J]
    ypre = [fpre(L, y; h=h, ylo=bracket[1], yhi=bracket[2]) for y in yhat]
    # Slice times: t_ij = sigma*Tref + theta(sigma)*(T(y_ij) - Tref), theta = 0 for
    # sigma <= sig0 (absolute-time slices: flow images of a transversal curve) and a
    # smooth ramp to 1 at sigma = 1, so that the last slice is exactly on Sigma
    # (t = T(y)) and all slabs have comparable duration.
    Tref = sum(return_time(L, y) for y in range(ylo, yhi, length=50)) / 50
    theta(sg) = sg <= sig0 ? 0.0 : (u = (sg - sig0) / (1 - sig0); u^2 * (3 - 2u))
    X = Matrix{SVector{3,Float64}}(undef, I, J + 1)
    Ylab = zeros(I, J + 1); Ttim = zeros(I, J + 1)
    # planar sections: slice i is where the orbit of label y crosses the plane through
    # gamma(sigma_i T_per) with normal f(gamma) (gamma = the periodic orbit); slice 0 is Sigma.
    G0 = [flow(L.x0, L.p, i / I * L.Tper; h=h) for i in 0:I-1]
    Threads.@threads for idx in 1:I*(J+1)
        i = (idx - 1) % I; j = (idx - 1) ÷ I
        sig = i / I
        if i == 0
            xx, tt = slice_point(L, yhat[j+1], 0.0; h=h)
            Ylab[i+1, j+1] = yhat[j+1]; Ttim[i+1, j+1] = tt
            X[i+1, j+1] = xx
        else
            s = sched(sig)
            y = (1 - s) * yhat[j+1] + s * ypre[j+1]
            nrm = normalize(lorenz(G0[i+1], L.p)); g0 = G0[i+1]
            t = sig * return_time(L, y)
            x = flow(cpoint(L, y), L.p, t; h=h)
            for _ in 1:8
                gv = dot(x - g0, nrm)
                gp = dot(lorenz(x, L.p), nrm)
                dt = -gv / gp
                x = flow(x, L.p, dt; h=h); t += dt
                abs(dt) < 1e-12 && break
            end
            Ylab[i+1, j+1] = y; Ttim[i+1, j+1] = t
            X[i+1, j+1] = x
        end
    end
    # surface normals of the centerline ribbon, with a consistent orientation
    N = Matrix{SVector{3,Float64}}(undef, I, J + 1)
    for i in 1:I, j in 1:J+1
        ip = mod1(i + 1, I); im = mod1(i - 1, I)
        jp = min(j + 1, J + 1); jm = max(j - 1, 1)
        t = X[ip, j] - X[im, j]; u = X[i, jp] - X[i, jm]
        n = normalize(cross(t, u))
        N[i, j] = n
    end
    if stable_offsets
        # replace the ribbon normal by the stable direction E^s (most contracted
        # right-singular vector of the flow map over ~1.5 loops): then the u-side
        # faces are unions of stable fibres. The sign is fixed at slice 0 by the
        # ribbon normal and propagated by continuity along each column; E^s must be
        # orientable around the loop (positive stable multiplier), which is checked.
        tf = 1.5 * L.Tper
        Raw = similar(N)
        Threads.@threads for idx in 1:I*(J+1)
            i = (idx - 1) % I + 1; j = (idx - 1) ÷ I + 1
            _, M = flow_var(X[i, j], L.p, tf; h=h)
            Raw[i, j] = SVector{3,Float64}(svd(Matrix(M)).Vt[3, :])
        end
        Ns = similar(N)
        for j in 1:J+1
            Ns[1, j] = dot(Raw[1, j], N[1, j]) >= 0 ? Raw[1, j] : -Raw[1, j]
            for i in 2:I
                Ns[i, j] = dot(Raw[i, j], Ns[i-1, j]) >= 0 ? Raw[i, j] : -Raw[i, j]
            end
            dot(Ns[1, j], Ns[I, j]) > 0 || error("E^s not orientable around the loop in column $j")
        end
        for i in 1:I, j in 1:J
            dot(Ns[i, j], Ns[i, j+1]) > 0 || error("inconsistent E^s orientation across columns at slice $i")
        end
        N = Ns
    else
        ref = N[1, 1]
        for i in 1:I, j in 1:J+1
            if dot(N[i, j], ref) < 0; N[i, j] = -N[i, j]; end
            ref = N[i, j]
        end
    end
    # thickness profile g = |M_t v|exp(eta t), eta = -ln|M_T v|/T: closes periodically and
    # makes the normal-contraction margin eta > 0 uniform (entrance faces)
    G = ones(I, J + 1)
    if profile
        Threads.@threads for idx in 1:I*(J+1)
            i = (idx - 1) % I + 1; j = (idx - 1) ÷ I + 1
            i == 1 && continue
            y = Ylab[i, j]; c = cpoint(L, y)
            _, M1 = flow_var(c, L.p, 1.5 * L.Tper; h=h)
            v = SVector{3,Float64}(svd(Matrix(M1)).Vt[3, :])
            Ty = return_time(L, y)
            _, MT = flow_var(c, L.p, Ty; h=h)
            _, Mt = flow_var(c, L.p, Ttim[i, j]; h=h)
            eta = -log(norm(MT * v)) / Ty
            G[i, j] = norm(Mt * v) * exp(eta * Ttim[i, j])
        end
    end
    coords = Vector{Vector{Float64}}(undef, I * (J + 1) * (K + 1))
    for a in 0:I-1, b in 0:J, c in 0:K
        k = a * (J + 1) * (K + 1) + b * (K + 1) + c + 1
        off = (2.0 * c / K - 1.0) * h0 * G[a+1, b+1]
        coords[k] = Vector(X[a+1, b+1] + off * N[a+1, b+1])
    end
    return coords, X, N, yhat, ypre, G
end

"""
    flux_profile(L, ylo, yhi, ypre; nsig=80, h) -> (sig, flux_lo, flux_hi)

Continuous (discretisation-free) relative flux |<f,n>|/|f| through the lower and
upper u-side surfaces of the ring for the *uniform* label schedule, as a function
of sigma. `ypre = (f^{-1}(ylo), f^{-1}(yhi))`.
"""
function flux_profile(L::LambdaCurve, ylo, yhi, ypre; nsig=80, h=2e-4)
    sig = collect(range(0.01, 0.99, length=nsig))
    out = [zeros(nsig), zeros(nsig)]
    for (ib, (y0, y1)) in enumerate(((ylo, ypre[1]), (yhi, ypre[2])))
        Threads.@threads for k in 1:nsig
            sg = sig[k]
            Xf(s) = slice_point(L, (1 - s) * y0 + s * y1, s; h=h)[1]
            d = 1e-4
            dX = (Xf(sg + d) - Xf(sg - d)) / (2d)
            X = Xf(sg); f = lorenz(X, L.p)
            _, M = flow_var(X, L.p, 1.5 * L.Tper; h=5e-4)
            v = SVector{3,Float64}(svd(Matrix(M)).Vt[3, :])
            out[ib][k] = abs(dot(cross(dX, v), f)) / (norm(cross(dX, v)) * norm(f))
        end
    end
    return sig, out[1], out[2]
end

"""
    optimal_schedule(sig, flux_lo, flux_hi) -> (sched, margin)

Label schedule s(sigma) with ds/dsigma proportional to max(1/flux_lo, 1/flux_hi)
(from the uniform-schedule fluxes), which equalises the exit margin; `margin` is the
resulting minimum designed flux 1 / int max(1/flux) d sigma (first-order estimate).
"""
function optimal_schedule(sig, flux_lo, flux_hi)
    w = max.(1 ./ flux_lo, 1 ./ flux_hi)
    # extend to [0,1] by constant extrapolation, cumulative trapezoid
    sg = [0.0; sig; 1.0]; ww = [w[1]; w; w[end]]
    cum = zeros(length(sg))
    for k in 2:length(sg)
        cum[k] = cum[k-1] + 0.5 * (ww[k] + ww[k-1]) * (sg[k] - sg[k-1])
    end
    tot = cum[end]
    itp = interpolate((sg,), cum ./ tot, Gridded(Linear()))
    return (s -> itp(clamp(s, 0.0, 1.0))), 1 / tot
end

"""
    find_ystar(L; a, b) -> y*

The label y* where Lambda crosses W^s(0): the point where the branch after one return
switches (sign of the landing y': left branch lands near the upper tip, right branch near the lower tip).
"""
function find_ystar(L::LambdaCurve; a=-0.65, b=-0.35)
    # left branch (y < y*) lands at the UPPER tip of Lambda (y' > 0), right branch at the LOWER tip (y' < 0)
    land(y) = ret_map(L.p, cpoint(L, y))[1][2]
    if !(land(a) > 0 && land(b) < 0)
        # default bracket (tuned for r = 18) fails: scan the curve for the switch of the landing branch
        ys = range(L.ys[1] + 1e-3, L.ys[end] - 1e-3, length=400); found = false
        for k in 1:length(ys)-1
            if land(ys[k]) > 0 && land(ys[k+1]) < 0
                a, b = ys[k], ys[k+1]; found = true; break
            end
        end
        found || error("find_ystar: no branch switch found on Lambda")
    end
    for _ in 1:60
        m = (a + b) / 2
        if land(m) > 0; a = m; else b = m; end
    end
    return (a + b) / 2
end

"""
    tube_flux_profile(L, ystart, ypre, sigE; nsig=80) -> (u, flux_lo, flux_hi)

Designed (continuous) flux through the lower/upper u-side surfaces of an open tube from
slice sigma = sigE to the arrival plane, for the uniform label schedule from `ystart`
(labels at sigE; pair lo/hi) to `ypre` (labels at the arrival), as a function of the
normalised parameter u = (sigma - sigE)/(1 - sigE).
"""
function tube_flux_profile(L::LambdaCurve, ystart, ypre, sigE; nsig=80, h=2e-4)
    u = collect(range(0.01, 0.99, length=nsig))
    out = [zeros(nsig), zeros(nsig)]
    for ib in 1:2
        y0, y1 = ystart[ib], ypre[ib]
        Threads.@threads for k in 1:nsig
            uu = u[k]
            Xf(w) = slice_point(L, (1 - w) * y0 + w * y1, sigE + (1 - sigE) * w; h=h)[1]
            d = 1e-4
            dX = (Xf(uu + d) - Xf(uu - d)) / (2d)
            X = Xf(uu); f = lorenz(X, L.p)
            _, M = flow_var(X, L.p, 1.5 * L.Tper; h=5e-4)
            v = SVector{3,Float64}(svd(Matrix(M)).Vt[3, :])
            out[ib][k] = abs(dot(cross(dX, v), f)) / (norm(cross(dX, v)) * norm(f))
        end
    end
    return u, out[1], out[2]
end

"""
    tube_vertex_coords(L, I, J, K; yhat, ystart, sigE, h0, sched, h) -> NamedTuple

Open tube (I slabs, slices i = 0..I) from the plane sigma = sigE to the arrival plane
Pi_0. Column j has arrival label `yhat[j+1]` (physical arrival node = orbit of c(yhat) on Pi_0),
start label `ystart[j+1]` (slice 0) and preimage label `ypre[j+1] = f^{-1}(yhat[j+1])`
(slice I), label at slice i = (1-s) ystart + s ypre with s = sched(u), u = i/I. Rows are
offsets +-h0 along the stable direction. Vertex order index = i(J+1)(K+1) + j(K+1) + k + 1.
Returns `coords`, `X` (centerline (I+1) x (J+1)), `labels`, `ypre`.
"""
function tube_vertex_coords(L::LambdaCurve, I::Int, J::Int, K::Int; yhat, ystart, sigE, h0,
                            sched = u -> u, h=5e-4, bracket=(L.ys[1], L.ys[end]), uvals=nothing)
    ypre = [fpre(L, y; h=h, ylo=bracket[1], yhi=bracket[2]) for y in yhat]
    uv = uvals === nothing ? [i / I for i in 0:I] : uvals
    length(uv) == I + 1 || error("uvals must have I+1 entries")
    X = Matrix{SVector{3,Float64}}(undef, I + 1, J + 1)
    Y = zeros(I + 1, J + 1)
    Threads.@threads for idx in 1:(I + 1) * (J + 1)
        i = (idx - 1) % (I + 1); j = (idx - 1) ÷ (I + 1)
        if i == I
            # arrival node: crossing of the orbit of the preimage label with Pi_0 nearest to its return time
            X[i+1, j+1] = slice_point(L, ypre[j+1], 0.0; h=h, tguess=return_time(L, ypre[j+1]))[1]; Y[i+1, j+1] = ypre[j+1]
        else
            u = uv[i+1]; s = sched(u)
            y = (1 - s) * ystart[j+1] + s * ypre[j+1]
            X[i+1, j+1] = slice_point(L, y, sigE + (1 - sigE) * u; h=h)[1]; Y[i+1, j+1] = y
        end
    end
    # ribbon normal estimate (for the sign of E^s at slice 0)
    N = Matrix{SVector{3,Float64}}(undef, I + 1, J + 1)
    for i in 1:I+1, j in 1:J+1
        t = X[min(i + 1, I + 1), j] - X[max(i - 1, 1), j]
        u = X[i, min(j + 1, J + 1)] - X[i, max(j - 1, 1)]
        N[i, j] = normalize(cross(t, u))
    end
    tf = 1.5 * L.Tper
    Raw = similar(N)
    Threads.@threads for idx in 1:(I + 1) * (J + 1)
        i = (idx - 1) % (I + 1) + 1; j = (idx - 1) ÷ (I + 1) + 1
        _, M = flow_var(X[i, j], L.p, tf; h=h)
        Raw[i, j] = SVector{3,Float64}(svd(Matrix(M)).Vt[3, :])
    end
    Ns = similar(N)
    for j in 1:J+1
        Ns[1, j] = dot(Raw[1, j], N[1, j]) >= 0 ? Raw[1, j] : -Raw[1, j]
        for i in 2:I+1
            Ns[i, j] = dot(Raw[i, j], Ns[i-1, j]) >= 0 ? Raw[i, j] : -Raw[i, j]
        end
    end
    for i in 1:I+1, j in 1:J
        dot(Ns[i, j], Ns[i, j+1]) > 0 || error("inconsistent E^s orientation across columns at slice $(i-1)")
    end
    coords = Vector{Vector{Float64}}(undef, (I + 1) * (J + 1) * (K + 1))
    for a in 0:I, b in 0:J, c in 0:K
        k = a * (J + 1) * (K + 1) + b * (K + 1) + c + 1
        off = (2.0 * c / K - 1.0) * h0
        coords[k] = Vector(X[a+1, b+1] + off * Ns[a+1, b+1])
    end
    return (coords=coords, X=X, N=Ns, labels=Y, ypre=ypre, yhat=collect(yhat), ystart=collect(ystart), sigE=sigE, uvals=uv)
end

"""
    adaptive_uvals(X, I) -> Vector (length I+1)

Slice parameters 0 = u_0 < ... < u_I = 1 for a tube whose pilot centerline is `X`
((Ip+1) x (J+1), uniform in u): equidistribute the turning angle of the centerline chords
(max over columns), which controls the chord error of the bilinear side faces.
"""
function adaptive_uvals(X, I::Int; floor_frac=0.05)
    Ip = size(X, 1) - 1
    theta = zeros(Ip)
    for k in 1:Ip
        th = 0.0
        for j in 1:size(X, 2)
            a = X[min(k + 1, Ip + 1), j] - X[k, j]
            b = X[min(k + 2, Ip + 1), j] - X[min(k + 1, Ip + 1), j]
            (norm(a) < 1e-12 || norm(b) < 1e-12) && continue
            th = max(th, acos(clamp(dot(a, b) / (norm(a) * norm(b)), -1, 1)))
        end
        theta[k] = th
    end
    dens = theta .+ floor_frac * (sum(theta) / Ip)
    cum = [0.0; cumsum(dens)]; cum ./= cum[end]
    grid = collect(range(0, 1, length=Ip + 1))
    uv = [0.0]
    for i in 1:I-1
        target = i / I
        k = clamp(searchsortedlast(cum, target), 1, Ip)
        w = (target - cum[k]) / max(cum[k+1] - cum[k], 1e-300)
        push!(uv, grid[k] + w * (grid[k+1] - grid[k]))
    end
    push!(uv, 1.0)
    return uv
end

end # module

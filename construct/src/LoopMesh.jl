"""
    LoopMesh

Flow-adapted vertices of the tube `L` of the Lorenz block.

The setting is that of Sections 5.1 and 5.2 of the paper. The section is
`Sigma = {z = r-1, zdot < 0}` (called `P` in the paper). Its first
return map contracts onto an invariant curve `Lambda` (the curve `L_+`
of the paper), which is parametrized by its `y`-coordinate, the label,
as `c(y) = (xR(y), y, r-1)`. The one-dimensional map `f(y)`, the label
of the return point of `c(y)` (the map `ell` of the paper), is expanding.

The tube runs once around the periodic orbit `Gamma_+` (`Gamma_P` in
the code), from the departure band near `W^s(0)` to the arrival band
near `Sigma`:
* The slice `i` lies in the plane through a point of `Gamma_+`
  orthogonal to the vector field there.
* Its vertices lie on the orbits of points `c(y)` of `Lambda`, with
  labels interpolated between the start labels (slightly wider than the
  preimages `f^{-1}(yhat_j)` of the window labels `yhat_j`) and the
  preimages themselves. The window therefore shrinks in label space
  along the tube, which makes the `u`-sides exit faces.
* The two layers are offset by `+-h0` along the stable direction, which
  makes the `s`-sides entrance faces.

All computations are in `Float64` arithmetic. They are used only for
the construction of the block, the proof uses the resulting data file.
"""
module LoopMesh

using LinearAlgebra, StaticArrays, Interpolations
using ..LorenzTools

export LambdaCurve, build_lambda, ret_map, fmap, fpre, return_time, find_ystar,
       optimal_schedule, tube_flux_profile, tube_vertex_coords, adaptive_uvals

###############################################################################
#                                                                             #
#   The invariant curve and the one-dimensional map                           #
#                                                                             #
###############################################################################

"""
    LambdaCurve

The invariant curve `Lambda` of the return map to `Sigma`.

The struct has the following fields:
* `p::LorenzParams`: The parameters of the Lorenz system.
* `zs::Float64`: The height `r-1` of the section `Sigma`.
* `ys`, `xs`, `Ts`: The labels, the `x`-coordinates, and the return times
  of the sample points of the curve, sorted by label.
* `xR`, `Tint`: Linear interpolations of `x` and of the return time as
  functions of the label.
* `x0::SVector{3,Float64}`: The point of `Gamma_+` in `Sigma`.
* `Tper::Float64`: The period of `Gamma_+`.
"""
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
    ret_map(p, q; h=1e-3, tmax=60.0) -> (F(q), T(q))

First return of a point `q` of `Sigma` to `Sigma`.

The orbit of `q` is first integrated for a short time, so that it leaves
the plane, and then until it crosses `z = r-1` downwards. The function
returns the return point and the return time, or `(nothing, Inf)`.
"""
function ret_map(p::LorenzParams, q::SVector{3,Float64}; h=1e-3, tmax=60.0)
    #
    # First return map to the section
    #

    zs = p.r - 1
    q1 = flow(q, p, 0.02; h=h)
    xr, t = cross_section(q1, p, zs; dir=-1, h=h, tmax=tmax)
    xr === nothing && return nothing, Inf
    return xr, t + 0.02
end

"""
    build_lambda(p, x0, Tper; smin=0.2, smax=1.8, ns=800, h=5e-4) -> LambdaCurve

Sample the invariant curve `Lambda`.

The curve is sampled as the image `F(l(s))` of the line
`l(s) = s * (x0_x, x0_y, zs)` through the fixed point `x0` of the return
map `F`, which is transversal to `Lambda`. The parameters `s` are spaced
logarithmically between `smin` and `smax`, which resolves the tail of
the curve near the `z`-axis. The samples are sorted by label.
"""
function build_lambda(p::LorenzParams, x0::SVector{3,Float64}, Tper; smin=0.2, smax=1.8, ns=800, h=5e-4)
    #
    # Sample the invariant curve
    #

    # Images of the points of the transversal line

    zs = p.r - 1
    ss = exp.(range(log(smin), log(smax), length=ns))      # log-spaced: resolves the tail near the z-axis
    ys = Float64[]
    xs = Float64[]
    Ts = Float64[]
    for s in ss
        F, T = ret_map(p, SVector(s*x0[1], s*x0[2], zs); h=h)
        F === nothing && continue
        push!(ys, F[2])
        push!(xs, F[1])
        push!(Ts, T)
    end

    # Sort by label, and remove duplicate labels

    o = sortperm(ys)
    ys = ys[o]
    xs = xs[o]
    Ts = Ts[o]
    keep = [true; diff(ys) .> 1e-9]
    ys = ys[keep]
    xs = xs[keep]
    Ts = Ts[keep]

    # Return times of the curve points c(y) themselves (not of the line
    # points), and linear interpolation in the label

    Ts = [ret_map(p, SVector(xs[k], ys[k], zs); h=h)[2] for k in eachindex(ys)]
    xR = interpolate((ys,), xs, Gridded(Linear()))
    Tint = interpolate((ys,), Ts, Gridded(Linear()))
    return LambdaCurve(p, zs, ys, xs, Ts, xR, Tint, x0, Tper)
end

# The point c(y) of the curve with label y, and its return time

cpoint(L::LambdaCurve, y) = SVector(L.xR(y), y, L.zs)
return_time(L::LambdaCurve, y) = L.Tint(y)

"""
    fmap(L, y; h=5e-4) -> Float64

The one-dimensional map: The label of the return point `F(c(y))`.
"""
function fmap(L::LambdaCurve, y; h=5e-4)
    #
    # The one-dimensional Lorenz map
    #

    F, T = ret_map(L.p, cpoint(L, y); h=h)
    return F[2]
end

"""
    fpre(L, yp; h=5e-4, ylo=L.ys[1], yhi=L.ys[end]) -> Float64

The preimage `y` with `f(y) = yp` on the increasing branch of `f`.

The preimage is found by bisection in the bracket `[ylo, yhi]`, which
has to lie on the monotone branch `y > y*`.
"""
function fpre(L::LambdaCurve, yp; h=5e-4, ylo=L.ys[1], yhi=L.ys[end])
    #
    # Preimage under the one-dimensional map (bisection)
    #

    g(y) = fmap(L, y; h=h) - yp
    a, b = ylo, yhi
    ga, gb = g(a), g(b)
    (ga * gb > 0) && error("fpre: no bracket for $yp in [$a,$b]: g=($ga,$gb)")
    for _ in 1:80
        m = 0.5 * (a + b)
        gm = g(m)
        if ga * gm <= 0
            b, gb = m, gm
        else
            a, ga = m, gm
        end
        abs(b - a) < 1e-12 && break
    end
    return 0.5 * (a + b)
end

"""
    find_ystar(L; a=-0.65, b=-0.35) -> Float64

The label `y*` where `Lambda` crosses the stable manifold `W^s(0)`.

At `y*` the branch of the return switches: Points with labels `y < y*`
land near the upper tip of `Lambda` (with label `y' > 0`), and points
with `y > y*` near the lower tip (`y' < 0`). The switch is located by
bisection, starting from the bracket `[a, b]`, which is tuned for
`r = 18`. If this bracket fails, the curve is scanned for the switch.
"""
function find_ystar(L::LambdaCurve; a=-0.65, b=-0.35)
    #
    # Intersection of the invariant curve with the stable manifold
    #

    # The left branch (y < y*) lands at the upper tip of Lambda (y' > 0),
    # and the right branch at the lower tip (y' < 0)

    land(y) = ret_map(L.p, cpoint(L, y))[1][2]
    if !(land(a) > 0 && land(b) < 0)

        # The default bracket fails: Scan the curve for the switch of the
        # landing branch

        ys = range(L.ys[1] + 1e-3, L.ys[end] - 1e-3, length=400)
        found = false
        for k in 1:length(ys)-1
            if land(ys[k]) > 0 && land(ys[k+1]) < 0
                a, b = ys[k], ys[k+1]
                found = true
                break
            end
        end
        found || error("find_ystar: no branch switch found on Lambda")
    end

    # Bisection

    for _ in 1:60
        m = (a + b) / 2
        if land(m) > 0
            a = m
        else
            b = m
        end
    end
    return (a + b) / 2
end

###############################################################################
#                                                                             #
#   Slices and the label schedule                                             #
#                                                                             #
###############################################################################

"""
    slice_point(L, y, sig; h=5e-4, tguess=nothing) -> (x, t)

The point where the orbit of the label `y` crosses a slice plane.

The plane passes through `gamma(sig*Tper)` on `Gamma_+` with the normal
`f(gamma(sig*Tper))`. The orbit of `c(y)` is scanned for upward
crossings of the plane, and the crossing closest to the time `tguess`
(by default `sig` times the return time) is refined by bisection and a
few Newton steps. The function returns the crossing point `x` and its
time `t`. For `sig = 0` this is the orbit of `c(y)` in `Sigma`,
continued slightly to the plane `Pi_0` through `x0` normal to `f(x0)`.
"""
function slice_point(L::LambdaCurve, y, sig; h=5e-4, tguess=nothing)
    #
    # Crossing of an orbit with a slice plane
    #

    # The slice plane, and the expected crossing time

    g0 = flow(L.x0, L.p, sig * L.Tper; h=h)
    nrm = normalize(lorenz(g0, L.p))
    T = return_time(L, y)
    tg = tguess === nothing ? (sig <= 0 ? 0.0 : sig * T) : tguess
    g(x) = dot(x - g0, nrm)

    # Scan the orbit of c(y) for upward crossings of the plane, and
    # choose the one nearest to tguess

    hs = 0.004
    x = cpoint(L, y)
    t = 0.0
    nmax = ceil(Int, (2.0 * T + 0.2) / hs)
    gprev = g(x)
    best = nothing
    bestdist = Inf
    for _ in 1:nmax
        xn = rk4_step(x, L.p, hs)
        gn = g(xn)
        if gprev < 0 <= gn || (sig <= 0 && gprev <= 0 <= gn)

            # Refine the crossing by bisection on the step

            lo, hi = 0.0, hs
            for _ in 1:40
                mid = 0.5 * (lo + hi)
                if g(rk4_step(x, L.p, mid)) < 0
                    lo = mid
                else
                    hi = mid
                end
            end
            tc = t + 0.5 * (lo + hi)
            d = abs(tc - tg)
            if d < bestdist
                bestdist = d
                best = (rk4_step(x, L.p, 0.5 * (lo + hi)), tc)
            end
        end
        x = xn
        gprev = gn
        t += hs
    end
    best === nothing && error("slice_point: orbit of label y=$y does not cross the plane sigma=$sig")

    # Polish with a few Newton steps (the flow is accurate for small
    # corrections)

    xc, tc = best
    for _ in 1:3
        dt = -g(xc) / dot(lorenz(xc, L.p), nrm)
        abs(dt) < 1e-13 && break
        xc = flow(xc, L.p, dt; h=h)
        tc += dt
    end
    return xc, tc
end

"""
    optimal_schedule(sig, flux_lo, flux_hi) -> (sched, margin)

Label schedule which equalizes the exit margin of the `u`-sides.

The fluxes `flux_lo` and `flux_hi` through the two `u`-sides are given
at the parameters `sig` for the uniform schedule, see
`tube_flux_profile`. The schedule `s(sigma)` has the derivative
`ds/dsigma` proportional to `max(1/flux_lo, 1/flux_hi)`. The function
returns `sched` as a function on `[0,1]`, and the resulting minimum
designed flux `margin = 1 / int max(1/flux) dsigma` (a first-order
estimate).
"""
function optimal_schedule(sig, flux_lo, flux_hi)
    #
    # Label schedule from the u-side fluxes
    #

    w = max.(1 ./ flux_lo, 1 ./ flux_hi)

    # Extend to [0,1] by constant extrapolation, and integrate with the
    # cumulative trapezoidal rule

    sg = [0.0; sig; 1.0]
    ww = [w[1]; w; w[end]]
    cum = zeros(length(sg))
    for k in 2:length(sg)
        cum[k] = cum[k-1] + 0.5 * (ww[k] + ww[k-1]) * (sg[k] - sg[k-1])
    end
    tot = cum[end]
    itp = interpolate((sg,), cum ./ tot, Gridded(Linear()))
    return (s -> itp(clamp(s, 0.0, 1.0))), 1 / tot
end

"""
    tube_flux_profile(L, ystart, ypre, sigE; nsig=80, h=2e-4) -> (u, flux_lo, flux_hi)

Designed flux through the two `u`-side surfaces of the tube.

The tube runs from the slice `sigma = sigE` to the arrival plane, with
the uniform label schedule from `ystart` (the labels at `sigE`, as a
pair lo/hi) to `ypre` (the labels at the arrival). The function returns
the relative flux `|<f,n>|/|f|` through the continuous lower and upper
`u`-side surfaces, at the parameters `u = (sigma - sigE)/(1 - sigE)`.
The surface normal is spanned by the tangent of the `u`-side curve and
the stable direction.
"""
function tube_flux_profile(L::LambdaCurve, ystart, ypre, sigE; nsig=80, h=2e-4)
    #
    # Flux through the u-sides for the uniform schedule
    #

    u = collect(range(0.01, 0.99, length=nsig))
    out = [zeros(nsig), zeros(nsig)]
    for ib in 1:2
        y0, y1 = ystart[ib], ypre[ib]
        Threads.@threads for k in 1:nsig
            uu = u[k]

            # The u-side curve Xf, its tangent dX, and the stable
            # direction v (most contracted right singular vector of the
            # flow map over 1.5 periods)

            Xf(w) = slice_point(L, (1 - w) * y0 + w * y1, sigE + (1 - sigE) * w; h=h)[1]
            d = 1e-4
            dX = (Xf(uu + d) - Xf(uu - d)) / (2d)
            X = Xf(uu)
            f = lorenz(X, L.p)
            _, M = flow_var(X, L.p, 1.5 * L.Tper; h=5e-4)
            v = SVector{3,Float64}(svd(Matrix(M)).Vt[3, :])
            out[ib][k] = abs(dot(cross(dX, v), f)) / (norm(cross(dX, v)) * norm(f))
        end
    end
    return u, out[1], out[2]
end

###############################################################################
#                                                                             #
#   The tube vertices                                                         #
#                                                                             #
###############################################################################

"""
    tube_vertex_coords(L, I, J, K; yhat, ystart, sigE, h0, sched=u->u, h=5e-4,
                       bracket=(L.ys[1], L.ys[end]), uvals=nothing) -> NamedTuple

Vertex coordinates of the open tube.

The tube has `I` slabs between the slices `i = 0, ..., I`, from the plane
`sigma = sigE` to the arrival plane `Pi_0`. The column `j` has the
arrival label `yhat[j+1]`, the start label `ystart[j+1]` (slice 0), and
the preimage label `ypre[j+1] = f^{-1}(yhat[j+1])` (slice `I`). The
label at slice `i` is `(1-s) ystart + s ypre` with `s = sched(u)`, where
`u = uvals[i+1]` (by default `u = i/I`). The layers are offset by `+-h0`
along the stable direction. The vertex `(i, j, k)` has the index
`i(J+1)(K+1) + j(K+1) + k + 1`.

The function returns a named tuple with the vertex coordinates `coords`,
the center points `X` (`(I+1) x (J+1)`), the stable directions `N`, the
labels, the label vectors `ypre`, `yhat`, `ystart`, and `sigE`, `uvals`.
"""
function tube_vertex_coords(L::LambdaCurve, I::Int, J::Int, K::Int; yhat, ystart, sigE, h0,
                            sched = u -> u, h=5e-4, bracket=(L.ys[1], L.ys[end]), uvals=nothing)
    #
    # Vertex coordinates of the tube
    #

    # Preimage labels and slice parameters

    ypre = [fpre(L, y; h=h, ylo=bracket[1], yhi=bracket[2]) for y in yhat]
    uv = uvals === nothing ? [i / I for i in 0:I] : uvals
    length(uv) == I + 1 || error("uvals must have I+1 entries")

    # Center points of all slices

    X = Matrix{SVector{3,Float64}}(undef, I + 1, J + 1)
    Y = zeros(I + 1, J + 1)
    Threads.@threads for idx in 1:(I + 1) * (J + 1)
        i = (idx - 1) % (I + 1)
        j = (idx - 1) ÷ (I + 1)
        if i == I

            # Arrival node: The crossing of the orbit of the preimage
            # label with Pi_0 nearest to its return time

            X[i+1, j+1] = slice_point(L, ypre[j+1], 0.0; h=h, tguess=return_time(L, ypre[j+1]))[1]
            Y[i+1, j+1] = ypre[j+1]
        else
            u = uv[i+1]
            s = sched(u)
            y = (1 - s) * ystart[j+1] + s * ypre[j+1]
            X[i+1, j+1] = slice_point(L, y, sigE + (1 - sigE) * u; h=h)[1]
            Y[i+1, j+1] = y
        end
    end

    # Normal of the ribbon of center points, used only to fix the sign
    # of the stable direction at slice 0

    N = Matrix{SVector{3,Float64}}(undef, I + 1, J + 1)
    for i in 1:I+1, j in 1:J+1
        t = X[min(i + 1, I + 1), j] - X[max(i - 1, 1), j]
        u = X[i, min(j + 1, J + 1)] - X[i, max(j - 1, 1)]
        N[i, j] = normalize(cross(t, u))
    end

    # Stable directions: Most contracted right singular vector of the
    # flow map over 1.5 periods

    tf = 1.5 * L.Tper
    Raw = similar(N)
    Threads.@threads for idx in 1:(I + 1) * (J + 1)
        i = (idx - 1) % (I + 1) + 1
        j = (idx - 1) ÷ (I + 1) + 1
        _, M = flow_var(X[i, j], L.p, tf; h=h)
        Raw[i, j] = SVector{3,Float64}(svd(Matrix(M)).Vt[3, :])
    end

    # Orient them consistently: At slice 0 by the ribbon normal, and then
    # by continuity along every column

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

    # The vertices: Center points offset by +-h0 along the stable direction

    coords = Vector{Vector{Float64}}(undef, (I + 1) * (J + 1) * (K + 1))
    for a in 0:I, b in 0:J, c in 0:K
        k = a * (J + 1) * (K + 1) + b * (K + 1) + c + 1
        off = (2.0 * c / K - 1.0) * h0
        coords[k] = Vector(X[a+1, b+1] + off * Ns[a+1, b+1])
    end
    return (coords=coords, X=X, N=Ns, labels=Y, ypre=ypre, yhat=collect(yhat), ystart=collect(ystart), sigE=sigE, uvals=uv)
end

"""
    adaptive_uvals(X, I; floor_frac=0.05) -> Vector{Float64}

Slice parameters `0 = u_0 < ... < u_I = 1` adapted to the curvature.

The center points `X` (`(Ip+1) x (J+1)`) of a pilot tube with uniform
parameters are used to equidistribute the turning angle of the center
line chords (maximum over the columns), which controls the chord error
of the bilinear side faces. The fraction `floor_frac` of the mean angle
is added as a lower bound of the density.
"""
function adaptive_uvals(X, I::Int; floor_frac=0.05)
    #
    # Slice parameters from the turning angles of a pilot tube
    #

    # Turning angles of the pilot center lines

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

    # Equidistribute the cumulative density

    dens = theta .+ floor_frac * (sum(theta) / Ip)
    cum = [0.0; cumsum(dens)]
    cum ./= cum[end]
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

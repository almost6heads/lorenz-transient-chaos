module Chamber
#
# Join-split chamber between the arrival faces and the start faces of the two Lorenz loop
# tubes (project code). Geometry (all symmetric under M(x,y,z) = (-x,-y,z)):
#   TOP     disk containing the arrival face A of the L tube, its mirror M(A) (arrival face of the
#           R tube) and free faces around/between them (entrance faces of the chamber);
#   LATERAL closed surface: orbit-following images of the top outer loop, pushed outward in time
#           (entrance faces);
#   BOTTOM  disk containing the start face S of the L tube, M(S), and free exit faces.
# The closed triangulated surface is filled with tetrahedra by TetGen without adding boundary points.

using LinearAlgebra, StaticArrays
using DelaunayTriangulation
using TetGen
using ..LorenzTools

export mirror, band_triangles, advect_walls, refine_at_ws, chamber_surface, chamber_surface2, chamber_tets, flow_to_z, flow_to_plane

mirror(x) = SVector(-x[1], -x[2], x[3])

"""
    band_triangles(nodes) -> Vector{NTuple{3,NTuple{2,Int}}}

Triangles (as triples of (j,k) lattice positions) of the quad grid `nodes[j+1,k+1]`, with the
prism-split convention of the tubes: quad (j,k) -> [(j,k),(j+1,k),(j+1,k+1)] and
[(j,k),(j+1,k+1),(j,k+1)].
"""
function band_triangles(J, K)
    out = NTuple{3,NTuple{2,Int}}[]
    for j in 0:J-1, k in 0:K-1
        push!(out, ((j, k), (j+1, k), (j+1, k+1)))
        push!(out, ((j, k), (j+1, k+1), (j, k+1)))
    end
    return out
end

"""
    flow_to_z(p, x, zb; h=2e-3) -> (xz, tau)

Integrate from x until the orbit crosses the height z = zb downward.
"""
function flow_to_z(p::LorenzParams, x::SVector{3,Float64}, zb; h=2e-3, tmax=5.0)
    t = 0.0
    while t < tmax
        xn = rk4_step(x, p, h)
        if xn[3] <= zb < x[3] || (x[3] >= zb && xn[3] <= zb)
            lo, hi = 0.0, h
            for _ in 1:50
                mid = 0.5 * (lo + hi)
                if rk4_step(x, p, mid)[3] > zb; lo = mid; else hi = mid; end
            end
            s = 0.5 * (lo + hi)
            return rk4_step(x, p, s), t + s
        end
        x = xn; t += h
    end
    error("flow_to_z: orbit does not reach z = $zb")
end


"""
    flow_to_plane(p, x, g0, nrm; h=2e-3) -> (xp, tau)

First upward crossing of the plane (y - g0) . nrm = 0 along the orbit of x (x must lie behind the plane).
"""
function flow_to_plane(p::LorenzParams, x::SVector{3,Float64}, g0, nrm; h=2e-3, tmax=5.0)
    g(y) = dot(y - g0, nrm)
    t = 0.0; gx = g(x)
    gx >= 0 && error("flow_to_plane: start point is not behind the plane (g=$gx)")
    while t < tmax
        xn = rk4_step(x, p, h); gn = g(xn)
        if gn >= 0
            lo, hi = 0.0, h
            for _ in 1:50
                mid = 0.5 * (lo + hi)
                if g(rk4_step(x, p, mid)) < 0; lo = mid; else hi = mid; end
            end
            s = 0.5 * (lo + hi)
            return rk4_step(x, p, s), t + s
        end
        x = xn; t += h
    end
    error("flow_to_plane: orbit does not reach the plane")
end

# orbit position with the M symmetry: nodes with x < 0 use the mirrored orbit
function orbit_pos(p, q, t; h=1e-3)
    q[1] >= 0 ? flow(q, p, t; h=h) : mirror(flow(mirror(q), p, t; h=h))
end

# --- 2D helpers
function convex_hull(P::Vector{NTuple{2,Float64}})
    pts = sort(unique(P))
    length(pts) <= 2 && return pts
    cross2(o, a, b) = (a[1]-o[1])*(b[2]-o[2]) - (a[2]-o[2])*(b[1]-o[1])
    lower = NTuple{2,Float64}[]
    for q in pts
        while length(lower) >= 2 && cross2(lower[end-1], lower[end], q) <= 0; pop!(lower); end
        push!(lower, q)
    end
    upper = NTuple{2,Float64}[]
    for q in reverse(pts)
        while length(upper) >= 2 && cross2(upper[end-1], upper[end], q) <= 0; pop!(upper); end
        push!(upper, q)
    end
    return vcat(lower[1:end-1], upper[1:end-1])      # counter-clockwise
end

function offset_convex(H::Vector{NTuple{2,Float64}}, d)
    n = length(H); out = NTuple{2,Float64}[]
    for i in 1:n
        a = H[mod1(i-1, n)]; b = H[i]; c = H[mod1(i+1, n)]
        e1 = normalize([b[1]-a[1], b[2]-a[2]]); e2 = normalize([c[1]-b[1], c[2]-b[2]])
        n1 = [e1[2], -e1[1]]; n2 = [e2[2], -e2[1]]          # outward normals (CCW polygon)
        bis = normalize(n1 + n2); cosh = dot(bis, n1)
        push!(out, (b[1] + d * bis[1] / cosh, b[2] + d * bis[2] / cosh))
    end
    return out
end

function chaikin(poly::Vector{NTuple{2,Float64}}, rounds::Int)
    P = poly
    for _ in 1:rounds
        n = length(P); Q = NTuple{2,Float64}[]
        for i in 1:n
            a = P[i]; b = P[mod1(i+1, n)]
            push!(Q, (0.75a[1] + 0.25b[1], 0.75a[2] + 0.25b[2]))
            push!(Q, (0.25a[1] + 0.75b[1], 0.25a[2] + 0.75b[2]))
        end
        P = Q
    end
    return P
end

function resample_closed(poly::Vector{NTuple{2,Float64}}, M::Int)
    n = length(poly)
    seg = [norm([poly[mod1(i+1, n)][1] - poly[i][1], poly[mod1(i+1, n)][2] - poly[i][2]]) for i in 1:n]
    cum = [0.0; cumsum(seg)]; total = cum[end]
    out = NTuple{2,Float64}[]
    for m in 0:M-1
        s = total * m / M
        i = clamp(searchsortedlast(cum, s), 1, n)
        w = (s - cum[i]) / seg[i]
        a = poly[i]; b = poly[mod1(i+1, n)]
        push!(out, (a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2])))
    end
    return out
end

function point_in_polygon(pt, poly)
    inside = false; n = length(poly)
    for i in 1:n
        a = poly[i]; b = poly[mod1(i+1, n)]
        if (a[2] > pt[2]) != (b[2] > pt[2]) && pt[1] < (b[1]-a[1]) * (pt[2]-a[2]) / (b[2]-a[2]) + a[1]
            inside = !inside
        end
    end
    return inside
end


"""
    advect_walls(p, toploop, taus0, dest, g0, nrm; L=40, wr=0.1, iters=4) -> lat

Wall surface X(m, lambda): each node follows x' = tau_m (f(x) + wr |f| n_out), where n_out is the unit
normal of the ring through the node orthogonal to f (outward), recomputed at every RK4 stage from the
neighboring nodes at the same lambda. Relative to the moving wall the flow then crosses it inward with
exactly the fraction wr of |f|, so the lateral faces are entrance faces by construction. The times tau_m
are corrected so that every node ends on its destination plane (P plane or mirror plane).
"""
function resample_ring(X, taus, dsg)
    M = length(X)
    seg = [norm(X[mod1(m+1, M)] - X[m]) for m in 1:M]
    cum = [0.0; cumsum(seg)]; P = cum[end]
    Xn = similar(X); tn = similar(taus); dn = similar(dsg)
    k = 1
    for m in 1:M
        sT = (m - 1) * P / M
        while k < M && cum[k+1] < sT; k += 1; end
        w = seg[k] > 0 ? (sT - cum[k]) / seg[k] : 0.0
        k2 = mod1(k + 1, M)
        Xn[m] = (1 - w) * X[k] + w * X[k2]
        tn[m] = (1 - w) * taus[k] + w * taus[k2]
        dn[m] = (1 - w) * dsg[k] + w * dsg[k2]
    end
    return Xn, tn, dn
end

function resample_runs(X, dest)
    M = length(X)
    Xn = copy(X)
    # runs of equal dest (cyclic); ends of each run stay fixed
    start = findfirst(m -> dest[m] != dest[mod1(m-1, M)], 1:M)
    start === nothing && (start = 1)
    m = start; cnt = 0
    while cnt < M
        r = [mod1(m + i, M) for i in 0:M-1]
        len = 1
        while len < M - cnt && dest[r[len+1]] == dest[r[1]]; len += 1; end
        idx = r[1:len]
        if len > 2
            P = X[idx]
            seg = [norm(P[i+1] - P[i]) for i in 1:len-1]
            cum = [0.0; cumsum(seg)]; tot = cum[end]
            k = 1
            for i in 2:len-1
                sT = (i - 1) * tot / (len - 1)
                while k < len - 1 && cum[k+1] < sT; k += 1; end
                w = seg[k] > 0 ? (sT - cum[k]) / seg[k] : 0.0
                Xn[idx[i]] = (1 - w) * P[k] + w * P[k+1]
            end
        end
        m = mod1(m + len, M); cnt += len
    end
    return Xn
end

function advect_walls(p::LorenzParams, toploop, taus0, dest, g0, nrm; L=40, wr=0.1, iters=1, common=0.0, reparam=0.0, verbose_adv=false)
    M = length(toploop); gN, nN = mirror(g0), mirror(nrm)
    c0 = sum(toploop) / M
    zpl(g, n, x) = g[3] - (n[1] * (x[1] - g[1]) + n[2] * (x[2] - g[2])) / n[3]
    active(x) = zpl(g0, nrm, x) >= zpl(gN, nN, x) ? (g0, nrm) : (gN, nN)    # upper envelope of the two start planes
    # landing feedback: the time scale of every node is chosen so that its distance d to the destination
    # plane decreases linearly in lambda, d(lambda) = d0 (1 - lambda); self-correcting, compatible with reparametrisation
    function rhs(X, dsg, lam, h, sgn)
        out = similar(X)
        for m in 1:M
            f = lorenz(X[m], p); fn = f / norm(f)
            e1 = X[mod1(m+1, M)] - X[m]; e0 = X[m] - X[mod1(m-1, M)]
            t = e1 / max(norm(e1), 1e-300) + e0 / max(norm(e0), 1e-300)
            t -= dot(t, fn) * fn
            n = cross(t, fn); nn = norm(n)
            n = nn > 0 ? sgn * n / nn : zero(n)
            v = f + wr * norm(f) * n
            g, nr = active(X[m])
            vn = dot(v, nr); d = dot(X[m] - g, nr)
            tau = (vn > 0 && d < 0) ? (-d) / vn / max(1 - lam, h) : taus0[m]
            out[m] = tau * v
        end
        return out
    end
    lat = Matrix{SVector{3,Float64}}(undef, M, L + 1)
    X = collect(toploop); dsg = Float64.(dest)
    sc = 0.0
    for m in 1:M
        f = lorenz(X[m], p); fn = f / norm(f)
        t = X[mod1(m+1, M)] - X[mod1(m-1, M)]; t -= dot(t, fn) * fn
        n = cross(t, fn); n /= max(norm(n), 1e-14)
        sc += dot(n, SVector(X[m][1] - c0[1], X[m][2] - c0[2], 0.0))
    end
    sgn = sc >= 0 ? 1.0 : -1.0
    for m in 1:M; lat[m, 1] = X[m]; end
    dl = 1.0 / L; nsub = 20; h = dl / nsub
    for l in 1:L
        for ss in 1:nsub
            lam = (l - 1) * dl + (ss - 1) * h
            k1 = rhs(X, dsg, lam, h, sgn)
            k2 = rhs(X .+ (h/2) .* k1, dsg, lam + h/2, h, sgn)
            k3 = rhs(X .+ (h/2) .* k2, dsg, lam + h/2, h, sgn)
            k4 = rhs(X .+ h .* k3, dsg, lam + h, h, sgn)
            X = X .+ (h/6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
            if reparam > 0 && l < L
                X = (1 - reparam) .* X .+ reparam .* resample_runs(X, dsg)
            end
        end
        for m in 1:M; lat[m, l+1] = X[m]; end
    end
    maxd = 0.0
    for m in 1:M
        x = X[m]; g, nr = active(x); maxd = max(maxd, abs(dot(x - g, nr)))
        for _ in 1:6
            g, nr = active(x)
            f = lorenz(x, p); d = dot(x - g, nr)
            x = x - (d / dot(f, nr)) * f
        end
        lat[m, L+1] = x
    end
    if verbose_adv
        println("advect: max final plane distance before projection ", maxd)
        println("  taus0 range ", extrema(taus0))
    end
    return lat, taus0
end


"""
    refine_at_ws(p, ring; t=0.3, levels=8, jump=4.0) -> ring

Insert geometrically graded nodes on both sides of every point where the ring crosses W^s(0):
detected as an edge whose image radius (distance of the orbit at time t from the z-axis) jumps by
more than `jump` times the median jump; the crossing is located by bisection.
"""
function refine_at_ws(p::LorenzParams, ring; t=0.3, levels=8, jump=4.0)
    M = length(ring)
    rad(x) = (y = flow(x, p, t; h=1e-3); hypot(y[1], y[2]))
    r = [rad(x) for x in ring]
    dr = [abs(r[mod1(m+1, M)] - r[m]) for m in 1:M]
    out = SVector{3,Float64}[]
    for m in 1:M
        a = ring[m]; b = ring[mod1(m+1, M)]
        push!(out, a)
        if dr[m] > jump * max(dr[mod1(m-1, M)], dr[mod1(m+1, M)])
            mid = (r[m] + r[mod1(m+1, M)]) / 2; lo, hi = 0.0, 1.0; sa = sign(r[m] - mid)
            for _ in 1:45
                sm = (lo + hi) / 2
                x = (1 - sm) * a + sm * b
                sign(rad(x) - mid) == sa ? (lo = sm) : (hi = sm)
            end
            sstar = (lo + hi) / 2
            for j in 1:levels; push!(out, (1 - sstar * (1 - 0.5^j)) * a + (sstar * (1 - 0.5^j)) * b); end
            for j in levels:-1:1; sj = sstar + (1 - sstar) * 0.5^j; push!(out, (1 - sj) * a + sj * b); end
        end
    end
    return out
end

"""
    chamber_surface(p, A, S; M=60, L=40, pad_top=0.5, push=0.5) -> (points, tris, parts)

`A`, `S` are `(J+1) x (K+1)` matrices of `SVector{3}` (arrival and start nodes of the L tube).
Returns all distinct surface points, triangles (triples of indices) and a NamedTuple `parts` of
triangle index ranges: `top_band` (P and N arrival bands), `top_free`, `lateral`, `bottom_band`
(S and M(S)), `bottom_free`.
"""
function chamber_surface(p::LorenzParams, A, S, plane; M=60, L=40, pad_top=0.5, push=0.5, blend0=0.6, disks=true, wr=0.0, common=0.0, reparam=0.0, ws_levels=0, bulge=0.005)
    J1, K1 = size(A); J, K = J1 - 1, K1 - 1
    key(x) = (x[1], x[2], x[3])
    pts = SVector{3,Float64}[]; index = Dict{NTuple{3,Float64},Int}()
    function pid(x)
        k = key(x)
        get!(index, k) do
            push!(pts, SVector{3,Float64}(x)); length(pts)
        end
    end
    tris = NTuple{3,Int}[]
    parts = Dict{Symbol,UnitRange{Int}}()
    function add_range!(name, f)
        a = length(tris) + 1; f(); parts[name] = a:length(tris)
    end
    bt = band_triangles(J, K)
    PN = [A, map(mirror, A)]
    # ---- top: bands
    add_range!(:top_band, () -> begin
        for B in PN, t in bt
            push!(tris, ntuple(i -> pid(B[t[i][1]+1, t[i][2]+1]), 3))
        end
    end)
    topband_ids = unique(reduce(vcat, [collect(t) for t in tris[parts[:top_band]]]))
    # ---- top outer loop
    chart(x) = (x[1], x[2])
    bandpts = [pts[i] for i in topband_ids]
    H = convex_hull([chart(x) for x in bandpts])
    Ho = chaikin(offset_convex(H, pad_top), 3)
    loop2 = resample_closed(Ho, M)
    # strictly convex ring: smooth radial bulge removes exactly collinear nodes (degenerate boundary triangles)
    let cx = sum(c[1] for c in loop2) / M, cy = sum(c[2] for c in loop2) / M
        loop2 = [begin
            d = (c[1] - cx, c[2] - cy); nd = hypot(d...)
            (c[1] + bulge * sin(2pi * 5 * (m - 1) / M) * d[1] / nd, c[2] + bulge * sin(2pi * 5 * (m - 1) / M) * d[2] / nd)
        end for (m, c) in enumerate(loop2)]
    end
    # top surface: envelope of the plane fitted through the P band and its mirror (smooth z on the ring)
    Am = hcat([[x[1], x[2], 1.0] for x in vec(A)]...)'
    cf = Am \ [x[3] for x in vec(A)]
    zPf(x, y) = cf[1] * x + cf[2] * y + cf[3]
    zNf(x, y) = zPf(-x, -y)
    topmax = sum(zPf(x[1], x[2]) - zNf(x[1], x[2]) for x in vec(A)) >= 0
    zof(c) = topmax ? max(zPf(c[1], c[2]), zNf(c[1], c[2])) : min(zPf(c[1], c[2]), zNf(c[1], c[2]))
    toploop = [SVector(c[1], c[2], zof(c)) for c in loop2]
    if ws_levels > 0
        toploop = refine_at_ws(p, toploop; levels=ws_levels)
        M = length(toploop)
    end
    toploop_ids = [pid(x) for x in toploop]
    # ---- lateral: orbit-following images with outward push
    g0, nrm = plane
    gN, nN = mirror(g0), mirror(nrm)
    lat = Matrix{SVector{3,Float64}}(undef, M, L + 1)
    taus = zeros(M); dest = zeros(Int, M)       # dest = +1 (P plane, L tube) or -1 (N plane, R tube)
    for m in 1:M
        q = toploop[m]
        tP = try; flow_to_plane(p, q, g0, nrm)[2]; catch; Inf; end
        tN = try; flow_to_plane(p, q, gN, nN)[2]; catch; Inf; end
        (isinf(tP) && isinf(tN)) && error("top loop node $m: orbit crosses neither the P nor the N start plane")
        taus[m] = min(tP, tN); dest[m] = tP <= tN ? 1 : -1
    end
    if wr > 0
        lat, _ = advect_walls(p, toploop, taus, dest, g0, nrm; L=L, wr=wr, common=common, reparam=reparam, verbose_adv=false)
    else
        # common-time slices, blended into the per-node plane-crossing times only near the bottom
        tref = sort(taus)[div(M, 2)]
        theta(lam) = lam <= blend0 ? 0.0 : (u = (lam - blend0) / (1 - blend0); u * u * (3 - 2u))
        for m in 1:M, l in 0:L
            lam = l / L
            lat[m, l+1] = l == 0 ? toploop[m] : flow(toploop[m], p, lam * tref + theta(lam) * (taus[m] - tref); h=1e-3)
        end
        # outward push, robust on thin (hairpin) rings: principal axes of each slice polygon
        uprev = nothing
        smooth(r) = r <= 0 ? 0.0 : r >= 1 ? 1.0 : r * r * (3 - 2r)
        for l in 1:L
            ring = [lat[m, l+1] for m in 1:M]
            c = sum(ring) / M
            C = zeros(2, 2)
            for r in ring; d = [r[1] - c[1], r[2] - c[2]]; C .+= d * d'; end
            ev = eigen(Symmetric(C)); uax = ev.vectors[:, 2]
            if uprev !== nothing && dot(uax, uprev) < 0; uax = -uax; end
            uprev = uax; vax = [-uax[2], uax[1]]
            urel = [(r[1] - c[1]) * uax[1] + (r[2] - c[2]) * uax[2] for r in ring]
            vrel = [(r[1] - c[1]) * vax[1] + (r[2] - c[2]) * vax[2] for r in ring]
            umax = maximum(abs, urel); wv = maximum(abs, vrel)
            for m in 1:M
                sv = vrel[m] / sqrt(vrel[m]^2 + (0.05 * wv + 1e-9)^2)
                su = sign(urel[m]) * smooth((abs(urel[m]) / umax - 0.6) / 0.4)
                pv = sv * vax + su * uax
                lat[m, l+1] = ring[m] + push * (l / L) * SVector(pv[1], pv[2], 0.0)
            end
        end
    end
    add_range!(:lateral, () -> begin
        for l in 0:L-1, m in 1:M
            m2 = mod1(m + 1, M)
            a, b, c, d = pid(lat[m, l+1]), pid(lat[m2, l+1]), pid(lat[m2, l+2]), pid(lat[m, l+2])
            push!(tris, (a, b, c)); push!(tris, (a, c, d))
        end
    end)
    botloop = [lat[m, L+1] for m in 1:M]
    botloop_ids = [pid(x) for x in botloop]
    # ---- bottom bands
    SN = [S, map(mirror, S)]
    add_range!(:bottom_band, () -> begin
        for B in SN, t in bt
            push!(tris, ntuple(i -> pid(B[t[i][1]+1, t[i][2]+1]), 3))
        end
    end)
    bottomband_ids = unique(reduce(vcat, [collect(t) for t in tris[parts[:bottom_band]]]))
    # ---- constrained Delaunay for the two free regions
    function free_triangles(band_tri_range, loop_ids)
        bandtris = tris[band_tri_range]
        ids = unique(vcat(reduce(vcat, [collect(t) for t in bandtris]), loop_ids))
        loc = Dict(id => k for (k, id) in enumerate(ids))
        P2 = [(pts[id][1], pts[id][2]) for id in ids]
        segs = Set{Tuple{Int,Int}}()
        for t in bandtris, (a, b) in ((t[1], t[2]), (t[2], t[3]), (t[3], t[1]))
            push!(segs, (min(loc[a], loc[b]), max(loc[a], loc[b])))
        end
        bn = vcat([loc[i] for i in loop_ids], [loc[loop_ids[1]]])
        # orientation of the loop must be counter-clockwise for the boundary
        poly = [P2[loc[i]] for i in loop_ids]
        area = sum(poly[i][1] * poly[mod1(i+1, length(poly))][2] - poly[mod1(i+1, length(poly))][1] * poly[i][2] for i in eachindex(poly))
        area < 0 && (bn = reverse(bn))
        for id in ids
            id in loop_ids && continue
            point_in_polygon(P2[loc[id]], poly) || error("band node outside the outer loop (chart)")
        end
        tri = triangulate(P2; boundary_nodes=bn, segments=segs, delete_ghosts=true)
        bset = Set(Set(t) for t in bandtris)
        free = NTuple{3,Int}[]
        for T in each_solid_triangle(tri)
            t = (ids[T[1]], ids[T[2]], ids[T[3]])
            Set(t) in bset && continue
            push!(free, t)
        end
        return free
    end
    if disks
        add_range!(:top_free, () -> append!(tris, free_triangles(parts[:top_band], toploop_ids)))
        add_range!(:bottom_free, () -> append!(tris, free_triangles(parts[:bottom_band], botloop_ids)))
    end
    return pts, tris, (; (k => v for (k, v) in parts)...)
end

"""
    chamber_surface2(p, A, S, plane; M=72, L=50, q=4, pad_u=0.6, pad_v=0.6, Vb=0.6, kv=9.0, rho=5.0) -> (points, tris, parts)

Position-based chamber walls. Cross-sections are superellipses centered on the z-axis, with axes
(u, v) = principal axes of the start faces S, M(S) in the (x,y) chart: half-width V(t) = Vb +
(V0 - Vb) exp(-kv t) (collapses slower than the flow contracts, so the long sides are entrance
faces), half-length U(t) = envelope of the orbits' u-motion + rho*t (the end caps move outward
faster than the flow). Top ring on the top surface, bottom ring on the V-shaped start-plane surface.
"""
function chamber_surface2(p::LorenzParams, A, S, plane; M=72, L=50, q=4.0, pad_u=0.6, pad_v=0.6,
                          Vb=0.6, kv=9.0, rho=3.0, freeze=0.7, tend=nothing, envelope_margin=1.0)
    J1, K1 = size(A); J, K = J1 - 1, K1 - 1
    pts = SVector{3,Float64}[]; index = Dict{NTuple{3,Float64},Int}()
    pid(x) = get!(index, (x[1], x[2], x[3])) do; push!(pts, SVector{3,Float64}(x)); length(pts); end
    tris = NTuple{3,Int}[]
    parts = Dict{Symbol,UnitRange{Int}}()
    function add_range!(name, f)
        a = length(tris) + 1; f(); parts[name] = a:length(tris)
    end
    bt = band_triangles(J, K)
    add_range!(:top_band, () -> begin
        for B in (A, map(mirror, A)), t in bt
            push!(tris, ntuple(i -> pid(B[t[i][1]+1, t[i][2]+1]), 3))
        end
    end)
    # chart axes from the start faces
    Sall = vcat(vec(S), map(mirror, vec(S)))
    C = zeros(2, 2); for x in Sall; C .+= [x[1], x[2]] * [x[1], x[2]]'; end
    ev = eigen(Symmetric(C)); uax = ev.vectors[:, 2]; vax = [-uax[2], uax[1]]
    uvof(x) = (x[1] * uax[1] + x[2] * uax[2], x[1] * vax[1] + x[2] * vax[2])
    band = vcat(vec(A), map(mirror, vec(A)))
    U0 = maximum(abs(uvof(x)[1]) for x in band) + pad_u
    V0 = maximum(abs(uvof(x)[2]) for x in band) + pad_v
    ztop = sum(x[3] for x in band) / length(band)
    zS = sum(x[3] for x in Sall) / length(Sall)
    tE = tend === nothing ? log(ztop / zS) / p.b : tend
    ts = [tE * l / L for l in 0:L]
    θ = [2π * (m - 1) / M for m in 1:M]
    sup(θ, U, V) = (U * sign(cos(θ)) * abs(cos(θ))^(2 / q), V * sign(sin(θ)) * abs(sin(θ))^(2 / q))
    zofchart(x, y) = band[argmin([hypot(b[1] - x, b[2] - y) for b in band])][3]
    ring0 = [(let (u, v) = sup(θ[m], U0, V0); (u * uax[1] + v * vax[1], u * uax[2] + v * vax[2]) end) for m in 1:M]
    top3 = [SVector(c[1], c[2], zofchart(c[1], c[2])) for c in ring0]
    # u-envelope of the orbits starting on the top ring
    Uenv = zeros(L + 1)
    for l in 0:L
        Uenv[l+1] = maximum(abs(uvof(flow(top3[m], p, ts[l+1]; h=1e-3))[1]) for m in 1:M)
    end
    Ul = [max(U0, Uenv[l+1] * envelope_margin + rho * ts[l+1]) for l in 0:L]
    for l in 2:L+1; Ul[l] = max(Ul[l], Ul[l-1]); end
    Vl = [Vb + (V0 - Vb) * exp(-kv * ts[l+1]) for l in 0:L]
    lf = round(Int, freeze * L)
    for l in lf+1:L; Ul[l+1] = Ul[lf+1]; Vl[l+1] = Vl[lf+1]; end
    g0, nrm = plane
    gN, nN = mirror(g0), mirror(nrm)
    zplane(g, n, x, y) = g[3] - (n[1] * (x - g[1]) + n[2] * (y - g[2])) / n[3]
    function zbot(x, y)
        u = x * uax[1] + y * uax[2]
        w = clamp(0.5 + u / 0.6, 0.0, 1.0); w = w * w * (3 - 2w)
        return (1 - w) * zplane(gN, nN, x, y) + w * zplane(g0, nrm, x, y)
    end
    lat = Matrix{SVector{3,Float64}}(undef, M, L + 1)
    for l in 0:L, m in 1:M
        if l == 0
            lat[m, 1] = top3[m]
        else
            u, v = sup(θ[m], Ul[l+1], Vl[l+1])
            x = u * uax[1] + v * vax[1]; y = u * uax[2] + v * vax[2]
            wb = let r = (l / L - 0.7) / 0.3; r <= 0 ? 0.0 : r >= 1 ? 1.0 : r * r * (3 - 2r) end
            zb = zbot(x, y)
            zt = top3[m][3]
            zm = max(zt * exp(-p.b * ts[l+1]), zb + 0.3 * (1 - l / L) * (zt - zb))
            z = (1 - wb) * zm + wb * zb
            lat[m, l+1] = SVector(x, y, z)
        end
    end
    toploop_ids = [pid(lat[m, 1]) for m in 1:M]
    add_range!(:lateral, () -> begin
        for l in 0:L-1, m in 1:M
            m2 = mod1(m + 1, M)
            a, b, c, d = pid(lat[m, l+1]), pid(lat[m2, l+1]), pid(lat[m2, l+2]), pid(lat[m, l+2])
            push!(tris, (a, b, c)); push!(tris, (a, c, d))
        end
    end)
    botloop_ids = [pid(lat[m, L+1]) for m in 1:M]
    add_range!(:bottom_band, () -> begin
        for B in (S, map(mirror, S)), t in bt
            push!(tris, ntuple(i -> pid(B[t[i][1]+1, t[i][2]+1]), 3))
        end
    end)
    function free_triangles(band_tri_range, loop_ids)
        bandtris = tris[band_tri_range]
        ids = unique(vcat(reduce(vcat, [collect(t) for t in bandtris]), loop_ids))
        loc = Dict(id => k for (k, id) in enumerate(ids))
        P2 = [(pts[id][1], pts[id][2]) for id in ids]
        segs = Set{Tuple{Int,Int}}()
        for t in bandtris, (a, b) in ((t[1], t[2]), (t[2], t[3]), (t[3], t[1]))
            push!(segs, (min(loc[a], loc[b]), max(loc[a], loc[b])))
        end
        bn = vcat([loc[i] for i in loop_ids], [loc[loop_ids[1]]])
        poly = [P2[loc[i]] for i in loop_ids]
        area = sum(poly[i][1] * poly[mod1(i+1, length(poly))][2] - poly[mod1(i+1, length(poly))][1] * poly[i][2] for i in eachindex(poly))
        area < 0 && (bn = reverse(bn))
        for id in ids
            id in loop_ids && continue
            point_in_polygon(P2[loc[id]], poly) || error("band node outside the outer loop (chart): U0/V0 or bottom dims too small")
        end
        tri = triangulate(P2; boundary_nodes=bn, segments=segs, delete_ghosts=true)
        bset = Set(Set(t) for t in bandtris)
        free = NTuple{3,Int}[]
        for T in each_solid_triangle(tri)
            t = (ids[T[1]], ids[T[2]], ids[T[3]])
            Set(t) in bset && continue
            push!(free, t)
        end
        return free
    end
    add_range!(:top_free, () -> append!(tris, free_triangles(parts[:top_band], toploop_ids)))
    add_range!(:bottom_free, () -> append!(tris, free_triangles(parts[:bottom_band], botloop_ids)))
    return pts, tris, (; (k => v for (k, v) in parts)..., U=Ul, V=Vl, t=ts, uax=uax, vax=vax)
end

"""
    chamber_tets(pts, tris; switches="pYQ") -> Vector{NTuple{4,Int}}

Fill the closed triangulated surface with tetrahedra (indices into `pts`, no points added).
"""
function chamber_tets(pts, tris; switches="pYQ")
    input = TetGen.RawTetGenIO{Cdouble}()
    input.pointlist = Matrix{Cdouble}(reduce(hcat, [collect(x) for x in pts]))
    TetGen.facetlist!(input, Matrix{Int}(reduce(hcat, [collect(t) for t in tris])))
    out = tetrahedralize(input, switches)
    n0 = length(pts)
    allpts = [SVector{3,Float64}(out.pointlist[:, k]) for k in 1:size(out.pointlist, 2)]
    maximum(norm(allpts[k] - pts[k]) for k in 1:n0) < 1e-12 || error("TetGen moved surface points")
    tets = [Tuple(Int.(out.tetrahedronlist[:, k])) for k in 1:size(out.tetrahedronlist, 2)]
    return tets, allpts
end

end # module

module SurfaceCheck
# brute-force self-intersection test for triangulated surfaces (pairs of triangles sharing no vertex)
using LinearAlgebra, StaticArrays
export self_intersections

function seg_tri(p, q, a, b, c; eps=1e-12)
    e1 = b - a; e2 = c - a; d = q - p
    h = cross(d, e2); det = dot(e1, h)
    abs(det) < eps && return false
    f = 1 / det; s = p - a
    u = f * dot(s, h); (u < -eps || u > 1 + eps) && return false
    qv = cross(s, e1); v = f * dot(d, qv); (v < -eps || u + v > 1 + eps) && return false
    t = f * dot(e2, qv)
    return t > eps && t < 1 - eps
end
function tri_tri(A, B)
    for (p, q) in ((A[1], A[2]), (A[2], A[3]), (A[3], A[1]))
        seg_tri(p, q, B[1], B[2], B[3]) && return true
    end
    for (p, q) in ((B[1], B[2]), (B[2], B[3]), (B[3], B[1]))
        seg_tri(p, q, A[1], A[2], A[3]) && return true
    end
    return false
end
function self_intersections(pts, tris; maxreport=20)
    n = length(tris)
    lo = [minimum(hcat([collect(pts[i]) for i in t]...), dims=2)[:] for t in tris]
    hi = [maximum(hcat([collect(pts[i]) for i in t]...), dims=2)[:] for t in tris]
    order = sortperm([l[1] for l in lo])
    found = Tuple{Int,Int}[]
    for ii in 1:n
        i = order[ii]
        for jj in ii+1:n
            j = order[jj]
            lo[j][1] > hi[i][1] && break
            (lo[j][2] > hi[i][2] || hi[j][2] < lo[i][2] || lo[j][3] > hi[i][3] || hi[j][3] < lo[i][3]) && continue
            isempty(intersect(tris[i], tris[j])) || continue
            if tri_tri([pts[k] for k in tris[i]], [pts[k] for k in tris[j]])
                push!(found, (i, j)); length(found) >= maxreport && return found
            end
        end
    end
    return found
end
end

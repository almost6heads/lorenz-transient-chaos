"""
    Chamber2

Construction of the boundary surface of the junction `C` (Section 5.2).

The junction is combinatorially a hexahedron, symmetric under
`M(x,y,z) = (-x,-y,z)`. In the notation of the code (and of the paper):
* Top face `A u G u M(A)` (`A_L u G_t u A_R`): The arrival bands of the
  tubes `L` and `R`, and the free strip `G` between their inner long
  edges. Entrance faces.
* Bottom face `S u F u M(S)` (`D_L u G_b u D_R`): The start faces
  (departure bands) of the tubes `L` and `R`, and the free strip `F`
  between their inner `u`-edges. Exit faces.
* Walls `W1` and `W2 = M(W1)`: From the outer long edge of `A` (and of
  `M(A)`) down to one long side of the bottom row. Entrance faces.
* Caps `K-` and `K+ = M(K-)` (`Xi_-` and `Xi_+`): From the `u`-edge of `A`
  at `ya`, the end segment of `G`, and the `u`-edge of `M(A)` at `-yb`,
  down to the outer `u`-edge of `M(S)`. Exit faces.

Thus the `u`-sides of the arriving tubes (exit faces) continue into the
caps (exit faces), and the `s`-sides of the departing tubes (entrance
faces) continue into the walls (entrance faces). Along every edge of a
glued face, exit meets exit, entrance meets entrance, or an upstream
entrance face meets a downstream exit face.

The lateral surfaces (walls and caps) are built from ring nodes `m`,
each with a top point `x_m` and a bottom target `Q_m`. The natural path
of a node is the orbit of `x_m` up to its landing plane, sampled at time
fractions. The correction `D_m = Q_m - X_nat(m, L)` is expressed in the
local frame (ring tangent `t`, outward normal `n`, flow direction) at
the bottom, and added with a weight that increases from 0 to 1 along
the path, in the transported frame. The sign of the flux through the
lateral surface is then the sign of the normal component `d2` of `D_m`:
For `d2 > 0` (outward) one obtains an entrance face (walls), and for
`d2 < 0` (inward) an exit face (caps).

All computations are in `Float64` arithmetic. They are used only for
the construction, the proof certifies the resulting block exactly.
"""
module Chamber2

using LinearAlgebra, StaticArrays
using DelaunayTriangulation
using ..LorenzTools, ..LoopMesh
using ..Chamber: band_triangles, flow_to_plane

export junction_chamber

# The symmetry M of the Lorenz system

mirror(x) = SVector(-x[1], -x[2], x[3])

"""
    junction_chamber(p, T, Lc, ystar, sigE, plane; I, J, K, L=60, nF=6, nG=8,
                     nWextra=2, h=2e-4, bow=0.03, grade=:cos, retime=0,
                     profile=:linear, beta=1.0, nAu=0) -> (pts, tris, parts, info)

Construct the closed boundary surface of the junction.

The arguments are as follows:
* `T`: The tube from `tube_vertex_coords` (fields `coords`, `yhat`,
  `ystart`), with `I` slabs, `J` label strips, and `K = 1` layer.
* `Lc`: The invariant curve `Lambda`, and `ystar` its label on `W^s(0)`.
* `plane = (g0, nrm)`: The start plane of the tube `L`, near which its
  start face `S` lies.
* `L`: The number of rows of the lateral surfaces.
* `nF`, `nG`: The number of interior nodes on a side of the strips `F`
  and `G`, and `nWextra` the number of additional wall nodes between
  consecutive anchors.
* `bow`: The outward bow of the end segment of `G`, which avoids
  collinear boundary nodes.
* `grade`: The distribution of the rows. With `:cos` they are
  Chebyshev rows, otherwise the exponent of a power law.
* `retime`: The number of retiming iterations of the natural paths.
* `profile`, `beta`: The correction profile along the paths, `:linear`
  (weight `lambda`) or `:equalize` (see the code), blended with weight
  `beta` with the linear one.
* `nAu`: The number of additional cap nodes on the `u`-edges of `A` and
  `M(A)`.

The function returns all distinct surface points `pts`, the triangles
`tris` (triples of indices), and a named tuple `parts` of triangle index
ranges `top_band`, `bottom_band`, `lateral`, `top_free`, `bottom_free`.
The named tuple `info` contains the designed corrections `D`, the weights
`Wt`, the node kinds, and in `lat_kind` the kind (`:wall` or `:cap`) of
every lateral triangle.
"""
function junction_chamber(p::LorenzParams, T, Lc, ystar, sigE, plane; I, J, K, L=60, nF=6, nG=8, nWextra=2, h=2e-4, bow=0.03, grade=:cos, retime=0, profile=:linear, beta=1.0, nAu=0)
    #
    # Boundary surface of the junction
    #

    # The arrival band A (slice I) and the start face S (slice 0) of the
    # tube L, and their labels

    K == 1 || error("junction_chamber assumes K = 1")
    vid(a, b, c) = a * (J+1) * (K+1) + b * (K+1) + c + 1
    A = [SVector{3,Float64}(T.coords[vid(I, j, c)]) for j in 0:J, c in 0:K]
    S = [SVector{3,Float64}(T.coords[vid(0, j, c)]) for j in 0:J, c in 0:K]
    yhat, ys = T.yhat, T.ystart
    ya, yb = yhat[1], yhat[end]

    # The outer row co of A is the one farther from M(A). The wall W1
    # starts there, and it lands on the same row ca of S (by the
    # orientation of the flow)

    dist(c) = sum(norm(A[j, c+1] - mirror(A[jj, cc+1])) for j in 1:J+1, jj in 1:J+1, cc in 0:K)
    co = dist(1) > dist(0) ? 1 : 0
    ci = 1 - co
    ca = co
    g0, nrm = plane
    gN, nN = mirror(g0), mirror(nrm)

    #
    # Label maps
    #

    # The right branch fR (y > y*) of the one-dimensional map, the left
    # branch gL (y < y*) with mirrored label, and the preimage finv on
    # the right branch

    fR(y) = fmap(Lc, y)                         # right branch value (y > y*)
    gL(y) = -fmap(Lc, y)                        # left branch, mirrored label (y < y*)
    br = (ystar + 1e-7, yb + 0.3)
    finv(v) = LoopMesh.fpre(Lc, v; ylo=br[1], yhi=br[2])

    # The natural M(S)-label of the top label l < y*

    nu(l) = finv(gL(l))
    yS1, ySJ = ys[1], ys[end]

    # The left label whose natural M(S)-label is the target (bisection).
    # Near y* the image may leave the bracket, which is treated as "below
    # the target"

    function solve_left(target)
        a, b = ya, ystar - 1e-9
        fa = nu(a) - target
        for _ in 1:60
            m = 0.5 * (a + b)
            fm = try
                nu(m) - target
            catch
                -Inf             # near y* the image may leave the bracket: treat as below target
            end
            if sign(fm) == sign(fa)
                a, fa = m, fm
            else
                b = m
            end
        end
        return 0.5 * (a + b)
    end

    # Compatibility of the caps with the labels, and the label lminus of
    # the top point whose orbit naturally reaches the first label of M(S)

    nuya = nu(ya)
    nuya > ySJ || error("cap compatibility violated: nu(ya) = $nuya <= ystart[end] = $ySJ (reduce e_hi)")
    yb > ySJ || error("cap compatibility violated at yb")
    lminus = solve_left(yS1)

    # Points on the outer row of A at the label l, and on the row c of S
    # (piecewise linear in the labels)

    function Atop(l)
        k = clamp(searchsortedlast(yhat, l), 1, J)
        w = (l - yhat[k]) / (yhat[k+1] - yhat[k])
        return (1 - w) * A[k, co+1] + w * A[k+1, co+1]
    end
    function Spos(l, c)
        k = clamp(searchsortedlast(ys, l), 1, J)
        w = (l - ys[k]) / (ys[k+1] - ys[k])
        return (1 - w) * S[k, c+1] + w * S[k+1, c+1]
    end

    # Affine label maps: Top label -> S label on the + part, and natural
    # M(S)-label -> target M(S)-label on the - part

    bplus(l) = yS1 + (l - yS1) * (ySJ - yS1) / (yb - yS1)                 # + part: top label -> S label
    bplus_inv(s) = yS1 + (s - yS1) * (yb - yS1) / (ySJ - yS1)
    bminus_of_nu(v) = yS1 + (v - yS1) * (ySJ - yS1) / (nuya - yS1)          # - part: natural M(S)-label -> target M(S)-label

    #
    # The ring nodes of the wall W1
    #

    # Labelled anchors: (label, exact top point or nothing, exact bottom
    # target or nothing)

    anchors = Dict{Float64,Tuple{Any,Any}}()
    function addanchor!(l, top, bot)
        old = get(anchors, l, (nothing, nothing))
        anchors[l] = (top === nothing ? old[1] : top, bot === nothing ? old[2] : bot)
    end

    # The nodes of A (outer row), of S (row ca), and of M(S) (row 1-ca)

    for j in 1:J+1
        addanchor!(yhat[j], A[j, co+1], nothing)
    end
    for j in 1:J+1
        addanchor!(j == J+1 ? yb : bplus_inv(ys[j]), nothing, S[j, ca+1])
    end
    for j in 1:J+1
        s = ys[j]
        v = yS1 + (s - yS1) * (nuya - yS1) / (ySJ - yS1)
        l = j == 1 ? lminus : (j == J+1 ? ya : begin
                a, b = ya, lminus
                for _ in 1:60
                    m = 0.5 * (a + b)
                    (nu(m) > v) ? (a = m) : (b = m)
                end
                0.5 * (a + b)
            end)
        addanchor!(l, nothing, mirror(S[j, 2-ca]))
    end

    # The designated nodes on the side of F

    Fl = [yS1 - (yS1 - lminus) * k / (nF + 1) for k in 1:nF]
    for l in Fl
        w = (yS1 - l) / (yS1 - lminus)
        addanchor!(l, nothing, (1 - w) * S[1, ca+1] + w * mirror(S[1, 2-ca]))
    end

    # All labels: The anchors, refined by nWextra nodes in between. There
    # is no refinement inside (lminus, yS1), since every F-label is
    # designated on the bottom

    base = sort(collect(keys(anchors)), rev=true)
    labels = Float64[]
    for k in 1:length(base)-1
        push!(labels, base[k])
        (base[k] <= yS1 + 1e-14 && base[k+1] >= lminus - 1e-14) && continue
        for e in 1:nWextra
            push!(labels, base[k] + (base[k+1] - base[k]) * e / (nWextra + 1))
        end
    end
    push!(labels, base[end])

    # The wall nodes, with their bottom targets Q and landing planes:
    # Labels l >= yS1 land on S, labels l <= lminus on M(S), and the
    # labels in between on the side of F (kind :WF)

    W = NamedTuple[]
    for l in labels
        top, bot = get(anchors, l, (nothing, nothing))
        if l >= yS1
            Q = Spos(bplus(l), ca)
            pl = (g0, nrm)
            kind = :W
        elseif l <= lminus
            v = l <= ya ? nuya : nu(l)
            Q = mirror(Spos(clamp(bminus_of_nu(v), yS1, ySJ), 1 - ca))
            pl = (gN, nN)
            kind = :W
        else
            w = (yS1 - l) / (yS1 - lminus)
            Q = (1 - w) * S[1, ca+1] + w * mirror(S[1, 2-ca])
            pl = l > ystar ? (g0, nrm) : (gN, nN)
            kind = :WF
        end
        bot !== nothing && (Q = bot)

        # Every node landing on F is a designated bottom node (F belongs
        # to the chamber only, and its side carries all of them)

        push!(W, (top=(top === nothing ? Atop(l) : top), Q=Q, plane=pl, kind=kind, label=l, dtop=top !== nothing, dbot=(bot !== nothing) || kind == :WF))
    end
    (W[1].dtop && W[1].dbot && W[end].dtop && W[end].dbot) || error("corner anchors missing")
    Fside1 = vcat([S[1, ca+1]], [n.Q for n in W if n.kind == :WF], [mirror(S[1, 2-ca])])

    #
    # The ring nodes of the cap K-
    #

    # Interior top nodes: A(0,ci), the nodes of the end segment of G, and
    # M(A(J,ci)). The end segment of G is bowed outward (in xy, away from
    # the symmetry axis) by `bow`, which avoids collinear boundary nodes

    ctop = [A[1, ci+1]]
    Gend = mirror(A[J+1, ci+1])
    dG = Gend - A[1, ci+1]
    mid = 0.5 * (Gend + A[1, ci+1])
    bdir = SVector(-dG[2], dG[1], 0.0)
    bdir = normalize(bdir)
    dot(bdir, SVector(mid[1], mid[2], 0.0)) < 0 && (bdir = -bdir)
    for k in 1:nG
        w = k / (nG + 1)
        push!(ctop, A[1, ci+1] + dG * w + bow * 4w * (1 - w) * bdir)
    end
    push!(ctop, Gend)

    # Optional extra (non-designated) cap nodes on the u-edges of A and
    # M(A): The flow surface of a whole u-edge (of length 2 h0) is curved,
    # and a single strip across it has a flux error of the wrong sign
    # near the top

    uA = [A[1, co+1] + (A[1, ci+1] - A[1, co+1]) * (k / (nAu + 1)) for k in 1:nAu]
    uMA = [Gend + (mirror(A[J+1, co+1]) - Gend) * (k / (nAu + 1)) for k in 1:nAu]
    ctopx = vcat(uA, ctop, uMA)
    dtopx = vcat(falses(nAu), trues(length(ctop)), falses(nAu))

    # Bottom targets: Proportional to arc length along the top polygon,
    # on the cap's bottom edge from M(S(J,1-ca)) to M(S(J,ca))

    poly = vcat([A[1, co+1]], ctopx, [mirror(A[J+1, co+1])])
    seg = [norm(poly[k+1] - poly[k]) for k in 1:length(poly)-1]
    cum = cumsum(seg) ./ sum(seg)
    Qa, Qb = mirror(S[J+1, 2-ca]), mirror(S[J+1, ca+1])
    Kn = NamedTuple[]
    for (k, x) in enumerate(ctopx)
        w = cum[k]
        push!(Kn, (top=x, Q=(1 - w) * Qa + w * Qb, plane=(gN, nN), kind=:K, label=NaN, dtop=dtopx[k], dbot=false))
    end
    half = vcat(W, Kn)
    nh = length(half)

    #
    # Natural paths
    #

    # Rows at graded time fractions lamg (finer towards the bottom, where
    # the caps are thin). With grade = :cos these are Chebyshev rows,
    # which are fine at both ends: Thin caps at the bottom, and zippers
    # to the coarse band edges at the top

    lamg = grade == :cos ? [(1 - cos(pi * l / L)) / 2 for l in 0:L] : [1 - (1 - l / L)^grade for l in 0:L]
    Xn = Matrix{SVector{3,Float64}}(undef, nh, L + 1)

    # Landing times on the planes

    taus = zeros(nh)
    Threads.@threads for m in 1:nh
        x = half[m].top
        g, nr = half[m].plane
        _, taus[m] = flow_to_plane(p, x, g, nr; h=h)
    end

    # Sample the orbits at the time fractions

    function natural_paths!()
        Threads.@threads for m in 1:nh
            x = half[m].top
            tau = taus[m]
            Xn[m, 1] = x
            y = x
            for l in 1:L
                dl = lamg[l+1] - lamg[l]
                y = flow(y, p, tau * dl; h=min(h, tau * dl / 4))
                Xn[m, l+1] = y
            end
        end
    end
    natural_paths!()

    # Retime (optional): End each natural path at the point of its orbit
    # nearest (along f) to the target, so that the correction has no
    # component along f. A large along-flow component, transported with
    # the rotating frame, eats into the normal offset and thins the
    # margins of the caps

    for it in 1:retime
        for m in 1:nh
            xe = Xn[m, L+1]
            fe = lorenz(xe, p)
            taus[m] += dot(half[m].Q - xe, fe) / dot(fe, fe)
        end
        natural_paths!()
    end

    # The full ring: half, mirror(half)

    N = 2nh
    Xf = Matrix{SVector{3,Float64}}(undef, N, L + 1)
    for m in 1:nh, l in 1:L+1
        Xf[m, l] = Xn[m, l]
        Xf[nh+m, l] = mirror(Xn[m, l])
    end
    Qf = vcat([n.Q for n in half], [mirror(n.Q) for n in half])
    kinds = vcat([n.kind for n in half], [n.kind for n in half])
    dtop = vcat([n.dtop for n in half], [n.dtop for n in half])
    dbot = vcat([n.dbot for n in half], [n.dbot for n in half])

    #
    # Local frames and corrections
    #

    # Local frames (t along the ring, n outward, e in the direction of f).
    # The cap nodes and the two corners of each cap use the frame of the
    # cap chord (corner to corner) at the same row: The cap is nearly
    # straight across, while the ring bends at the band corners, where a
    # local bisector frame would rotate with the row and turn the inward
    # correction into an outward one

    c0 = sum(Xf[:, 1]) / N
    nW = length(W)
    nK = length(Kn)
    capof = zeros(Int, N)                              # 0 = wall node, else index of the cap (1..4 around the ring)
    capcorners = Dict{Int,Tuple{Int,Int}}()
    for (ic, start) in enumerate((nW, nh + nW))        # cap- after W1 (corner nW), cap+ after W2 (corner nh+nW)
        c1 = start
        c2 = mod1(start + nK + 1, N)
        capcorners[ic] = (c1, c2)
        for m in c1:c1+nK+1
            capof[mod1(m, N)] = ic
        end
    end
    function frame(m, l)
        x = Xf[m, l]
        fh = normalize(lorenz(x, p))
        if capof[m] > 0
            c1, c2 = capcorners[capof[m]]
            t = Xf[c2, l] - Xf[c1, l]
        else
            t = Xf[mod1(m+1, N), l] - Xf[mod1(m-1, N), l]
        end
        t -= dot(t, fh) * fh
        t = normalize(t)
        n = normalize(cross(t, fh))
        return t, n, fh
    end

    # The sign sg which makes n point outward

    sc = sum(dot(frame(m, 1)[2], Xf[m, 1] - c0) for m in 1:N)
    sg = sc >= 0 ? 1.0 : -1.0

    # Cap interior targets: Projection of the natural landing onto the
    # bottom edge of the cap (the outer u-edge of S), so that the interior
    # cap correction is almost purely normal (inward in u). The stretch in
    # s is taken by the corners

    for (ic, (c1, c2)) in capcorners
        a, b = Qf[c1], Qf[c2]
        e = b - a
        for k in 1:nK
            m = mod1(c1 + k, N)
            w = clamp(dot(Xf[m, L+1] - a, e) / dot(e, e), 0.02, 0.98)
            Qf[m] = a + w * e
        end
    end

    # The corners, with their wall neighbor and their cap neighbor

    iscorner = Dict{Int,Tuple{Int,Int}}()     # corner -> (wall neighbor, cap neighbor)
    for (ic, (c1, c2)) in capcorners
        iscorner[c1] = (mod1(c1 - 1, N), mod1(c1 + 1, N))
        iscorner[c2] = (mod1(c2 + 1, N), mod1(c2 - 1, N))
    end

    # Outward normal (in the plane orthogonal to f at node m) of the ring
    # segment between the ring nodes a -> b (in ring order)

    function segnormal(a, b, m, l)
        fh = normalize(lorenz(Xf[m, l], p))
        t = Xf[b, l] - Xf[a, l]
        t -= dot(t, fh) * fh
        return sg * normalize(cross(normalize(t), fh)), fh
    end
    ordered(m, q) = mod1(q - m, N) == 1 ? (m, q) : (q, m)      # segment endpoints in ring order

    # The corrections D in the local frame at the bottom

    D = zeros(N, 3)
    for m in 1:N
        t, n, fh = frame(m, L + 1)
        n *= sg
        d = Qf[m] - Xf[m, L+1]
        D[m, :] = [dot(d, t), dot(d, n), dot(d, fh)]
    end

    # Corners: The final normal offsets of the adjacent wall and cap strips

    Acorner = Dict{Int,NTuple{3,Float64}}()
    for (m, (w, k)) in iscorner
        nw, fh = segnormal(ordered(m, w)..., m, L + 1)
        nc, _ = segnormal(ordered(m, k)..., m, L + 1)
        d = Qf[m] - Xf[m, L+1]
        Acorner[m] = (dot(d, nw), dot(d, nc), dot(d, fh))
    end

    # Correction profile along each path: With :linear the weight is
    # lambda. With :equalize the weight is w = delta/delta(tau), where
    # delta' = sigma(t) delta + eps, delta(0) = 0, and sigma = n.Df.n is
    # the normal expansion rate along the natural path. Then the flow
    # crosses the corrected surface at a nearly constant normal rate eps.
    # This avoids thinning where the flow expands normal to the surface,
    # e.g. at the caps, which lie at the ends of the block in the unstable
    # direction

    tauf = vcat(taus, taus)
    Wt = [lamg[l] for m in 1:N, l in 1:L+1]
    if profile == :equalize
        for m in 1:N
            sig = zeros(L + 1)
            for l in 1:L+1
                _, n, _ = frame(m, l)
                n *= sg
                sig[l] = dot(n, lorenz_jac(Xf[m, l], p) * n)
            end
            G = zeros(L + 1)
            for l in 1:L
                dt = tauf[m] * (lamg[l+1] - lamg[l])
                sb = 0.5 * (sig[l] + sig[l+1])
                G[l+1] = abs(sb * dt) < 1e-8 ? G[l] + dt : exp(sb * dt) * G[l] + (exp(sb * dt) - 1) / sb
            end
            Wt[m, :] = (1 - beta) .* lamg .+ beta .* (G ./ G[end])     # beta < 1 keeps a minimal slope near the top
        end

        # The corners move with the profile of their cap neighbor (the cap
        # strip at a corner then tilts like the cap)

        for (m, (w, k)) in iscorner
            Wt[m, :] = Wt[k, :]
        end
    elseif profile != :linear
        error("unknown profile $profile")
    end

    # The corrected node positions. A corner is moved by the combination
    # of the normals of its two strips which gives both strips their
    # prescribed normal offsets

    X = similar(Xf)
    for m in 1:N, l in 1:L+1
        lam = Wt[m, l]
        if haskey(iscorner, m)
            w, k = iscorner[m]
            nw, fh = segnormal(ordered(m, w)..., m, l)
            nc, _ = segnormal(ordered(m, k)..., m, l)
            aw, ac, a3 = Acorner[m]
            c = dot(nw, nc)
            xy = [1.0 c; c 1.0] \ [lam * aw, lam * ac]
            X[m, l] = Xf[m, l] + xy[1] * nw + xy[2] * nc + lam * a3 * fh
        else
            t, n, fh = frame(m, l)
            n *= sg
            X[m, l] = Xf[m, l] + lam * (D[m, 1] * t + D[m, 2] * n + D[m, 3] * fh)
        end
    end
    for m in 1:N
        X[m, L+1] = Qf[m]
    end

    #
    # Assemble the surface
    #

    # Points with shared indices, and named ranges of triangles

    key(x) = (x[1], x[2], x[3])
    pts = SVector{3,Float64}[]
    index = Dict{NTuple{3,Float64},Int}()
    pid(x) = get!(index, key(x)) do
        push!(pts, SVector{3,Float64}(x))
        length(pts)
    end
    tris = NTuple{3,Int}[]
    parts = Dict{Symbol,UnitRange{Int}}()
    function addr!(name, f)
        a = length(tris) + 1
        f()
        parts[name] = a:length(tris)
    end

    # The four bands, with the triangle pattern of the tubes

    bt = band_triangles(J, K)
    MA = map(mirror, A)
    MS = map(mirror, S)
    addr!(:top_band, () -> for B in (A, MA), t in bt
              push!(tris, ntuple(i -> pid(B[t[i][1]+1, t[i][2]+1]), 3))
          end)
    addr!(:bottom_band, () -> for B in (S, MS), t in bt
              push!(tris, ntuple(i -> pid(B[t[i][1]+1, t[i][2]+1]), 3))
          end)

    # Lateral surfaces: The rows 1..L-1 are complete. The row 0 contains
    # only the designated top nodes, and the row L only the designated
    # bottom nodes, which are joined to the complete rows by zippers

    topidx = [m for m in 1:N if dtop[m]]
    botidx = [m for m in 1:N if dbot[m]]
    lat_kind = Symbol[]
    function zipper!(sub, rowsub, rowfull)

        # sub: The sorted ring indices which exist in the row `rowsub`.
        # The full ring is in the row `rowfull`

        ns = length(sub)
        for a in 1:ns
            ia = sub[a]
            ib = sub[mod1(a+1, ns)]
            span = mod(ib - ia, N)
            span == 0 && (span = N)
            mid = span ÷ 2
            Pa = pid(X[ia, rowsub])
            Pb = pid(X[ib, rowsub])
            for s in 0:span-1
                q1 = mod1(ia + s, N)
                q2 = mod1(ia + s + 1, N)
                apex = s < mid ? Pa : Pb
                push!(tris, (apex, pid(X[q1, rowfull]), pid(X[q2, rowfull])))
                push!(lat_kind, latk(q1, q2))
            end

            # The middle triangle belongs to a cap if the span contains cap
            # nodes (the bottom edges of the caps have no designated nodes)

            push!(tris, (Pa, pid(X[mod1(ia + mid, N), rowfull]), Pb))
            push!(lat_kind, any(iscap(mod1(ia + s, N)) for s in 0:span) ? :cap : latk(ia, ib))
        end
    end

    # A lateral strip between the ring nodes q1, q2 belongs to a cap if
    # both are cap nodes, or one is a cap node and the other the adjacent
    # wall corner (the cap strips end at the corners). Otherwise it
    # belongs to a wall

    iscap(m) = kinds[m] == :K
    latk(q1, q2) = (iscap(q1) || iscap(q2)) ? :cap : :wall
    addr!(:lateral, () -> begin
        zipper!(topidx, 1, 2)
        for l in 2:L-1, m in 1:N
            m2 = mod1(m + 1, N)
            a, b, c, d = pid(X[m, l]), pid(X[m2, l]), pid(X[m2, l+1]), pid(X[m, l+1])
            push!(tris, (a, b, c))
            push!(tris, (a, c, d))
            push!(lat_kind, latk(m, m2))
            push!(lat_kind, latk(m, m2))
        end
        zipper!(botidx, L + 1, L)
    end)

    # The top free strip G: The polygon of the inner row of A (0..J), the
    # nodes of G+ = M(G-), the inner row of M(A), and the nodes of G-

    Gm = ctop[2:end-1]                                   # interior G- nodes (from A(0,ci) towards M(A(J,ci)))
    Gp = [mirror(x) for x in Gm]                         # from M(A(0,ci)) towards A(J,ci)
    Gpoly = vcat([A[j, ci+1] for j in 1:J+1], reverse(Gp), [MA[j, ci+1] for j in 1:J+1], reverse(Gm))
    addr!(:top_free, () -> append!(tris, polygon_triangles(Gpoly, pid)))

    # The bottom free strip F: Between side 1 (from S(0,ca) to
    # M(S(0,1-ca))) and side 2 = mirror(side 1), reversed

    s1 = Fside1
    s2 = reverse([mirror(x) for x in Fside1])     # s2 from S(0,1-ca) ... to M(S(0,ca))
    addr!(:bottom_free, () -> for k in 1:length(s1)-1
              a, b, c, d = pid(s1[k]), pid(s1[k+1]), pid(s2[k+1]), pid(s2[k])
              push!(tris, (a, b, c))
              push!(tris, (a, c, d))
          end)

    # Return the surface and the construction data

    info = (D=D, Wt=Wt, kinds=kinds, sg=sg, co=co, ci=ci, ca=ca, lminus=lminus, nuya=nuya, N=N, L=L, lat_kind=lat_kind, X=X, Xnat=Xf)
    return pts, tris, (; (k => v for (k, v) in parts)...), info
end

"""
    polygon_triangles(poly, pid) -> Vector{NTuple{3,Int}}

Triangulate a simple closed polygon in `R^3` without interior points.

The polygon is projected to its best-fit plane, and triangulated there
by a constrained Delaunay triangulation. The function `pid` maps the
polygon points to their indices.
"""
function polygon_triangles(poly, pid)
    #
    # Triangulate a nearly planar polygon
    #

    # Best-fit plane from the singular value decomposition

    n = length(poly)
    c = sum(poly) / n
    M = hcat([collect(x - c) for x in poly]...)
    F = svd(M)
    e1 = F.U[:, 1]
    e2 = F.U[:, 2]
    P2 = [(dot(collect(x - c), e1), dot(collect(x - c), e2)) for x in poly]

    # The boundary has to be oriented counterclockwise

    area = sum(P2[i][1] * P2[mod1(i+1, n)][2] - P2[mod1(i+1, n)][1] * P2[i][2] for i in 1:n)
    bn = collect(1:n)
    area < 0 && (bn = reverse(bn))
    push!(bn, bn[1])

    # Constrained Delaunay triangulation

    tri = triangulate(P2; boundary_nodes=bn, delete_ghosts=true)
    out = NTuple{3,Int}[]
    for T in each_solid_triangle(tri)
        push!(out, (pid(poly[T[1]]), pid(poly[T[2]]), pid(poly[T[3]])))
    end
    return out
end

end # module

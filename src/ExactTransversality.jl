"""
    ExactTransversality

Exact (rational arithmetic) verification that a polyhedral/ruled cell complex in R^3 is an isolating block for a
polynomial vector field, in the sense of first-order transversality:

* every boundary 2-face is strictly exit (f·n_out > 0 on the closed face) or strictly entrance (< 0),
* every boundary edge is an exit, entrance or external-tangency point (never pass-through),
* every boundary vertex likewise.

Cells are tetrahedra `(:tet, (a,b,c,d))` and prisms `(:prism, (A1,A2,A3,B1,B2,B3))`. A prism is the ruled solid
P(β, w) = (1-w) Σ β_i A_i + w Σ β_i B_i (β in the standard simplex, w in [0,1]); its lateral faces are bilinear patches
(A_i, A_j, B_j, B_i). Coordinates are given as exact rationals (`exactify` converts Float64 exactly).

Method:
* Faces: the flux g = f(x)·n_out is a polynomial on the face (degree 2 on a planar triangle for quadratic f, degree
  (3,3) on a bilinear patch). Its Bernstein coefficients on the face (and on subdivisions, if needed) are computed
  exactly; all coefficients > 0 (< 0) certify a strict sign on the closed face. g ≠ 0 also certifies n ≠ 0.
* Orientation: tetrahedra by the opposite vertex; prisms through the cell map, whose Jacobian sign is certified by
  Bernstein coefficients (`cell_jacobian_sign`); the outward normal of a face is then fixed by one exact evaluation.
* Edges: where two strictly exit (or two strictly entrance) faces meet, every edge point is an exit (entrance) point,
  whatever the dihedral angle. Where an exit face meets an entrance face, the edge must be convex along its whole
  length: n_1·d_2 < 0 and n_2·d_1 < 0, with n_i the outward normal of face i and d_i the inward transverse tangent of
  face i along the edge (polynomials of degree ≤ 2 in the edge parameter, certified by Bernstein coefficients).
  Then every edge point is an external tangency.
* Vertices: f(v) is tested exactly against the tangent cones of the incident cells (spanned by the cell edges at v);
  the class must be consistent with the adjacent faces (no forward-inside vertex on an exit face, no backward-inside
  vertex on an entrance face), so that the exit and entrance sets are the closed unions of the exit/entrance faces.

All functions take the vector field `vf(x::SVector{3,Rational{BigInt}}) -> SVector{3,Rational{BigInt}}`.
"""
module ExactTransversality

using StaticArrays, LinearAlgebra

export Q, exactify, Patch, cell_faces, cell_jacobian_sign, boundary_patches, face_sign, edge_convex,
       vertex_cone_class, check_cells, face_multiplicity, boundary_separation, vertex_links, patch_injective,
       boundary_components, interior_face_orientation

const Q = Rational{BigInt}
const V3 = SVector{3,Q}

"""    exactify(x) -> SVector{3,Rational{BigInt}}   (exact conversion of a Float64 point)"""
exactify(x) = V3(Q(x[1]), Q(x[2]), Q(x[3]))

"""
    Patch(kind, v, sgn, cell)

A boundary face: `kind` is `:tri` (vertices p1,p2,p3; point Σ β_i p_i; normal (p2-p1)×(p3-p1)) or `:quad`
(vertices q1,q2,q3,q4 in cyclic order; x(s,w) = (1-w)((1-s)q1 + s q2) + w((1-s)q4 + s q3); normal x_s × x_w).
The outward normal is `sgn` times that normal. `cell` is the index of the cell the face belongs to.
"""
struct Patch
    kind::Symbol
    v::Vector{Int}
    sgn::Int
    cell::Int
end

# ---------------- geometry of a patch
quadpt(q, s, w) = (1 - w) * ((1 - s) * q[1] + s * q[2]) + w * ((1 - s) * q[4] + s * q[3])
quad_xs(q, s, w) = (1 - w) * (q[2] - q[1]) + w * (q[3] - q[4])
quad_xw(q, s, w) = (1 - s) * (q[4] - q[1]) + s * (q[3] - q[2])
pts(P::Patch, X) = [X[i] for i in P.v]

# Bernstein (degree 3) collocation at t = 0, 1/3, 2/3, 1 and its inverse
const T3 = Q[0, 1//3, 2//3, 1]
const M3 = [Q(binomial(3, k)) * T3[i]^k * (1 - T3[i])^(3 - k) for i in 1:4, k in 0:3]
const M3inv = inv(M3)

"""Sign of g(s,w) on [s0,s1]x[w0,w1] from tensor Bernstein coefficients of degree (3,3); subdivides up to `depth`."""
function quad_sign(g, s0, s1, w0, w1, depth)
    V = [g(s0 + (s1 - s0) * T3[i], w0 + (w1 - w0) * T3[j]) for i in 1:4, j in 1:4]
    Bc = M3inv * V * transpose(M3inv)
    all(>(0), Bc) && return 1
    all(<(0), Bc) && return -1
    depth == 0 && return 0
    sm = (s0 + s1) / 2; wm = (w0 + w1) / 2
    r = [quad_sign(g, a, b, c, d, depth - 1) for (a, b) in ((s0, sm), (sm, s1)), (c, d) in ((w0, wm), (wm, w1))]
    all(==(1), r) && return 1
    all(==(-1), r) && return -1
    return 0
end
"""Sign of a quadratic g on the triangle with barycentric-coordinate corners u1,u2,u3 (degree-2 Bernstein); subdivides."""
function tri_sign(g, u1, u2, u3, depth)
    m12 = (u1 + u2) / 2; m13 = (u1 + u3) / 2; m23 = (u2 + u3) / 2
    g1, g2, g3 = g(u1), g(u2), g(u3)
    b = (g1, g2, g3, 2g(m12) - (g1 + g2) / 2, 2g(m13) - (g1 + g3) / 2, 2g(m23) - (g2 + g3) / 2)
    all(>(0), b) && return 1
    all(<(0), b) && return -1
    depth == 0 && return 0
    r = (tri_sign(g, u1, m12, m13, depth - 1), tri_sign(g, m12, u2, m23, depth - 1),
         tri_sign(g, m13, m23, u3, depth - 1), tri_sign(g, m12, m23, m13, depth - 1))
    all(==(1), r) && return 1
    all(==(-1), r) && return -1
    return 0
end

"""
    face_sign(P, X, vf; depth=4) -> +1 (strict exit), -1 (strict entrance) or 0 (not certified)

Exact sign of f·n_out on the closed face `P` (degree-2 Bernstein on triangles, (3,3) on bilinear patches; up to
`depth` subdivisions).
"""
function face_sign(P::Patch, X, vf; depth=4)
    p = pts(P, X)
    if P.kind == :tri
        n = P.sgn * cross(p[2] - p[1], p[3] - p[1])
        g(u) = dot(vf(u[1] * p[1] + u[2] * p[2] + u[3] * p[3]), n)
        return tri_sign(g, V3(1, 0, 0), V3(0, 1, 0), V3(0, 0, 1), depth)
    else
        gq(s, w) = dot(vf(quadpt(p, s, w)), P.sgn * cross(quad_xs(p, s, w), quad_xw(p, s, w)))
        return quad_sign(gq, Q(0), Q(1), Q(0), Q(1), depth)
    end
end

# ---------------- cells
"""
    cell_jacobian_sign(kind, v, X) -> +1, -1 or 0

Sign of the Jacobian of the cell map: for a tetrahedron det(b-a, c-a, d-a); for a prism the certified constant sign
of det(P_β1, P_β2, P_w) over the whole cell (linear in β, quadratic in w; Bernstein coefficients), 0 if not certified.
"""
function cell_jacobian_sign(kind, v, X)
    if kind == :tet
        a, b, c, d = (X[i] for i in v)
        return sign(det(hcat(b - a, c - a, d - a)))
    end
    A = (X[v[1]], X[v[2]], X[v[3]]); B = (X[v[4]], X[v[5]], X[v[6]])
    P1(w) = (1 - w) * (A[1] - A[3]) + w * (B[1] - B[3])
    P2(w) = (1 - w) * (A[2] - A[3]) + w * (B[2] - B[3])
    coeffs = Q[]
    for i in 1:3
        J(w) = det(hcat(P1(w), P2(w), B[i] - A[i]))
        j0, j1, jm = J(Q(0)), J(Q(1)), J(Q(1, 2))
        append!(coeffs, (j0, j1, 2jm - (j0 + j1) / 2))
    end
    all(>(0), coeffs) && return 1
    all(<(0), coeffs) && return -1
    return 0
end

"""
    cell_faces(kind, v, X, ci) -> Vector{Patch}

The faces of cell `ci` with outward orientation (exact; for prisms the outward sign is fixed at the face center with
the inward derivative of the cell map, valid when `cell_jacobian_sign` ≠ 0).
"""
function cell_faces(kind, v, X, ci)
    out = Patch[]
    if kind == :tet
        for (f, o) in (((1, 2, 3), 4), ((1, 2, 4), 3), ((1, 3, 4), 2), ((2, 3, 4), 1))
            p1, p2, p3 = X[v[f[1]]], X[v[f[2]]], X[v[f[3]]]
            s = dot(cross(p2 - p1, p3 - p1), X[v[o]] - p1)
            s == 0 && error("degenerate tetrahedron $ci")
            push!(out, Patch(:tri, [v[f[1]], v[f[2]], v[f[3]]], s < 0 ? 1 : -1, ci))
        end
        return out
    end
    A = [X[v[i]] for i in 1:3]; B = [X[v[i]] for i in 4:6]
    Pw = sum(B) / 3 - sum(A) / 3
    for (idx, inward) in (((1, 2, 3), Pw), ((4, 5, 6), -Pw))
        p1, p2, p3 = X[v[idx[1]]], X[v[idx[2]]], X[v[idx[3]]]
        s = dot(cross(p2 - p1, p3 - p1), inward)
        s == 0 && error("degenerate prism end face in cell $ci")
        push!(out, Patch(:tri, [v[idx[1]], v[idx[2]], v[idx[3]]], s < 0 ? 1 : -1, ci))
    end
    for (i, j, k) in ((1, 2, 3), (2, 3, 1), (3, 1, 2))
        q = [A[i], A[j], B[j], B[i]]
        h = Q(1, 2)
        nraw = cross(quad_xs(q, h, h), quad_xw(q, h, h))
        inward = (1 - h) * (A[k] - (A[i] + A[j]) / 2) + h * (B[k] - (B[i] + B[j]) / 2)
        s = dot(nraw, inward)
        s == 0 && error("degenerate prism lateral face in cell $ci")
        push!(out, Patch(:quad, [v[i], v[j], v[j+3], v[i+3]], s < 0 ? 1 : -1, ci))
    end
    return out
end

"""
    boundary_patches(cells, X) -> Vector{Patch}   (faces that belong to exactly one cell)

Faces are identified by their (unordered) vertex sets. For a bilinear face this assumes that the two prisms sharing
it join the same pairs of vertices, i.e., parametrize the same patch. For the tubes of the Lorenz block this follows
from the product structure checked in (P1) of `validate.jl`.
"""
function boundary_patches(cells, X)
    cnt = Dict{Vector{Int},Int}(); all = Patch[]
    for (ci, (kind, v)) in enumerate(cells), P in cell_faces(kind, collect(v), X, ci)
        push!(all, P); k = sort(P.v); cnt[k] = get(cnt, k, 0) + 1
    end
    return [P for P in all if cnt[sort(P.v)] == 1]
end

# ---------------- edges
"""Along the edge a -> b of patch P: functions t -> outward normal n(t) and inward transverse tangent d(t)."""
function edge_frames(P::Patch, X, a, b)
    p = pts(P, X)
    if P.kind == :tri
        n = P.sgn * cross(p[2] - p[1], p[3] - p[1])
        c = X[first(setdiff(P.v, [a, b]))]
        return (t -> n), (t -> c - ((1 - t) * X[a] + t * X[b]))
    end
    uv = Dict(P.v[1] => (Q(0), Q(0)), P.v[2] => (Q(1), Q(0)), P.v[3] => (Q(1), Q(1)), P.v[4] => (Q(0), Q(1)))
    (sa, wa), (sb, wb) = uv[a], uv[b]
    st(t) = (1 - t) * sa + t * sb; wt(t) = (1 - t) * wa + t * wb
    n(t) = P.sgn * cross(quad_xs(p, st(t), wt(t)), quad_xw(p, st(t), wt(t)))
    if wa == wb          # edge along s at w = wa: inward is +x_w at w = 0, -x_w at w = 1
        d = t -> (wa == 0 ? 1 : -1) * quad_xw(p, st(t), wa)
    else                 # edge along w at s = sa
        d = t -> (sa == 0 ? 1 : -1) * quad_xs(p, sa, wt(t))
    end
    return n, d
end
function interval_neg(h, t0, t1, depth)       # h quadratic on [t0,t1]: certify h < 0 (degree-2 Bernstein)
    h0, h1, hm = h(t0), h(t1), h((t0 + t1) / 2)
    b = (h0, h1, 2hm - (h0 + h1) / 2)
    all(<(0), b) && return true
    depth == 0 && return false
    tm = (t0 + t1) / 2
    return interval_neg(h, t0, tm, depth - 1) && interval_neg(h, tm, t1, depth - 1)
end
"""
    edge_convex(P1, P2, X, a, b; depth=6) -> Bool

Certifies that the boundary edge a–b, where patches P1 and P2 meet, is convex along its whole length
(n_1·d_2 < 0 and n_2·d_1 < 0).
"""
function edge_convex(P1::Patch, P2::Patch, X, a, b; depth=6)
    n1, d1 = edge_frames(P1, X, a, b); n2, d2 = edge_frames(P2, X, a, b)
    return interval_neg(t -> dot(n1(t), d2(t)), Q(0), Q(1), depth) && interval_neg(t -> dot(n2(t), d1(t)), Q(0), Q(1), depth)
end

# ---------------- vertices
"""Edge directions from vertex x of a cell (they span its tangent cone at x)."""
function cell_cone(kind, v, X, x)
    i = findfirst(==(x), v)
    if kind == :tet
        return [X[w] - X[x] for w in v if w != x]
    end
    if i <= 3
        j, k = mod1(i + 1, 3), mod1(i + 2, 3)
        return [X[v[j]] - X[x], X[v[k]] - X[x], X[v[i+3]] - X[x]]
    else
        i0 = i - 3; j, k = mod1(i0 + 1, 3) + 3, mod1(i0 + 2, 3) + 3
        return [X[v[j]] - X[x], X[v[k]] - X[x], X[v[i0]] - X[x]]
    end
end
"""
    vertex_cone_class(x, incident_cells, X, vf) -> Symbol

`:exit`, `:entrance`, `:tangency`, `:pass_through` or `:degenerate` (f(x) or -f(x) on the boundary of a cell cone),
from the exact solution of [d1 d2 d3] c = ±f(x) for every incident cell.
"""
function vertex_cone_class(x, incident, X, vf)
    f = vf(X[x])
    fin = false; bin = false; deg = false
    for (kind, v) in incident
        D = hcat(cell_cone(kind, v, X, x)...)
        dD = det(D); dD == 0 && return :degenerate
        c = D \ f
        all(>(0), c) && (fin = true)
        all(<(0), c) && (bin = true)
        (all(>=(0), c) && any(==(0), c)) && (deg = true)
        (all(<=(0), c) && any(==(0), c)) && (deg = true)
    end
    deg && return :degenerate
    fin && bin && return :pass_through
    fin && return :entrance
    bin && return :exit
    return :tangency
end

# ---------------- whole check
"""
    check_cells(cells, X, vf; facesign=Dict(), depth=4) -> NamedTuple

Exact check of a cell complex given by `cells` (vector of `(kind, vertex ids)`) over exact points `X`:
Jacobian signs, boundary faces (strict sign), boundary edges (manifold, convex where exit meets entrance) and
boundary vertices (cone classes). `facesign` caches face signs between calls (key: sorted vertex ids, value: sign for
the outward normal of a reference orientation and that normal at the face center).
"""
function check_cells(cells, X, vf; facesign=Dict{Vector{Int},Tuple{Int,V3}}(), depth=4, lk=ReentrantLock())
    jac = zeros(Int, length(cells))
    Threads.@threads for ci in eachindex(cells)
        jac[ci] = cell_jacobian_sign(cells[ci][1], collect(cells[ci][2]), X)
    end
    nbadjac = count(==(0), jac); nneg = count(<(0), jac); npos = count(>(0), jac)
    bp = boundary_patches(cells, X)
    center(P) = P.kind == :tri ? sum(X[i] for i in P.v) / 3 : quadpt(pts(P, X), Q(1, 2), Q(1, 2))
    nrm(P) = (p = pts(P, X); P.kind == :tri ? P.sgn * cross(p[2] - p[1], p[3] - p[1]) :
              P.sgn * cross(quad_xs(p, Q(1, 2), Q(1, 2)), quad_xw(p, Q(1, 2), Q(1, 2))))
    fs = zeros(Int, length(bp))
    Threads.@threads for k in eachindex(bp)
        P = bp[k]; key = sort(P.v)
        cached = lock(lk) do; get(facesign, key, nothing); end
        if cached !== nothing
            s, nref = cached
            fs[k] = dot(nrm(P), nref) > 0 ? s : -s
        else
            s = face_sign(P, X, vf; depth=depth)
            fs[k] = s
            lock(lk) do; facesign[key] = (s, nrm(P)); end
        end
    end
    # edges
    emap = Dict{Tuple{Int,Int},Vector{Int}}()
    for (k, P) in enumerate(bp)
        nv = length(P.v)
        for i in 1:nv
            a, b = P.v[i], P.v[mod1(i + 1, nv)]
            push!(get!(emap, minmax(a, b), Int[]), k)
        end
    end
    elist = collect(emap)
    nonmanifold = count(e -> length(e[2]) != 2, elist)
    emixed = zeros(Int, length(elist)); econv = zeros(Bool, length(elist))
    Threads.@threads for i in eachindex(elist)
        (a, b), ks = elist[i]
        length(ks) == 2 || continue
        s1, s2 = fs[ks[1]], fs[ks[2]]
        if s1 != 0 && s2 != 0 && s1 != s2
            emixed[i] = 1
            econv[i] = edge_convex(bp[ks[1]], bp[ks[2]], X, a, b)
        end
    end
    # vertices
    inc = Dict{Int,Vector{Int}}()
    for (ci, (kind, v)) in enumerate(cells), x in v; push!(get!(inc, x, Int[]), ci); end
    bverts = unique(vcat([P.v for P in bp]...))
    vcls = Vector{Symbol}(undef, length(bverts))
    Threads.@threads for i in eachindex(bverts)
        x = bverts[i]
        vcls[i] = vertex_cone_class(x, [(cells[c][1], collect(cells[c][2])) for c in inc[x]], X, vf)
    end
    vcount = Dict(s => count(==(s), vcls) for s in (:exit, :entrance, :tangency, :pass_through, :degenerate))
    # consistency: a vertex of a (closed) exit face must not be forward-inside (class :entrance), a vertex of an
    # entrance face must not be backward-inside (class :exit); otherwise B^- resp. B^+ would not be closed
    vadj = Dict{Int,Set{Int}}()
    for (k, P) in enumerate(bp), x in P.v; push!(get!(vadj, x, Set{Int}()), fs[k]); end
    vincons = count(i -> (1 in vadj[bverts[i]] && vcls[i] == :entrance) || (-1 in vadj[bverts[i]] && vcls[i] == :exit), eachindex(bverts))
    # isolated points of the exit (entrance) set: vertices in B^- (B^+) that lie on no exit (entrance) face
    viso_exit = count(i -> vcls[i] in (:exit, :tangency) && !(1 in vadj[bverts[i]]), eachindex(bverts))
    viso_entr = count(i -> vcls[i] in (:entrance, :tangency) && !(-1 in vadj[bverts[i]]), eachindex(bverts))
    return (ncells=length(cells), jac_pos=npos, jac_neg=nneg, jac_uncertified=nbadjac,
            nfaces=length(bp), exit_faces=count(==(1), fs), entrance_faces=count(==(-1), fs), uncertified_faces=count(==(0), fs),
            nedges=length(elist), nonmanifold_edges=nonmanifold, mixed_edges=sum(emixed), mixed_edges_not_convex=sum(emixed) - count(econv),
            nverts=length(bverts), vertices=vcount, inconsistent_vertices=vincons, isolated_exit_vertices=viso_exit,
            isolated_entrance_vertices=viso_entr, patches=bp, facesigns=fs)
end

# ---------------- embedding ingredients
"""
    face_multiplicity(cells, X) -> Dict(multiplicity => number of faces)

Each face of a 3-dimensional cell complex must belong to one cell (boundary) or two cells (interior).
"""
function face_multiplicity(cells, X)
    cnt = Dict{Vector{Int},Int}()
    for (ci, (kind, v)) in enumerate(cells), P in cell_faces(kind, collect(v), X, ci)
        k = sort(P.v); cnt[k] = get(cnt, k, 0) + 1
    end
    out = Dict{Int,Int}(); for (_, m) in cnt; out[m] = get(out, m, 0) + 1; end
    return out
end

# candidate separating directions (Float64) for two point sets (separating axis theorem for convex hulls)
function _axes(Pf, Qf)
    ax = SVector{3,Float64}[]
    ep = [Pf[j] - Pf[i] for i in 1:length(Pf) for j in i+1:length(Pf)]
    eq = [Qf[j] - Qf[i] for i in 1:length(Qf) for j in i+1:length(Qf)]
    for E in (ep, eq), i in 1:length(E), j in i+1:length(E); push!(ax, cross(E[i], E[j])); end
    for a in ep, b in eq; push!(ax, cross(a, b)); end
    push!(ax, sum(Qf) / length(Qf) - sum(Pf) / length(Pf))
    return [a for a in ax if norm(a) > 1e-300]
end

# separating direction through the origin by linear programming over vertex solutions: n.p >= 1 (p in Pv), n.q <= -1
# (q in Qv), n.e = 0 (e in eqs); returns Float64 candidates (all vertex solutions that are feasible in Float64)
function _lp_dirs(Pv, Qv, eqs)
    rows = vcat([p for p in Pv], [-q for q in Qv])
    out = SVector{3,Float64}[]
    m = length(rows); k = 3 - length(eqs)
    k < 0 && return out
    combos = k == 0 ? [Int[]] : k == 1 ? [[i] for i in 1:m] : k == 2 ? [[i, j] for i in 1:m for j in i+1:m] :
             [[i, j, l] for i in 1:m for j in i+1:m for l in j+1:m]
    for c in combos
        A = vcat([r' for r in rows[c]]..., [e' for e in eqs]...)
        rhs = vcat(ones(length(c)), zeros(length(eqs)))
        abs(det(A)) < 1e-300 && continue
        n = SVector{3,Float64}(A \ rhs)
        all(dot(n, r) >= 1 - 1e-9 for r in rows) && push!(out, n)
    end
    return out
end
_is_edge(P, sh) = any(Set((P.v[i], P.v[mod1(i + 1, length(P.v))])) == Set(sh) for i in 1:length(P.v))
# exact check that the plane {n.x = c} strictly separates (P on one side, Q on the other)
function _sep_exact(n, P, Qs)
    pv = [dot(n, x) for x in P]; qv = [dot(n, x) for x in Qs]
    return maximum(pv) < minimum(qv) || maximum(qv) < minimum(pv)
end
"""
    boundary_separation(patches, X; h=0.5) -> NamedTuple

Certifies that the boundary faces (each contained in the convex hull of its vertices) do not intersect except along
shared vertices/edges: for every pair of faces with overlapping bounding boxes,
* no shared vertex: a plane strictly separating the two vertex sets (separating axis theorem in Float64, then exact
  verification);
* pairs sharing two vertices that do not form a common edge, or three or more vertices, are reported as
  uncertified;
* shared vertices S (one vertex or one edge): a plane through S with the remaining vertices of the two faces strictly
  on opposite sides (exact; candidate planes from the geometry and from the vertex solutions of the separation LP);
  for two planar triangles sharing one vertex v, alternatively: the other two vertices of one triangle strictly on one
  side of the plane of the other (then the triangles meet only in v).
Returns the numbers of tested pairs, of pairs certified by the triangle side test, and of pairs that could not be
certified (with examples).
"""
function boundary_separation(patches, X; h=0.5)
    Xf = [SVector{3,Float64}(Float64.(x)) for x in X]
    nP = length(patches)
    lo = [reduce((a, b) -> min.(a, b), [Xf[i] for i in P.v]) for P in patches]
    hi = [reduce((a, b) -> max.(a, b), [Xf[i] for i in P.v]) for P in patches]
    grid = Dict{NTuple{3,Int},Vector{Int}}()
    key(x) = (floor(Int, x[1] / h), floor(Int, x[2] / h), floor(Int, x[3] / h))
    for k in 1:nP
        a, b = key(lo[k]), key(hi[k])
        for i in a[1]:b[1], j in a[2]:b[2], l in a[3]:b[3]; push!(get!(grid, (i, j, l), Int[]), k); end
    end
    # per-face result slots (race-free under task migration)
    ntest_k = zeros(Int, nP); nadj_k = zeros(Int, nP); nside_k = zeros(Int, nP); fails_k = [Int[] for _ in 1:nP]
    Threads.@threads for k in 1:nP
        a, b = key(lo[k]), key(hi[k]); seen = Set{Int}()
        for i in a[1]:b[1], j in a[2]:b[2], l in a[3]:b[3], m in get(grid, (i, j, l), Int[])
            (m <= k || m in seen) && continue
            push!(seen, m)
            any(hi[k] .< lo[m]) && continue; any(hi[m] .< lo[k]) && continue
            ntest_k[k] += 1
            sh = intersect(patches[k].v, patches[m].v)
            ok = false
            if length(sh) >= 3 || (length(sh) == 2 && !(_is_edge(patches[k], sh) && _is_edge(patches[m], sh)))
                push!(fails_k[k], m); continue             # only "one vertex" or "one common edge" is handled
            end
            if isempty(sh)
                Pq = [X[i] for i in patches[k].v]; Qq = [X[i] for i in patches[m].v]
                for ax in _axes([Xf[i] for i in patches[k].v], [Xf[i] for i in patches[m].v])
                    pv = [dot(ax, Xf[i]) for i in patches[k].v]; qv = [dot(ax, Xf[i]) for i in patches[m].v]
                    if maximum(pv) < minimum(qv) || maximum(qv) < minimum(pv)
                        if _sep_exact(SVector{3,Q}(Q(ax[1]), Q(ax[2]), Q(ax[3])), Pq, Qq); ok = true; break; end
                    end
                end
            else
                nadj_k[k] += 1
                o = X[sh[1]]; of = Xf[sh[1]]
                Pr = [X[i] for i in patches[k].v if !(i in sh)]; Qr = [X[i] for i in patches[m].v if !(i in sh)]
                Prf = [Xf[i] - of for i in patches[k].v if !(i in sh)]; Qrf = [Xf[i] - of for i in patches[m].v if !(i in sh)]
                test(n) = (pv = [dot(n, x - o) for x in Pr]; qv = [dot(n, x - o) for x in Qr];
                           (all(>(0), pv) && all(<(0), qv)) || (all(<(0), pv) && all(>(0), qv)))
                if length(sh) >= 2          # plane through the shared edge: normals formed exactly, perpendicular to it
                    e = X[sh[2]] - o
                    Pe = [x - o for x in Pr]; Qe = [x - o for x in Qr]
                    # n = e x d; d = e x p gives the plane through e perpendicular to the face containing p (nearly
                    # coplanar neighbors along a smooth surface), d = p - q etc. the other configurations
                    nsum = sum(cross(e, p) for p in Pe) + sum(cross(p, e) for p in Qe)
                    ds = vcat([cross(e, p) for p in Pe], [cross(e, q) for q in Qe], [nsum], Pe, Qe,
                              [p - q for p in Pe for q in Qe], [sum(Pe) / length(Pe) - sum(Qe) / length(Qe)])
                    for d in ds
                        n = cross(e, d); n == zero(n) && continue
                        test(n) && (ok = true; break)
                    end
                    if !ok                  # LP with n.e = 0, then exact projection n - (n.e/e.e) e
                        for ax in _lp_dirs(Prf, Qrf, [Xf[sh[2]] - of])
                            n = SVector{3,Q}(Q(ax[1]), Q(ax[2]), Q(ax[3])); n = n - (dot(n, e) / dot(e, e)) * e
                            test(n) && (ok = true; break)
                        end
                    end
                else                        # plane through the shared vertex
                    V = vcat(Prf, Qrf)
                    cands = [cross(V[i], V[j]) for i in 1:length(V) for j in i+1:length(V)]
                    d = sum(Prf) / length(Prf) - sum(Qrf) / length(Qrf)
                    push!(cands, d)
                    # nearly coplanar faces around v on a smooth surface: planes through v containing the surface normal
                    N = sum(cross(Prf[i], Prf[j]) for i in 1:length(Prf) for j in i+1:length(Prf); init=zero(d)) +
                        sum(cross(Qrf[i], Qrf[j]) for i in 1:length(Qrf) for j in i+1:length(Qrf); init=zero(d))
                    if norm(N) > 0
                        Nh = N / norm(N); dp = d - dot(d, Nh) * Nh
                        if norm(dp) > 0
                            dp /= norm(dp); dq = cross(Nh, dp)
                            for th in (0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9, 1.2, -1.2, 1.5, -1.5); push!(cands, cos(th) * dp + sin(th) * dq); end
                        end
                    end
                    for ax in cands
                        norm(ax) > 1e-300 || continue
                        test(SVector{3,Q}(Q(ax[1]), Q(ax[2]), Q(ax[3]))) && (ok = true; break)
                    end
                    if !ok && patches[k].kind == :tri && patches[m].kind == :tri
                        # planar triangles sharing only v: if the other two vertices of one triangle lie strictly on
                        # one side of the plane of the other, the triangles meet only in v (exact)
                        v0 = X[sh[1]]
                        function side(T, U)
                            a, b = [X[i] for i in T.v if i != sh[1]]
                            c, d = [X[i] for i in U.v if i != sh[1]]
                            n = cross(a - v0, b - v0); sc = dot(n, c - v0); sd = dot(n, d - v0)
                            return sc != 0 && sign(sc) == sign(sd)
                        end
                        (side(patches[k], patches[m]) || side(patches[m], patches[k])) && (ok = true; nside_k[k] += 1)
                    end
                    if !ok                  # complete search: vertex solutions of the separation LP
                        for ax in _lp_dirs(Prf, Qrf, SVector{3,Float64}[])
                            test(SVector{3,Q}(Q(ax[1]), Q(ax[2]), Q(ax[3]))) && (ok = true; break)
                        end
                    end
                end
            end
            ok || push!(fails_k[k], m)
        end
    end
    fl = [(k, m) for k in 1:nP for m in fails_k[k]]
    return (pairs=sum(ntest_k), adjacent_pairs=sum(nadj_k), side_tests=sum(nside_k), uncertified=length(fl),
            examples=fl[1:min(end, 20)])
end

"""
    vertex_links(cells; boundary_vertices) -> NamedTuple

Combinatorial manifold test: the link of every vertex v (one triangle per incident cell, spanned by the neighbors of v
along the cell edges: the other three vertices of a tetrahedron; A_j, A_k, B_i for the prism corner A_i) must be a
2-sphere for interior vertices and a disk for boundary vertices (connected; every link edge in two triangles, resp. in
one or two with the edges in one triangle forming a single cycle; Euler characteristic 2 resp. 1).
"""
function vertex_links(cells, bverts::Set{Int})
    tri = Dict{Int,Vector{NTuple{3,Int}}}()
    for (kind, v) in cells
        if kind == :tet
            for i in 1:4; push!(get!(tri, v[i], NTuple{3,Int}[]), Tuple(sort([v[j] for j in 1:4 if j != i]))); end
        else
            for i in 1:3
                j, k = mod1(i + 1, 3), mod1(i + 2, 3)
                push!(get!(tri, v[i], NTuple{3,Int}[]), Tuple(sort([v[j], v[k], v[i+3]])))
                push!(get!(tri, v[i+3], NTuple{3,Int}[]), Tuple(sort([v[j+3], v[k+3], v[i]])))
            end
        end
    end
    bad = Int[]; nint = 0; nbd = 0
    for (x, T) in tri
        ec = Dict{Tuple{Int,Int},Int}()
        for t in T, (a, b) in ((t[1], t[2]), (t[1], t[3]), (t[2], t[3])); ec[(a, b)] = get(ec, (a, b), 0) + 1; end
        V = unique(vcat([collect(t) for t in T]...))
        chi = length(V) - length(ec) + length(T)
        # connectivity of the link (via shared edges)
        par = Dict(t => t for t in T); fnd(t) = (while par[t] != t; par[t] = par[par[t]]; t = par[t]; end; t)
        byedge = Dict{Tuple{Int,Int},Vector{NTuple{3,Int}}}()
        for t in T, e in ((t[1], t[2]), (t[1], t[3]), (t[2], t[3])); push!(get!(byedge, e, NTuple{3,Int}[]), t); end
        for (_, ts) in byedge, t in ts[2:end]; a, b = fnd(ts[1]), fnd(t); a != b && (par[a] = b); end
        conn = length(unique(fnd.(T))) == 1
        if x in bverts
            nbd += 1
            bedges = [e for (e, c) in ec if c == 1]
            # boundary edges must form one cycle: every vertex of degree 2 and connected
            deg = Dict{Int,Int}(); for (a, b) in bedges; deg[a] = get(deg, a, 0) + 1; deg[b] = get(deg, b, 0) + 1; end
            cyc = !isempty(bedges) && all(==(2), values(deg))
            if cyc
                adj = Dict{Int,Vector{Int}}(); for (a, b) in bedges; push!(get!(adj, a, Int[]), b); push!(get!(adj, b, Int[]), a); end
                start = bedges[1][1]; prev = start; cur = adj[start][1]; len = 1
                while cur != start; nxt = adj[cur][1] == prev ? adj[cur][2] : adj[cur][1]; prev, cur = cur, nxt; len += 1; end
                cyc = len == length(bedges)
            end
            ok = conn && all(c -> c <= 2, values(ec)) && cyc && chi == 1
        else
            nint += 1
            ok = conn && all(==(2), values(ec)) && chi == 2
        end
        ok || push!(bad, x)
    end
    return (interior_vertices=nint, boundary_vertices=nbd, bad=length(bad), examples=bad[1:min(end, 10)])
end

"""
    patch_injective(P, X) -> Bool

A bilinear patch is injective if its normals at the four corners have positive scalar product with the normal at the
center n_c: then the projection to the plane orthogonal to n_c is a bilinear map of the square with positive Jacobian
(the Jacobian n(s,w)·n_c is bilinear, hence positive everywhere), i.e. onto a convex quadrilateral, hence injective.
Triangles are injective when they are nondegenerate, which `face_sign` certifies (a strict sign of f·n needs n ≠ 0).
"""
function patch_injective(P::Patch, X)
    P.kind == :tri && return true
    p = pts(P, X); h = Q(1, 2)
    nc = cross(quad_xs(p, h, h), quad_xw(p, h, h))
    return all(dot(cross(quad_xs(p, s, w), quad_xw(p, s, w)), nc) > 0 for s in (Q(0), Q(1)), w in (Q(0), Q(1)))
end

"""    boundary_components(patches) -> number of connected components of the boundary surface (faces joined along edges)"""
function boundary_components(patches)
    par = collect(1:length(patches)); fnd(i) = (while par[i] != i; par[i] = par[par[i]]; i = par[i]; end; i)
    em = Dict{Tuple{Int,Int},Int}()
    for (k, P) in enumerate(patches), i in 1:length(P.v)
        e = minmax(P.v[i], P.v[mod1(i + 1, length(P.v))])
        if haskey(em, e); a, b = fnd(k), fnd(em[e]); a != b && (par[a] = b); else em[e] = k; end
    end
    return length(unique(fnd.(1:length(patches))))
end

"""
    interior_face_orientation(cells, X) -> number of badly oriented interior faces

For every face shared by two cells, the outward normals of the two cells at the face center must point in opposite
directions (the cells lie on opposite sides of the face; with positive Jacobians this means that the cell maps are
consistently oriented). Returns the number of interior faces violating this (0 expected).
"""
function interior_face_orientation(cells, X)
    seen = Dict{Vector{Int},SVector{3,Q}}(); bad = 0
    for (ci, (kind, v)) in enumerate(cells), P in cell_faces(kind, collect(v), X, ci)
        p = pts(P, X); h = Q(1, 2)
        n = P.kind == :tri ? P.sgn * cross(p[2] - p[1], p[3] - p[1]) : P.sgn * cross(quad_xs(p, h, h), quad_xw(p, h, h))
        k = sort(P.v)
        if haskey(seen, k)
            dot(seen[k], n) < 0 || (bad += 1)
        else
            seen[k] = n
        end
    end
    return bad
end

end # module

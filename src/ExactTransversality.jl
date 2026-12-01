"""
    ExactTransversality

Exact verification of the block conditions for cell complexes in `R^3`.

This module certifies, in exact rational arithmetic, that a cell complex
of tetrahedra and ruled prisms is an isolating block for a polynomial
vector field, in the sense of the first-order block criterion
(Lemma 5.1 of the paper):

* Every boundary face is strictly exit (`f.n_out > 0` on the closed
  face) or strictly entrance (`f.n_out < 0` on the closed face).
* Every boundary edge consists of exit points, entrance points, or
  external tangencies, but never of points where the flow passes
  through the boundary.
* The same holds for every boundary vertex.

In addition, the module contains the combinatorial and geometric tests
for the embedding of the complex (Lemma 5.2 of the paper).

# Cells and faces

Cells are given as `(:tet, (a,b,c,d))` or `(:prism, (A1,A2,A3,B1,B2,B3))`
with vertex indices into a vector `X` of exact points. A prism is the
ruled solid

    P(beta, w) = (1-w) * sum_i beta_i A_i + w * sum_i beta_i B_i,

where `beta` lies in the standard 2-simplex and `w` in `[0,1]`. Its end
faces are the triangles `A` and `B`, and its lateral faces are the
bilinear patches with corners `A_i, A_j, B_j, B_i`. Coordinates are
exact rationals, and `exactify` converts `Float64` points exactly.

# Methods

* Faces: The flux `g = f(x).n_out` is a polynomial on the face, of
  degree 2 on a planar triangle (for quadratic `f`), and of degree
  `(3,3)` on a bilinear patch. Its Bernstein coefficients are computed
  exactly, if necessary on subdivisions of the face. If all of them are
  positive (negative), then `g` has a strict sign on the closed face.
  This also certifies `n != 0`.
* Orientation: For a tetrahedron, the outward normal is fixed by the
  opposite vertex. For a prism, the sign of the Jacobian of the cell
  map is certified by Bernstein coefficients (`cell_jacobian_sign`),
  and the outward normal of a face is then fixed by one exact
  evaluation.
* Edges: Where two exit (or two entrance) faces meet, every edge point
  is an exit (entrance) point, whatever the dihedral angle. Where an
  exit face meets an entrance face, the edge has to be convex along
  its whole length, i.e., `n_1.d_2 < 0` and `n_2.d_1 < 0`, where `n_i`
  is the outward normal of face `i`, and `d_i` the inward transverse
  tangent of face `i` along the edge. These are polynomials of degree
  at most 2 in the edge parameter, and they are certified by Bernstein
  coefficients. Then every edge point is an external tangency.
* Vertices: The vector `f(v)` is tested exactly against the tangent
  cones of the incident cells, which are spanned by the cell edges
  at `v`. The resulting class has to be consistent with the adjacent
  faces: No vertex of an exit face may have `f(v)` pointing inside, and
  no vertex of an entrance face may have `-f(v)` pointing inside. Then
  the exit and entrance sets are the closed unions of the exit and
  entrance faces.

All functions take the vector field as a function
`vf(x::SVector{3,Rational{BigInt}}) -> SVector{3,Rational{BigInt}}`.
"""
module ExactTransversality

using StaticArrays, LinearAlgebra

export Q, exactify, Patch, cell_faces, cell_jacobian_sign, boundary_patches, face_sign, edge_convex,
       vertex_cone_class, check_cells, face_multiplicity, boundary_separation, vertex_links, patch_injective,
       boundary_components, interior_face_orientation

"""
    Q

The exact number type `Rational{BigInt}` used for all verified computations.
"""
const Q = Rational{BigInt}

# Exact points in R^3

const V3 = SVector{3,Q}

"""
    exactify(x) -> SVector{3,Rational{BigInt}}

Convert a `Float64` point exactly into a point with rational coordinates.
"""
exactify(x) = V3(Q(x[1]), Q(x[2]), Q(x[3]))

"""
    Patch(kind, v, sgn, cell)

A face of a cell, with an orientation.

The fields are as follows:
* `kind::Symbol`: Either `:tri` or `:quad`.
* `v::Vector{Int}`: The vertex indices. A triangle `:tri` with vertices
  `p1, p2, p3` consists of the points `sum_i beta_i p_i`, and its normal
  is `(p2-p1) x (p3-p1)`. A bilinear patch `:quad` has the vertices
  `q1, q2, q3, q4` in cyclic order, the parametrization
  `x(s,w) = (1-w)((1-s) q1 + s q2) + w((1-s) q4 + s q3)` for `s, w`
  in `[0,1]`, and the normal `x_s x x_w`.
* `sgn::Int`: The outward normal is `sgn` times the above normal.
* `cell::Int`: The index of the cell to which the face belongs.
"""
struct Patch
    kind::Symbol
    v::Vector{Int}
    sgn::Int
    cell::Int
end

###############################################################################
#                                                                             #
#   Geometry of a bilinear patch                                              #
#                                                                             #
###############################################################################

# The point x(s,w) of the bilinear patch with corners q[1], ..., q[4] in
# cyclic order, and its partial derivatives x_s and x_w

quadpt(q, s, w) = (1 - w) * ((1 - s) * q[1] + s * q[2]) + w * ((1 - s) * q[4] + s * q[3])
quad_xs(q, s, w) = (1 - w) * (q[2] - q[1]) + w * (q[3] - q[4])
quad_xw(q, s, w) = (1 - s) * (q[4] - q[1]) + s * (q[3] - q[2])

# The vertex coordinates of a patch

pts(P::Patch, X) = [X[i] for i in P.v]

###############################################################################
#                                                                             #
#   Bernstein sign tests                                                      #
#                                                                             #
###############################################################################

# Collocation matrix of the cubic Bernstein polynomials at the points
# t = 0, 1/3, 2/3, 1, i.e., M3[i,k+1] = binomial(3,k) t_i^k (1-t_i)^(3-k),
# and its exact inverse, which maps values to Bernstein coefficients

const T3 = Q[0, 1//3, 2//3, 1]
const M3 = [Q(binomial(3, k)) * T3[i]^k * (1 - T3[i])^(3 - k) for i in 1:4, k in 0:3]
const M3inv = inv(M3)

"""
    quad_sign(g, s0, s1, w0, w1, depth) -> +1, -1 or 0

Certify the sign of `g(s,w)` on the rectangle `[s0,s1] x [w0,w1]`.

The function `g` has to be a polynomial of degree at most `(3,3)`. Its
tensor Bernstein coefficients on the rectangle are computed exactly from
its values at the `4 x 4` points with coordinates at `0, 1/3, 2/3, 1` of
the edges. The function returns `+1` if all coefficients are positive,
`-1` if all are negative, and otherwise subdivides the rectangle into
four parts, up to `depth` times. If the sign cannot be certified, the
return value is `0`.
"""
function quad_sign(g, s0, s1, w0, w1, depth)
    #
    # Certify the sign of a degree (3,3) polynomial on a rectangle
    #

    # Bernstein coefficients from the values at the collocation points

    V = [g(s0 + (s1 - s0) * T3[i], w0 + (w1 - w0) * T3[j]) for i in 1:4, j in 1:4]
    Bc = M3inv * V * transpose(M3inv)
    all(>(0), Bc) && return 1
    all(<(0), Bc) && return -1
    depth == 0 && return 0

    # Inconclusive, so subdivide into four rectangles

    sm = (s0 + s1) / 2
    wm = (w0 + w1) / 2
    r = [quad_sign(g, a, b, c, d, depth - 1) for (a, b) in ((s0, sm), (sm, s1)), (c, d) in ((w0, wm), (wm, w1))]
    all(==(1), r) && return 1
    all(==(-1), r) && return -1
    return 0
end

"""
    tri_sign(g, u1, u2, u3, depth) -> +1, -1 or 0

Certify the sign of a quadratic function `g` on a triangle.

The triangle has the corners `u1`, `u2`, `u3`, given in barycentric
coordinates of the face. The six Bernstein coefficients of degree 2
are computed exactly from the values of `g` at the corners and at the
edge midpoints. The function returns `+1` if all coefficients are
positive, `-1` if all are negative, and otherwise subdivides the
triangle into four triangles, up to `depth` times. If the sign cannot
be certified, the return value is `0`.
"""
function tri_sign(g, u1, u2, u3, depth)
    #
    # Certify the sign of a quadratic polynomial on a triangle
    #

    # Bernstein coefficients from the values at corners and midpoints

    m12 = (u1 + u2) / 2
    m13 = (u1 + u3) / 2
    m23 = (u2 + u3) / 2
    g1, g2, g3 = g(u1), g(u2), g(u3)
    b = (g1, g2, g3, 2g(m12) - (g1 + g2) / 2, 2g(m13) - (g1 + g3) / 2, 2g(m23) - (g2 + g3) / 2)
    all(>(0), b) && return 1
    all(<(0), b) && return -1
    depth == 0 && return 0

    # Inconclusive, so subdivide into four triangles

    r = (tri_sign(g, u1, m12, m13, depth - 1), tri_sign(g, m12, u2, m23, depth - 1),
         tri_sign(g, m13, m23, u3, depth - 1), tri_sign(g, m12, m23, m13, depth - 1))
    all(==(1), r) && return 1
    all(==(-1), r) && return -1
    return 0
end

"""
    face_sign(P, X, vf; depth=4) -> +1, -1 or 0

Certify the sign of the flux `f.n_out` on the closed face `P`.

The return value is `+1` for a strict exit face, `-1` for a strict
entrance face, and `0` if the sign could not be certified. The flux is
a polynomial of degree 2 on a triangle and of degree `(3,3)` on a
bilinear patch, and its sign is determined from Bernstein coefficients
with up to `depth` subdivisions, see `tri_sign` and `quad_sign`.
"""
function face_sign(P::Patch, X, vf; depth=4)
    #
    # Certify the sign of the flux on a face
    #

    p = pts(P, X)
    if P.kind == :tri

        # Triangle: The normal is constant, and g is a function of the
        # barycentric coordinates u

        n = P.sgn * cross(p[2] - p[1], p[3] - p[1])
        g(u) = dot(vf(u[1] * p[1] + u[2] * p[2] + u[3] * p[3]), n)
        return tri_sign(g, V3(1, 0, 0), V3(0, 1, 0), V3(0, 0, 1), depth)
    else

        # Bilinear patch: The normal x_s x x_w depends on (s,w)

        gq(s, w) = dot(vf(quadpt(p, s, w)), P.sgn * cross(quad_xs(p, s, w), quad_xw(p, s, w)))
        return quad_sign(gq, Q(0), Q(1), Q(0), Q(1), depth)
    end
end

###############################################################################
#                                                                             #
#   Cells: Jacobians and faces                                                #
#                                                                             #
###############################################################################

"""
    cell_jacobian_sign(kind, v, X) -> +1, -1 or 0

Certify the sign of the Jacobian determinant of a cell map.

For a tetrahedron with vertices `a, b, c, d` this is the sign of
`det(b-a, c-a, d-a)`. For a prism, the Jacobian `det(P_beta1, P_beta2,
P_w)` is linear in `beta` and quadratic in `w`. The function returns
its sign if all of its Bernstein coefficients on the reference prism
have the same strict sign, which certifies a constant sign on the whole
closed cell, and `0` otherwise.
"""
function cell_jacobian_sign(kind, v, X)
    #
    # Certify the sign of the Jacobian of a cell
    #

    # Tetrahedron: A single determinant

    if kind == :tet
        a, b, c, d = (X[i] for i in v)
        return sign(det(hcat(b - a, c - a, d - a)))
    end

    # Prism: With beta_3 = 1 - beta_1 - beta_2, the partial derivatives
    # are P_beta1 = P1(w), P_beta2 = P2(w), and P_w = sum_i beta_i (B_i - A_i).
    # The Jacobian is therefore sum_i beta_i J_i(w), and the Bernstein
    # coefficients in beta are the quadratic functions J_i(w), whose
    # Bernstein coefficients in w are J_i(0), J_i(1), 2 J_i(1/2) - (J_i(0) + J_i(1))/2

    A = (X[v[1]], X[v[2]], X[v[3]])
    B = (X[v[4]], X[v[5]], X[v[6]])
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

Determine the faces of the cell `ci` with outward orientation.

For a tetrahedron, the outward direction of a face is determined
exactly from the opposite vertex. For a prism, it is fixed at the
center of the face by the inward derivative of the cell map. This is
valid whenever `cell_jacobian_sign` is nonzero, since then the inward
derivative is transverse to the face everywhere.
"""
function cell_faces(kind, v, X, ci)
    #
    # Faces of a cell with outward orientation
    #

    out = Patch[]

    # Tetrahedron: Each face f with its opposite vertex o

    if kind == :tet
        for (f, o) in (((1, 2, 3), 4), ((1, 2, 4), 3), ((1, 3, 4), 2), ((2, 3, 4), 1))
            p1, p2, p3 = X[v[f[1]]], X[v[f[2]]], X[v[f[3]]]
            s = dot(cross(p2 - p1, p3 - p1), X[v[o]] - p1)
            s == 0 && error("degenerate tetrahedron $ci")
            push!(out, Patch(:tri, [v[f[1]], v[f[2]], v[f[3]]], s < 0 ? 1 : -1, ci))
        end
        return out
    end

    # Prism, end faces: At the center of A and B, the inward derivative
    # is +P_w and -P_w, respectively, with P_w = mean(B) - mean(A)

    A = [X[v[i]] for i in 1:3]
    B = [X[v[i]] for i in 4:6]
    Pw = sum(B) / 3 - sum(A) / 3
    for (idx, inward) in (((1, 2, 3), Pw), ((4, 5, 6), -Pw))
        p1, p2, p3 = X[v[idx[1]]], X[v[idx[2]]], X[v[idx[3]]]
        s = dot(cross(p2 - p1, p3 - p1), inward)
        s == 0 && error("degenerate prism end face in cell $ci")
        push!(out, Patch(:tri, [v[idx[1]], v[idx[2]], v[idx[3]]], s < 0 ? 1 : -1, ci))
    end

    # Prism, lateral faces (A_i, A_j, B_j, B_i): At the center (s,w) = (1/2,1/2),
    # the inward direction points towards the edge from A_k to B_k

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
    boundary_patches(cells, X) -> Vector{Patch}

Determine the boundary faces, i.e., the faces in exactly one cell.

Faces are identified by their unordered vertex sets. For a bilinear
face this assumes that the two prisms sharing it join the same pairs of
vertices, i.e., parametrize the same patch. For the tubes of the Lorenz
block this follows from the product structure checked in (P1) of
`validate.jl`.
"""
function boundary_patches(cells, X)
    #
    # Determine the boundary faces of a cell complex
    #

    # Count how often every face occurs

    cnt = Dict{Vector{Int},Int}()
    all = Patch[]
    for (ci, (kind, v)) in enumerate(cells), P in cell_faces(kind, collect(v), X, ci)
        push!(all, P)
        k = sort(P.v)
        cnt[k] = get(cnt, k, 0) + 1
    end

    # Return the faces which occur only once

    return [P for P in all if cnt[sort(P.v)] == 1]
end

###############################################################################
#                                                                             #
#   Edges                                                                     #
#                                                                             #
###############################################################################

"""
    edge_frames(P, X, a, b) -> (n, d)

Outward normal and inward conormal of the face `P` along its edge.

The edge runs from vertex `a` to vertex `b`, with parameter `t` in
`[0,1]`. The function returns the two functions `t -> n(t)`, the outward
normal of `P`, and `t -> d(t)`, an inward transverse tangent of `P`
along the edge (its inward conormal). Both are polynomials of degree at
most 1 in `t`.
"""
function edge_frames(P::Patch, X, a, b)
    #
    # Normal and conormal of a face along an edge
    #

    p = pts(P, X)

    # Triangle: Constant normal, and the conormal points from the edge
    # towards the third vertex c

    if P.kind == :tri
        n = P.sgn * cross(p[2] - p[1], p[3] - p[1])
        c = X[first(setdiff(P.v, [a, b]))]
        return (t -> n), (t -> c - ((1 - t) * X[a] + t * X[b]))
    end

    # Bilinear patch: Parameters (s,w) of the corners, and the edge as a
    # straight segment in parameter space

    uv = Dict(P.v[1] => (Q(0), Q(0)), P.v[2] => (Q(1), Q(0)), P.v[3] => (Q(1), Q(1)), P.v[4] => (Q(0), Q(1)))
    (sa, wa), (sb, wb) = uv[a], uv[b]
    st(t) = (1 - t) * sa + t * sb
    wt(t) = (1 - t) * wa + t * wb
    n(t) = P.sgn * cross(quad_xs(p, st(t), wt(t)), quad_xw(p, st(t), wt(t)))

    # The conormal is +x_w (+x_s) at w = 0 (s = 0), and -x_w (-x_s) at w = 1 (s = 1)

    if wa == wb          # edge along s at w = wa: inward is +x_w at w = 0, -x_w at w = 1
        d = t -> (wa == 0 ? 1 : -1) * quad_xw(p, st(t), wa)
    else                 # edge along w at s = sa
        d = t -> (sa == 0 ? 1 : -1) * quad_xs(p, sa, wt(t))
    end
    return n, d
end

"""
    interval_neg(h, t0, t1, depth) -> Bool

Certify that the quadratic function `h` is negative on `[t0,t1]`.

The three Bernstein coefficients of degree 2 are computed exactly from
the values at the endpoints and the midpoint. If they are inconclusive,
the interval is bisected, up to `depth` times.
"""
function interval_neg(h, t0, t1, depth)
    #
    # Certify h < 0 for a quadratic h on an interval
    #

    h0, h1, hm = h(t0), h(t1), h((t0 + t1) / 2)
    b = (h0, h1, 2hm - (h0 + h1) / 2)
    all(<(0), b) && return true
    depth == 0 && return false
    tm = (t0 + t1) / 2
    return interval_neg(h, t0, tm, depth - 1) && interval_neg(h, tm, t1, depth - 1)
end

"""
    edge_convex(P1, P2, X, a, b; depth=6) -> Bool

Certify that the boundary edge from `a` to `b` is convex.

The edge is the common edge of the faces `P1` and `P2`. It is convex if
`n_1.d_2 < 0` and `n_2.d_1 < 0` along its whole length, where `n_i` and
`d_i` are the outward normal and the inward conormal of `P_i`, see
`edge_frames`. Both scalar products are polynomials of degree at most
2 in the edge parameter, and their signs are certified by
`interval_neg` with up to `depth` bisections.
"""
function edge_convex(P1::Patch, P2::Patch, X, a, b; depth=6)
    #
    # Certify convexity of a boundary edge
    #

    n1, d1 = edge_frames(P1, X, a, b)
    n2, d2 = edge_frames(P2, X, a, b)
    return interval_neg(t -> dot(n1(t), d2(t)), Q(0), Q(1), depth) &&
           interval_neg(t -> dot(n2(t), d1(t)), Q(0), Q(1), depth)
end

###############################################################################
#                                                                             #
#   Vertices                                                                  #
#                                                                             #
###############################################################################

"""
    cell_cone(kind, v, X, x) -> Vector

Edge directions of a cell at its vertex `x`.

The three returned vectors span the tangent cone of the cell at `x`.
For a tetrahedron they point to the other three vertices. For the prism
corner `A_i` they are `A_j - A_i`, `A_k - A_i`, and `B_i - A_i`, and
analogously for the corners `B_i`.
"""
function cell_cone(kind, v, X, x)
    #
    # Edge directions of a cell at a vertex
    #

    i = findfirst(==(x), v)
    if kind == :tet
        return [X[w] - X[x] for w in v if w != x]
    end
    if i <= 3
        j, k = mod1(i + 1, 3), mod1(i + 2, 3)
        return [X[v[j]] - X[x], X[v[k]] - X[x], X[v[i+3]] - X[x]]
    else
        i0 = i - 3
        j, k = mod1(i0 + 1, 3) + 3, mod1(i0 + 2, 3) + 3
        return [X[v[j]] - X[x], X[v[k]] - X[x], X[v[i0]] - X[x]]
    end
end

"""
    vertex_cone_class(x, incident, X, vf) -> Symbol

Classify a boundary vertex by the position of `f(x)` and `-f(x)`.

For every incident cell, given as `(kind, vertices)` in `incident`,
the system `[d1 d2 d3] c = f(x)` is solved exactly, where the `d_i` are
the edge directions of the cell at `x`, see `cell_cone`. Then `f(x)`
lies in the interior of the cell cone if all `c_i > 0`, and `-f(x)` if
all `c_i < 0`. The return value is one of the following:
* `:entrance`: The vector `f(x)` lies in the interior of some cell cone,
  and `-f(x)` lies outside all cell cones.
* `:exit`: The vector `-f(x)` lies in the interior of some cell cone,
  and `f(x)` lies outside all cell cones.
* `:tangency`: Both `f(x)` and `-f(x)` lie outside all cell cones,
  i.e., the vertex is an external tangency.
* `:pass_through`: Both `f(x)` and `-f(x)` lie inside the tangent cone.
* `:degenerate`: The vector `f(x)` or `-f(x)` lies on the boundary of
  a cell cone, or a cell cone is degenerate.
"""
function vertex_cone_class(x, incident, X, vf)
    #
    # Classify a vertex by the cones of its incident cells
    #

    f = vf(X[x])
    fin = false        # f(x) in the interior of some cell cone
    bin = false        # -f(x) in the interior of some cell cone
    deg = false        # f(x) or -f(x) on the boundary of some cell cone
    for (kind, v) in incident
        D = hcat(cell_cone(kind, v, X, x)...)
        dD = det(D)
        dD == 0 && return :degenerate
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

###############################################################################
#                                                                             #
#   The complete block check                                                  #
#                                                                             #
###############################################################################

"""
    check_cells(cells, X, vf; facesign=Dict(), depth=4, lk=ReentrantLock())
        -> NamedTuple

Check the hypotheses of the first-order block criterion exactly.

The complex is given by `cells`, a vector of `(kind, vertex ids)`, over
the exact points `X`. The function certifies the signs of the cell
Jacobians, the strict sign of the flux on every boundary face, the
convexity of every boundary edge where an exit face meets an entrance
face, and the cone classes of all boundary vertices, see
`vertex_cone_class`. The computations are multithreaded.

The optional dictionary `facesign` caches face signs between calls. Its
keys are sorted vertex ids, and its values are the sign of a face with
respect to a reference orientation, together with the reference normal
at the center of the face. The lock `lk` protects this cache.

# Return values

The function returns a named tuple with the following fields:
* `ncells`, `jac_pos`, `jac_neg`, `jac_uncertified`: The number of
  cells, and how many of them have a certified positive, certified
  negative, or uncertified Jacobian.
* `nfaces`, `exit_faces`, `entrance_faces`, `uncertified_faces`: The
  number of boundary faces, split by their certified type.
* `nedges`, `nonmanifold_edges`: The number of boundary edges, and the
  number of those which do not lie in exactly two boundary faces.
* `mixed_edges`, `mixed_edges_not_convex`: The number of edges where an
  exit face meets an entrance face, and how many of them could not be
  certified as convex.
* `nverts`, `vertices`: The number of boundary vertices, and a
  dictionary with the number of vertices of every class.
* `inconsistent_vertices`: The number of vertices of an exit face of
  class `:entrance`, or of an entrance face of class `:exit`. For a
  block, the exit set and the entrance set are closed only if this
  number is zero.
* `isolated_exit_vertices`, `isolated_entrance_vertices`: The number of
  vertices in the exit (entrance) set which lie on no exit (entrance)
  face. If both numbers are zero, then the exit and entrance sets are
  exactly the closed unions of the exit and entrance faces.
* `patches`, `facesigns`: The boundary faces and their signs.
"""
function check_cells(cells, X, vf; facesign=Dict{Vector{Int},Tuple{Int,V3}}(), depth=4, lk=ReentrantLock())
    #
    # Exact first-order block check of a cell complex
    #

    # Signs of the cell Jacobians

    jac = zeros(Int, length(cells))
    Threads.@threads for ci in eachindex(cells)
        jac[ci] = cell_jacobian_sign(cells[ci][1], collect(cells[ci][2]), X)
    end
    nbadjac = count(==(0), jac)
    nneg = count(<(0), jac)
    npos = count(>(0), jac)

    # Signs of the boundary faces. The normal nrm(P) at the center of
    # the face is used to transfer a cached sign to the orientation of P

    bp = boundary_patches(cells, X)
    function nrm(P)
        p = pts(P, X)
        return P.kind == :tri ? P.sgn * cross(p[2] - p[1], p[3] - p[1]) :
               P.sgn * cross(quad_xs(p, Q(1, 2), Q(1, 2)), quad_xw(p, Q(1, 2), Q(1, 2)))
    end
    fs = zeros(Int, length(bp))
    Threads.@threads for k in eachindex(bp)
        P = bp[k]
        key = sort(P.v)
        cached = lock(lk) do
            get(facesign, key, nothing)
        end
        if cached !== nothing
            s, nref = cached
            fs[k] = dot(nrm(P), nref) > 0 ? s : -s
        else
            s = face_sign(P, X, vf; depth=depth)
            fs[k] = s
            lock(lk) do
                facesign[key] = (s, nrm(P))
            end
        end
    end

    # Boundary edges: Map every edge to its boundary faces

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

    # Edges where an exit face meets an entrance face have to be convex

    emixed = zeros(Int, length(elist))
    econv = zeros(Bool, length(elist))
    Threads.@threads for i in eachindex(elist)
        (a, b), ks = elist[i]
        length(ks) == 2 || continue
        s1, s2 = fs[ks[1]], fs[ks[2]]
        if s1 != 0 && s2 != 0 && s1 != s2
            emixed[i] = 1
            econv[i] = edge_convex(bp[ks[1]], bp[ks[2]], X, a, b)
        end
    end

    # Boundary vertices: Classify them by the cones of their incident cells

    inc = Dict{Int,Vector{Int}}()
    for (ci, (kind, v)) in enumerate(cells), x in v
        push!(get!(inc, x, Int[]), ci)
    end
    bverts = unique(vcat([P.v for P in bp]...))
    vcls = Vector{Symbol}(undef, length(bverts))
    Threads.@threads for i in eachindex(bverts)
        x = bverts[i]
        vcls[i] = vertex_cone_class(x, [(cells[c][1], collect(cells[c][2])) for c in inc[x]], X, vf)
    end
    vcount = Dict(s => count(==(s), vcls) for s in (:exit, :entrance, :tangency, :pass_through, :degenerate))

    # Consistency: A vertex of a closed exit face must not be of class
    # :entrance (f points inside), and a vertex of an entrance face must
    # not be of class :exit (-f points inside). Otherwise B^- or B^+
    # would not be closed

    vadj = Dict{Int,Set{Int}}()
    for (k, P) in enumerate(bp), x in P.v
        push!(get!(vadj, x, Set{Int}()), fs[k])
    end
    vincons = count(i -> (1 in vadj[bverts[i]] && vcls[i] == :entrance) || (-1 in vadj[bverts[i]] && vcls[i] == :exit), eachindex(bverts))

    # Isolated points of the exit (entrance) set: Vertices in B^- (B^+)
    # which lie on no exit (entrance) face

    viso_exit = count(i -> vcls[i] in (:exit, :tangency) && !(1 in vadj[bverts[i]]), eachindex(bverts))
    viso_entr = count(i -> vcls[i] in (:entrance, :tangency) && !(-1 in vadj[bverts[i]]), eachindex(bverts))

    # Return the results

    return (ncells=length(cells), jac_pos=npos, jac_neg=nneg, jac_uncertified=nbadjac,
            nfaces=length(bp), exit_faces=count(==(1), fs), entrance_faces=count(==(-1), fs), uncertified_faces=count(==(0), fs),
            nedges=length(elist), nonmanifold_edges=nonmanifold, mixed_edges=sum(emixed), mixed_edges_not_convex=sum(emixed) - count(econv),
            nverts=length(bverts), vertices=vcount, inconsistent_vertices=vincons, isolated_exit_vertices=viso_exit,
            isolated_entrance_vertices=viso_entr, patches=bp, facesigns=fs)
end

###############################################################################
#                                                                             #
#   Embedding: Combinatorial tests                                            #
#                                                                             #
###############################################################################

"""
    face_multiplicity(cells, X) -> Dict{Int,Int}

Count the faces of a cell complex by the number of cells containing them.

The returned dictionary maps a multiplicity to the number of faces with
this multiplicity. In a 3-dimensional complex with boundary, every face
has to belong to one cell (boundary face) or two cells (interior face).
"""
function face_multiplicity(cells, X)
    #
    # Count faces by multiplicity
    #

    cnt = Dict{Vector{Int},Int}()
    for (ci, (kind, v)) in enumerate(cells), P in cell_faces(kind, collect(v), X, ci)
        k = sort(P.v)
        cnt[k] = get(cnt, k, 0) + 1
    end
    out = Dict{Int,Int}()
    for (_, m) in cnt
        out[m] = get(out, m, 0) + 1
    end
    return out
end

"""
    vertex_links(cells, bverts::Set{Int}) -> NamedTuple

Combinatorial test that a cell complex is a 3-manifold with boundary.

The link of every vertex `v` consists of one triangle per incident cell,
spanned by the neighbors of `v` along the cell edges, i.e., the other
three vertices of a tetrahedron, and `A_j, A_k, B_i` at the prism
corner `A_i`. The link has to be a 2-sphere for interior vertices, and
a disk for the boundary vertices in `bverts`. This is tested as follows:
* Sphere: The link is connected via shared edges, every link edge lies
  in exactly two triangles, and the Euler characteristic is 2.
* Disk: The link is connected via shared edges, every link edge lies in
  one or two triangles, the edges in one triangle form a single cycle,
  and the Euler characteristic is 1.

The function returns the numbers `interior_vertices` and
`boundary_vertices` of tested vertices, the number `bad` of vertices
which fail the test, and up to 10 of them in `examples`.
"""
function vertex_links(cells, bverts::Set{Int})
    #
    # Test the vertex links of a cell complex
    #

    # Collect the link triangles of every vertex

    tri = Dict{Int,Vector{NTuple{3,Int}}}()
    for (kind, v) in cells
        if kind == :tet
            for i in 1:4
                push!(get!(tri, v[i], NTuple{3,Int}[]), Tuple(sort([v[j] for j in 1:4 if j != i])))
            end
        else
            for i in 1:3
                j, k = mod1(i + 1, 3), mod1(i + 2, 3)
                push!(get!(tri, v[i], NTuple{3,Int}[]), Tuple(sort([v[j], v[k], v[i+3]])))
                push!(get!(tri, v[i+3], NTuple{3,Int}[]), Tuple(sort([v[j+3], v[k+3], v[i]])))
            end
        end
    end

    # Test the link of every vertex

    bad = Int[]
    nint = 0
    nbd = 0
    for (x, T) in tri

        # Edge counts and Euler characteristic of the link

        ec = Dict{Tuple{Int,Int},Int}()
        for t in T, (a, b) in ((t[1], t[2]), (t[1], t[3]), (t[2], t[3]))
            ec[(a, b)] = get(ec, (a, b), 0) + 1
        end
        V = unique(vcat([collect(t) for t in T]...))
        chi = length(V) - length(ec) + length(T)

        # Connectivity of the link via shared edges (union-find)

        par = Dict(t => t for t in T)
        function fnd(t)
            while par[t] != t
                par[t] = par[par[t]]
                t = par[t]
            end
            return t
        end
        byedge = Dict{Tuple{Int,Int},Vector{NTuple{3,Int}}}()
        for t in T, e in ((t[1], t[2]), (t[1], t[3]), (t[2], t[3]))
            push!(get!(byedge, e, NTuple{3,Int}[]), t)
        end
        for (_, ts) in byedge, t in ts[2:end]
            a, b = fnd(ts[1]), fnd(t)
            a != b && (par[a] = b)
        end
        conn = length(unique(fnd.(T))) == 1

        if x in bverts

            # Boundary vertex: The link edges in one triangle have to
            # form a single cycle, i.e., every vertex has degree 2 and
            # walking along the edges visits all of them

            nbd += 1
            bedges = [e for (e, c) in ec if c == 1]
            deg = Dict{Int,Int}()
            for (a, b) in bedges
                deg[a] = get(deg, a, 0) + 1
                deg[b] = get(deg, b, 0) + 1
            end
            cyc = !isempty(bedges) && all(==(2), values(deg))
            if cyc
                adj = Dict{Int,Vector{Int}}()
                for (a, b) in bedges
                    push!(get!(adj, a, Int[]), b)
                    push!(get!(adj, b, Int[]), a)
                end
                start = bedges[1][1]
                prev = start
                cur = adj[start][1]
                len = 1
                while cur != start
                    nxt = adj[cur][1] == prev ? adj[cur][2] : adj[cur][1]
                    prev, cur = cur, nxt
                    len += 1
                end
                cyc = len == length(bedges)
            end
            ok = conn && all(c -> c <= 2, values(ec)) && cyc && chi == 1
        else

            # Interior vertex: The link has to be a 2-sphere

            nint += 1
            ok = conn && all(==(2), values(ec)) && chi == 2
        end
        ok || push!(bad, x)
    end

    # Return the results

    return (interior_vertices=nint, boundary_vertices=nbd, bad=length(bad), examples=bad[1:min(end, 10)])
end

"""
    boundary_components(patches) -> Int

Count the connected components of the boundary surface.

Two faces in `patches` are connected if they share an edge.
"""
function boundary_components(patches)
    #
    # Number of components of a surface (union-find over shared edges)
    #

    par = collect(1:length(patches))
    function fnd(i)
        while par[i] != i
            par[i] = par[par[i]]
            i = par[i]
        end
        return i
    end
    em = Dict{Tuple{Int,Int},Int}()
    for (k, P) in enumerate(patches), i in 1:length(P.v)
        e = minmax(P.v[i], P.v[mod1(i + 1, length(P.v))])
        if haskey(em, e)
            a, b = fnd(k), fnd(em[e])
            a != b && (par[a] = b)
        else
            em[e] = k
        end
    end
    return length(unique(fnd.(1:length(patches))))
end

"""
    interior_face_orientation(cells, X) -> Int

Count the badly oriented interior faces of a cell complex.

For every face shared by two cells, the outward normals of the two cells
at the center of the face have to point in opposite directions, i.e.,
the cells lie on opposite sides of the face. If all Jacobians are
positive, this means that the cell maps are consistently oriented. The
function returns the number of interior faces which violate this
condition, and `0` is expected.
"""
function interior_face_orientation(cells, X)
    #
    # Count badly oriented interior faces
    #

    seen = Dict{Vector{Int},SVector{3,Q}}()
    bad = 0
    for (ci, (kind, v)) in enumerate(cells), P in cell_faces(kind, collect(v), X, ci)
        p = pts(P, X)
        h = Q(1, 2)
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

###############################################################################
#                                                                             #
#   Embedding: Injectivity on the boundary                                    #
#                                                                             #
###############################################################################

"""
    patch_injective(P, X) -> Bool

Certify that a bilinear boundary face is injective.

The normals of the patch at its four corners have to have positive
scalar product with the normal `n_c` at its center. Since the scalar
product `n(s,w).n_c` is bilinear in `(s,w)`, it is then positive on the
whole patch. This is the Jacobian of the projection of the patch to the
plane orthogonal to `n_c`, which is a bilinear map of the unit square.
It is therefore a bijection onto a convex quadrilateral, and the patch
is injective. Triangles are injective when they are nondegenerate,
which is certified by `face_sign`, since a strict sign of `f.n`
requires `n != 0`.
"""
function patch_injective(P::Patch, X)
    #
    # Injectivity of a bilinear patch
    #

    P.kind == :tri && return true
    p = pts(P, X)
    h = Q(1, 2)
    nc = cross(quad_xs(p, h, h), quad_xw(p, h, h))
    return all(dot(cross(quad_xs(p, s, w), quad_xw(p, s, w)), nc) > 0 for s in (Q(0), Q(1)), w in (Q(0), Q(1)))
end

"""
    _axes(Pf, Qf) -> Vector

Candidate separating directions for two point sets (in `Float64`).

The candidates are the cross products of pairs of edge vectors, as in
the separating axis theorem for convex hulls, and the vector between
the two centroids. They are only proposals and are checked exactly.
"""
function _axes(Pf, Qf)
    #
    # Candidate separating axes for two point sets
    #

    ax = SVector{3,Float64}[]
    ep = [Pf[j] - Pf[i] for i in 1:length(Pf) for j in i+1:length(Pf)]
    eq = [Qf[j] - Qf[i] for i in 1:length(Qf) for j in i+1:length(Qf)]
    for E in (ep, eq), i in 1:length(E), j in i+1:length(E)
        push!(ax, cross(E[i], E[j]))
    end
    for a in ep, b in eq
        push!(ax, cross(a, b))
    end
    push!(ax, sum(Qf) / length(Qf) - sum(Pf) / length(Pf))
    return [a for a in ax if norm(a) > 1e-300]
end

"""
    _lp_dirs(Pv, Qv, eqs) -> Vector

Candidate separating planes through the origin (in `Float64`).

The function looks for normals `n` with `n.p >= 1` for all `p` in `Pv`,
`n.q <= -1` for all `q` in `Qv`, and `n.e = 0` for all `e` in `eqs`.
It enumerates the vertex solutions of this linear program, i.e., the
solutions with as many active constraints as needed to fix `n`, and
returns those which are feasible in `Float64`. The candidates are
checked exactly by the caller.
"""
function _lp_dirs(Pv, Qv, eqs)
    #
    # Vertex solutions of the separation linear program
    #

    rows = vcat([p for p in Pv], [-q for q in Qv])
    out = SVector{3,Float64}[]
    m = length(rows)
    k = 3 - length(eqs)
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

# Is the pair of vertices sh an edge of the face P?

_is_edge(P, sh) = any(Set((P.v[i], P.v[mod1(i + 1, length(P.v))])) == Set(sh) for i in 1:length(P.v))

"""
    _sep_exact(n, P, Qs) -> Bool

Check exactly that a plane with normal `n` strictly separates `P` and `Qs`.
"""
function _sep_exact(n, P, Qs)
    #
    # Exact strict separation of two point sets
    #

    pv = [dot(n, x) for x in P]
    qv = [dot(n, x) for x in Qs]
    return maximum(pv) < minimum(qv) || maximum(qv) < minimum(pv)
end

"""
    boundary_separation(patches, X; h=0.5) -> NamedTuple

Certify that the boundary faces meet only in shared vertices and edges.

Every face is contained in the convex hull of its vertices. For every
pair of faces with overlapping bounding boxes, the following is
certified in exact arithmetic:
* If the faces share no vertex, then a plane strictly separates the
  two vertex sets. Candidates come from the separating axis theorem
  in `Float64`, see `_axes`.
* If the faces share one vertex or one common edge `S`, then a plane
  through `S` has the remaining vertices of the two faces strictly on
  opposite sides. Candidates come from the geometry and from the vertex
  solutions of the separation linear program, see `_lp_dirs`. For two
  planar triangles sharing one vertex `v`, it suffices alternatively
  that the other two vertices of one triangle lie strictly on one side
  of the plane of the other. Then the triangles meet only in `v`.
* Pairs sharing two vertices which do not form a common edge, or three
  or more vertices, are reported as uncertified.

The pairs are found with a uniform grid of cell size `h`. The function
returns the number `pairs` of tested pairs, the number `adjacent_pairs`
of pairs sharing vertices, the number `side_tests` of pairs certified by
the triangle side test, the number `uncertified` of pairs which could
not be certified, and up to 20 of them in `examples`.
"""
function boundary_separation(patches, X; h=0.5)
    #
    # Pairwise separation of the boundary faces
    #

    # Bounding boxes of the faces (the Float64 coordinates are exact,
    # since the vertices are Float64 numbers converted to rationals)

    Xf = [SVector{3,Float64}(Float64.(x)) for x in X]
    nP = length(patches)
    lo = [reduce((a, b) -> min.(a, b), [Xf[i] for i in P.v]) for P in patches]
    hi = [reduce((a, b) -> max.(a, b), [Xf[i] for i in P.v]) for P in patches]

    # Register every face in all grid cells which meet its bounding box

    grid = Dict{NTuple{3,Int},Vector{Int}}()
    key(x) = (floor(Int, x[1] / h), floor(Int, x[2] / h), floor(Int, x[3] / h))
    for k in 1:nP
        a, b = key(lo[k]), key(hi[k])
        for i in a[1]:b[1], j in a[2]:b[2], l in a[3]:b[3]
            push!(get!(grid, (i, j, l), Int[]), k)
        end
    end

    # Test all pairs (k, m) with m > k and overlapping bounding boxes.
    # The results are collected per face k, which avoids data races

    ntest_k = zeros(Int, nP)
    nadj_k = zeros(Int, nP)
    nside_k = zeros(Int, nP)
    fails_k = [Int[] for _ in 1:nP]
    Threads.@threads for k in 1:nP
        a, b = key(lo[k]), key(hi[k])
        seen = Set{Int}()
        for i in a[1]:b[1], j in a[2]:b[2], l in a[3]:b[3], m in get(grid, (i, j, l), Int[])
            (m <= k || m in seen) && continue
            push!(seen, m)
            any(hi[k] .< lo[m]) && continue
            any(hi[m] .< lo[k]) && continue
            ntest_k[k] += 1
            sh = intersect(patches[k].v, patches[m].v)
            ok = false

            # Only "one shared vertex" or "one common edge" is handled

            if length(sh) >= 3 || (length(sh) == 2 && !(_is_edge(patches[k], sh) && _is_edge(patches[m], sh)))
                push!(fails_k[k], m)
                continue
            end

            if isempty(sh)

                # No shared vertex: Strictly separating plane

                Pq = [X[i] for i in patches[k].v]
                Qq = [X[i] for i in patches[m].v]
                for ax in _axes([Xf[i] for i in patches[k].v], [Xf[i] for i in patches[m].v])
                    pv = [dot(ax, Xf[i]) for i in patches[k].v]
                    qv = [dot(ax, Xf[i]) for i in patches[m].v]
                    if maximum(pv) < minimum(qv) || maximum(qv) < minimum(pv)
                        if _sep_exact(SVector{3,Q}(Q(ax[1]), Q(ax[2]), Q(ax[3])), Pq, Qq)
                            ok = true
                            break
                        end
                    end
                end
            else

                # Shared vertices: A plane through the shared vertex o
                # (and the shared edge) with the remaining vertices Pr
                # and Qr strictly on opposite sides. The test test(n)
                # is exact, and the Float64 versions Prf, Qrf are only
                # used to propose normals

                nadj_k[k] += 1
                o = X[sh[1]]
                of = Xf[sh[1]]
                Pr = [X[i] for i in patches[k].v if !(i in sh)]
                Qr = [X[i] for i in patches[m].v if !(i in sh)]
                Prf = [Xf[i] - of for i in patches[k].v if !(i in sh)]
                Qrf = [Xf[i] - of for i in patches[m].v if !(i in sh)]
                function test(n)
                    pv = [dot(n, x - o) for x in Pr]
                    qv = [dot(n, x - o) for x in Qr]
                    return (all(>(0), pv) && all(<(0), qv)) || (all(<(0), pv) && all(>(0), qv))
                end
                if length(sh) >= 2

                    # Shared edge e: The normals n = e x d are formed
                    # exactly and are perpendicular to e. Here d = e x p
                    # gives the plane through e perpendicular to the face
                    # containing p (for nearly coplanar neighbors along a
                    # smooth surface), and d = p - q etc. the other
                    # configurations

                    e = X[sh[2]] - o
                    Pe = [x - o for x in Pr]
                    Qe = [x - o for x in Qr]
                    nsum = sum(cross(e, p) for p in Pe) + sum(cross(p, e) for p in Qe)
                    ds = vcat([cross(e, p) for p in Pe], [cross(e, q) for q in Qe], [nsum], Pe, Qe,
                              [p - q for p in Pe for q in Qe], [sum(Pe) / length(Pe) - sum(Qe) / length(Qe)])
                    for d in ds
                        n = cross(e, d)
                        n == zero(n) && continue
                        test(n) && (ok = true; break)
                    end

                    # Otherwise use the linear program with n.e = 0, and
                    # the exact projection n - (n.e/e.e) e

                    if !ok
                        for ax in _lp_dirs(Prf, Qrf, [Xf[sh[2]] - of])
                            n = SVector{3,Q}(Q(ax[1]), Q(ax[2]), Q(ax[3]))
                            n = n - (dot(n, e) / dot(e, e)) * e
                            test(n) && (ok = true; break)
                        end
                    end
                else

                    # Shared vertex: Candidate normals from pairs of the
                    # remaining vertices and from the centroids

                    V = vcat(Prf, Qrf)
                    cands = [cross(V[i], V[j]) for i in 1:length(V) for j in i+1:length(V)]
                    d = sum(Prf) / length(Prf) - sum(Qrf) / length(Qrf)
                    push!(cands, d)

                    # For nearly coplanar faces around v on a smooth
                    # surface: Planes through v containing the mean
                    # surface normal N, rotated by a few angles

                    N = sum(cross(Prf[i], Prf[j]) for i in 1:length(Prf) for j in i+1:length(Prf); init=zero(d)) +
                        sum(cross(Qrf[i], Qrf[j]) for i in 1:length(Qrf) for j in i+1:length(Qrf); init=zero(d))
                    if norm(N) > 0
                        Nh = N / norm(N)
                        dp = d - dot(d, Nh) * Nh
                        if norm(dp) > 0
                            dp /= norm(dp)
                            dq = cross(Nh, dp)
                            for th in (0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9, 1.2, -1.2, 1.5, -1.5)
                                push!(cands, cos(th) * dp + sin(th) * dq)
                            end
                        end
                    end
                    for ax in cands
                        norm(ax) > 1e-300 || continue
                        test(SVector{3,Q}(Q(ax[1]), Q(ax[2]), Q(ax[3]))) && (ok = true; break)
                    end

                    # Planar triangles sharing only v: If the other two
                    # vertices of one triangle lie strictly on one side of
                    # the plane of the other, then they meet only in v

                    if !ok && patches[k].kind == :tri && patches[m].kind == :tri
                        v0 = X[sh[1]]
                        function side(T, U)
                            a, b = [X[i] for i in T.v if i != sh[1]]
                            c, d = [X[i] for i in U.v if i != sh[1]]
                            n = cross(a - v0, b - v0)
                            sc = dot(n, c - v0)
                            sd = dot(n, d - v0)
                            return sc != 0 && sign(sc) == sign(sd)
                        end
                        (side(patches[k], patches[m]) || side(patches[m], patches[k])) && (ok = true; nside_k[k] += 1)
                    end

                    # Complete search: Vertex solutions of the linear program

                    if !ok
                        for ax in _lp_dirs(Prf, Qrf, SVector{3,Float64}[])
                            test(SVector{3,Q}(Q(ax[1]), Q(ax[2]), Q(ax[3]))) && (ok = true; break)
                        end
                    end
                end
            end
            ok || push!(fails_k[k], m)
        end
    end

    # Return the results

    fl = [(k, m) for k in 1:nP for m in fails_k[k]]
    return (pairs=sum(ntest_k), adjacent_pairs=sum(nadj_k), side_tests=sum(nside_k), uncertified=length(fl),
            examples=fl[1:min(end, 20)])
end

end # module

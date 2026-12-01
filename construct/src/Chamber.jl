"""
    Chamber

Helper functions for the junction (chamber) `C` of the Lorenz block.

The junction is built in the module `Chamber2`. This module provides
the symmetry `M`, the triangulation pattern of the bands, the flow to
a plane, and the filling of the closed boundary surface of the junction
with tetrahedra by TetGen, without additional points. The module
`SurfaceCheck` at the end of this file tests the boundary surface for
self-intersections.
"""
module Chamber

using LinearAlgebra, StaticArrays
using TetGen
using ..LorenzTools

export mirror, band_triangles, chamber_tets, flow_to_plane

"""
    mirror(x)

The symmetry `M(x,y,z) = (-x,-y,z)` of the Lorenz system.
"""
mirror(x) = SVector(-x[1], -x[2], x[3])

"""
    band_triangles(J, K) -> Vector{NTuple{3,NTuple{2,Int}}}

Triangles of the `(j,k)` lattice of a band, as triples of positions.

The pattern is that of the prisms of the tubes: The quad `(j,k)` is split
into the triangles `[(j,k),(j+1,k),(j+1,k+1)]` and
`[(j,k),(j+1,k+1),(j,k+1)]`, for `0 <= j < J` and `0 <= k < K`.
"""
function band_triangles(J, K)
    #
    # Triangles of a band
    #

    out = NTuple{3,NTuple{2,Int}}[]
    for j in 0:J-1, k in 0:K-1
        push!(out, ((j, k), (j+1, k), (j+1, k+1)))
        push!(out, ((j, k), (j+1, k+1), (j, k+1)))
    end
    return out
end

"""
    flow_to_plane(p, x, g0, nrm; h=2e-3, tmax=5.0) -> (xp, tau)

First crossing of the plane `(y - g0).nrm = 0` along the orbit of `x`.

The point `x` has to lie behind the plane, i.e., `(x - g0).nrm < 0`.
The crossing is located by bisection on the step. The function returns
the crossing point `xp` and its time `tau`.
"""
function flow_to_plane(p::LorenzParams, x::SVector{3,Float64}, g0, nrm; h=2e-3, tmax=5.0)
    #
    # First crossing of a plane
    #

    g(y) = dot(y - g0, nrm)
    t = 0.0
    gx = g(x)
    gx >= 0 && error("flow_to_plane: start point is not behind the plane (g=$gx)")
    while t < tmax
        xn = rk4_step(x, p, h)
        gn = g(xn)
        if gn >= 0

            # Crossing within this step: Bisection on the step size

            lo, hi = 0.0, h
            for _ in 1:50
                mid = 0.5 * (lo + hi)
                if g(rk4_step(x, p, mid)) < 0
                    lo = mid
                else
                    hi = mid
                end
            end
            s = 0.5 * (lo + hi)
            return rk4_step(x, p, s), t + s
        end
        x = xn
        t += h
    end
    error("flow_to_plane: orbit does not reach the plane")
end

"""
    chamber_tets(pts, tris; switches="pYQ") -> (tets, allpts)

Fill a closed triangulated surface with tetrahedra by TetGen.

The surface is given by the points `pts` and the triangles `tris`. The
TetGen switches `pYQ` mesh the piecewise linear complex without
splitting boundary faces. The function checks that TetGen did not move
the surface points, and returns the tetrahedra (indices into `allpts`)
together with all points of the mesh.
"""
function chamber_tets(pts, tris; switches="pYQ")
    #
    # Tetrahedralize the chamber
    #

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

"""
    SurfaceCheck

Brute-force self-intersection test for triangulated surfaces.

This is a floating-point test used during the construction. The proof
certifies the embedding exactly, see `validate.jl`.
"""
module SurfaceCheck

using LinearAlgebra, StaticArrays

export self_intersections

"""
    seg_tri(p, q, a, b, c; eps=1e-12) -> Bool

Does the open segment from `p` to `q` cross the triangle `(a, b, c)`?

This is the Moller-Trumbore test, with the tolerance `eps`.
"""
function seg_tri(p, q, a, b, c; eps=1e-12)
    #
    # Segment-triangle intersection
    #

    e1 = b - a
    e2 = c - a
    d = q - p
    h = cross(d, e2)
    det = dot(e1, h)
    abs(det) < eps && return false
    f = 1 / det
    s = p - a
    u = f * dot(s, h)
    (u < -eps || u > 1 + eps) && return false
    qv = cross(s, e1)
    v = f * dot(d, qv)
    (v < -eps || u + v > 1 + eps) && return false
    t = f * dot(e2, qv)
    return t > eps && t < 1 - eps
end

"""
    tri_tri(A, B) -> Bool

Do the triangles `A` and `B` intersect (some edge crossing the other)?
"""
function tri_tri(A, B)
    #
    # Triangle-triangle intersection
    #

    for (p, q) in ((A[1], A[2]), (A[2], A[3]), (A[3], A[1]))
        seg_tri(p, q, B[1], B[2], B[3]) && return true
    end
    for (p, q) in ((B[1], B[2]), (B[2], B[3]), (B[3], B[1]))
        seg_tri(p, q, A[1], A[2], A[3]) && return true
    end
    return false
end

"""
    self_intersections(pts, tris; maxreport=20) -> Vector{Tuple{Int,Int}}

Pairs of intersecting triangles of a surface which share no vertex.

The candidate pairs are found by sweeping the bounding boxes along the
`x`-axis. At most `maxreport` pairs are returned.
"""
function self_intersections(pts, tris; maxreport=20)
    #
    # Self-intersections of a triangulated surface
    #

    # Bounding boxes, sorted by their lower x-coordinate

    n = length(tris)
    lo = [minimum(hcat([collect(pts[i]) for i in t]...), dims=2)[:] for t in tris]
    hi = [maximum(hcat([collect(pts[i]) for i in t]...), dims=2)[:] for t in tris]
    order = sortperm([l[1] for l in lo])

    # Sweep: Test the pairs with overlapping boxes and no shared vertex

    found = Tuple{Int,Int}[]
    for ii in 1:n
        i = order[ii]
        for jj in ii+1:n
            j = order[jj]
            lo[j][1] > hi[i][1] && break
            (lo[j][2] > hi[i][2] || hi[j][2] < lo[i][2] || lo[j][3] > hi[i][3] || hi[j][3] < lo[i][3]) && continue
            isempty(intersect(tris[i], tris[j])) || continue
            if tri_tri([pts[k] for k in tris[i]], [pts[k] for k in tris[j]])
                push!(found, (i, j))
                length(found) >= maxreport && return found
            end
        end
    end
    return found
end

end

#
# runtests.jl
#
# Unit tests of the module ExactTransversality. Besides configurations
# which have to be certified, they contain negative tests which have to
# be rejected: Tangential faces, reflex exit/entrance edges, pass-through
# and degenerate vertex cones, pinched vertices, folded cells and
# patches, and intersecting faces. In addition, a face sign which can
# only be certified after subdivision.
#
# Usage (from the top folder of this repository):
#
#     julia --project=. test/runtests.jl
#

include(joinpath(@__DIR__, "..", "src", "ExactTransversality.jl"))
using .ExactTransversality, StaticArrays, Test

"""
    cubes(origins) -> (cells, X)

Unit cubes `[ox,ox+1] x [oy,oy+1] x [0,1]`, each split into two prisms.

The prism axis is the `z`-direction, and the triangles lie in the
`x-y`-plane. Shared vertices of adjacent cubes are identified.
"""
function cubes(origins)
    #
    # Unit cubes as two prisms each
    #

    X = SVector{3,Q}[]
    id = Dict{NTuple{3,Int},Int}()
    vid(p) = get!(id, p) do
        push!(X, SVector{3,Q}(p...))
        length(X)
    end
    cells = Tuple{Symbol,Any}[]
    for (ox, oy) in origins
        c(dx, dy, dz) = vid((ox + dx, oy + dy, dz))
        push!(cells, (:prism, (c(0,0,0), c(1,0,0), c(1,1,0), c(0,0,1), c(1,0,1), c(1,1,1))))
        push!(cells, (:prism, (c(0,0,0), c(1,1,0), c(0,1,0), c(0,0,1), c(1,1,1), c(0,1,1))))
    end
    return cells, X
end

###############################################################################
#                                                                             #
#   Exact transversality                                                      #
#                                                                             #
###############################################################################

# The unit cube, and an off-center point c0, which avoids f(v) along the
# diagonal face at the corners

h = Q(1, 2)
c0 = SVector{3,Q}(Q(1, 2), Q(1, 3), Q(2, 5))     # off-center: avoids f(v) along a diagonal face at the corners
cells, X = cubes([(0, 0)])

# Source: All 8 boundary faces (top and bottom with 2 triangles each,
# and 4 lateral quads) are exit faces, all vertices are exit points,
# and there are no mixed edges

r1 = check_cells(cells, X, x -> x - c0)
@test r1.jac_uncertified == 0 && r1.uncertified_faces == 0 && r1.entrance_faces == 0 && r1.exit_faces == 8
@test r1.mixed_edges == 0 && r1.vertices[:exit] == 8 && r1.nonmanifold_edges == 0

# Saddle: The x-faces are exit faces, the y- and z-faces entrance faces,
# and the mixed edges of the convex cube are external tangencies

r2 = check_cells(cells, X, x -> SVector(x[1] - c0[1], -(x[2] - c0[2]), -(x[3] - c0[3])))
@test r2.uncertified_faces == 0 && r2.exit_faces == 2 && r2.entrance_faces == 6
@test r2.mixed_edges == 8 && r2.mixed_edges_not_convex == 0 && r2.vertices[:tangency] == 8 && r2.vertices[:pass_through] == 0

# Vertical field: Tangent to the 4 lateral quads (cannot be certified),
# and transversal to the 4 end triangles

r3 = check_cells(cells, X, x -> SVector{3,Q}(0, 0, 1))
@test r3.uncertified_faces == 4 && r3.exit_faces == 2 && r3.entrance_faces == 2

# L-shaped domain [0,2]x[0,1] u [0,1]x[1,2]: The reflex edge x = y = 1
# joins the exit face x = 1 and the entrance face y = 1, so the flow
# passes through it, and it has to be reported as not convex

cellsL, XL = cubes([(0, 0), (1, 0), (0, 1)])
r4 = check_cells(cellsL, XL, x -> SVector{3,Q}(1, -1, x[3] - h))
@test r4.uncertified_faces == 0 && r4.mixed_edges_not_convex >= 1

# Face sign cache: The two prisms of the cube share the diagonal face
# x = y, with opposite outward normals. Checked one after the other with
# a common cache, the second prism has to get the same signs as without
# the cache, and the shared face has to have opposite signs in the two
# prisms (the flux of x - c0 through x = y is nonzero)

src(x) = x - c0
cache = Dict{Vector{Int},Tuple{Int,SVector{3,Q}}}()
ra = check_cells(cells[1:1], X, src; facesign=cache)
rb_cached = check_cells(cells[2:2], X, src; facesign=cache)
rb_fresh = check_cells(cells[2:2], X, src)
@test rb_cached.facesigns == rb_fresh.facesigns && rb_cached.uncertified_faces == 0
signof(r, key) = r.facesigns[findfirst(P -> sort(P.v) == key, r.patches)]
shared = only(intersect(Set(sort(P.v) for P in ra.patches), Set(sort(P.v) for P in rb_fresh.patches)))
@test signof(ra, shared) == -signof(rb_cached, shared) != 0
println("exact transversality OK")

###############################################################################
#                                                                             #
#   Vertex links                                                              #
#                                                                             #
###############################################################################

# The L-shaped domain is a 3-manifold with boundary, and all of its
# vertices lie on the boundary

lkL = vertex_links(cellsL, Set(vcat([P.v for P in r4.patches]...)))
@test lkL.bad == 0 && lkL.boundary_vertices == length(XL)

# Interior vertex: Star of 8 tetrahedra around the origin, whose link is
# the surface of an octahedron, i.e., a 2-sphere

Xo = [SVector{3,Q}(0, 0, 0), SVector{3,Q}(1, 0, 0), SVector{3,Q}(-1, 0, 0), SVector{3,Q}(0, 1, 0), SVector{3,Q}(0, -1, 0), SVector{3,Q}(0, 0, 1), SVector{3,Q}(0, 0, -1)]
cellso = [(:tet, (1, a, b, c)) for a in (2, 3) for b in (4, 5) for c in (6, 7)]
bo = Set(vcat([P.v for P in boundary_patches(cellso, Xo)]...))
lko = vertex_links(cellso, bo)
@test lko.bad == 0 && lko.interior_vertices == 1 && lko.boundary_vertices == 6

# A pinched complex (two tetrahedra sharing only a vertex) is not a
# manifold at that vertex

Xp = [SVector{3,Q}(0, 0, 0), SVector{3,Q}(1, 0, 0), SVector{3,Q}(0, 1, 0), SVector{3,Q}(0, 0, 1), SVector{3,Q}(-1, 0, 0), SVector{3,Q}(0, -1, 0), SVector{3,Q}(0, 0, -1)]
lkp = vertex_links([(:tet, (1, 2, 3, 4)), (:tet, (1, 5, 6, 7))], Set(1:7))
@test lkp.bad == 1 && lkp.examples == [1]
println("vertex links OK")

###############################################################################
#                                                                             #
#   Orientation                                                               #
#                                                                             #
###############################################################################

# The L-shaped prism complex is consistently oriented. A fold (two
# tetrahedra on the same side of their common face, both with positive
# Jacobian) is detected

@test interior_face_orientation(cellsL, XL) == 0
Xf = [SVector{3,Q}(0, 0, 0), SVector{3,Q}(1, 0, 0), SVector{3,Q}(0, 1, 0), SVector{3,Q}(0, 0, 1), SVector{3,Q}(Q(1, 10), Q(1, 10), Q(1, 10))]
fold = [(:tet, (1, 2, 3, 4)), (:tet, (5, 2, 4, 3))]
@test cell_jacobian_sign(:tet, [1, 2, 3, 4], Xf) != 0 && cell_jacobian_sign(:tet, [5, 2, 4, 3], Xf) != 0
@test interior_face_orientation(fold, Xf) == 1
println("orientation OK")

###############################################################################
#                                                                             #
#   Further negative tests                                                    #
#                                                                             #
###############################################################################

# Bernstein subdivision: g = (b1 - b2)^2 + 1/100 > 0 on the triangle, but
# the degree-2 Bernstein coefficient b12 is negative, so the sign is only
# certified after subdivision. The same for a bilinear patch

gt(u) = (u[1] - u[2])^2 + Q(1, 100)
E1, E2, E3 = SVector{3,Q}(1, 0, 0), SVector{3,Q}(0, 1, 0), SVector{3,Q}(0, 0, 1)
@test ExactTransversality.tri_sign(gt, E1, E2, E3, 0) == 0 && ExactTransversality.tri_sign(gt, E1, E2, E3, 4) == 1
gq(s, w) = (s - w)^2 * (s + w) + Q(1, 1000)
@test ExactTransversality.quad_sign(gq, Q(0), Q(1), Q(0), Q(1), 0) == 0
@test ExactTransversality.quad_sign((s, w) -> -(s - w)^2 - Q(1, 10), Q(0), Q(1), Q(0), Q(1), 4) == -1

# Vertex classes: Two tetrahedra meeting only at the origin, in opposite
# octants

Xv = [SVector{3,Q}(0, 0, 0), SVector{3,Q}(1, 0, 0), SVector{3,Q}(0, 1, 0), SVector{3,Q}(0, 0, 1),
      SVector{3,Q}(-1, 0, 0), SVector{3,Q}(0, -1, 0), SVector{3,Q}(0, 0, -1)]
inc = [(:tet, [1, 2, 3, 4]), (:tet, [1, 5, 6, 7])]
@test vertex_cone_class(1, inc, Xv, x -> SVector{3,Q}(1, 2, 3)) == :pass_through
@test vertex_cone_class(1, inc, Xv, x -> SVector{3,Q}(1, 1, 0)) == :degenerate
@test vertex_cone_class(1, inc[1:1], Xv, x -> SVector{3,Q}(1, 2, 3)) == :entrance
@test vertex_cone_class(1, inc[1:1], Xv, x -> SVector{3,Q}(-1, -2, -3)) == :exit
@test vertex_cone_class(1, inc[1:1], Xv, x -> SVector{3,Q}(1, -2, 3)) == :tangency

# A folded (bow-tie) bilinear patch is not injective, a planar square is

Xq = [SVector{3,Q}(0, 0, 0), SVector{3,Q}(1, 0, 0), SVector{3,Q}(0, 1, 0), SVector{3,Q}(1, 1, 0)]
@test !patch_injective(Patch(:quad, [1, 2, 3, 4], 1, 1), Xq)
@test patch_injective(Patch(:quad, [1, 2, 4, 3], 1, 1), Xq)

# Boundary separation: Two disjoint tetrahedra are certified. Two
# interpenetrating ones, and two which share a vertex and cross, are not

tet(o) = [o, o + SVector{3,Q}(1, 0, 0), o + SVector{3,Q}(0, 1, 0), o + SVector{3,Q}(0, 0, 1)]
function sep(Xs, cells)
    bp = boundary_patches(cells, Xs)
    return boundary_separation(bp, Xs).uncertified
end
Xd = vcat(tet(SVector{3,Q}(0, 0, 0)), tet(SVector{3,Q}(3, 0, 0)))
@test sep(Xd, [(:tet, (1, 2, 3, 4)), (:tet, (5, 6, 7, 8))]) == 0
Xi = vcat(tet(SVector{3,Q}(0, 0, 0)), tet(SVector{3,Q}(Q(1, 5), Q(1, 5), Q(1, 5))))
@test sep(Xi, [(:tet, (1, 2, 3, 4)), (:tet, (5, 6, 7, 8))]) > 0
Xc = [SVector{3,Q}(0, 0, 0), SVector{3,Q}(1, 0, 0), SVector{3,Q}(0, 1, 0), SVector{3,Q}(0, 0, 1),
      SVector{3,Q}(1, 1, 1), SVector{3,Q}(1, Q(1, 10), Q(1, 10)), SVector{3,Q}(Q(1, 10), 1, Q(1, 10))]
@test sep(Xc, [(:tet, (1, 2, 3, 4)), (:tet, (1, 5, 6, 7))]) > 0
println("negative tests (subdivision, vertex classes, injectivity, separation) OK")

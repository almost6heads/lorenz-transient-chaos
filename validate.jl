#
# validate.jl
#
# Computer-assisted proof: Exact verification of all hypotheses of
# Theorem 5.6 for the Lorenz block in data/lorenz_block_r18.txt
# (sigma = 10, b = 8/3, r = 18). All tests use exact rational arithmetic.
# The groups (P1)-(P5) are the items (P1)-(P5) of Section 5.4 of the paper:
#
#   (P1) Cell complex and embedding: Jacobian signs, orientation, face
#        multiplicities, vertex links (all vertices on the boundary),
#        connected boundary, injective faces, and pairwise separated
#        boundary faces (embedding, Lemma 5.2). In addition, the product
#        structure of the tubes (used in the proof of Lemma 5.3).
#   (P2) Block conditions (Lemma 5.1) for every segment, every
#        consecutive union, and the whole block. Face-by-face exit and
#        entrance types of the tube segments (Lemma 5.3). As an
#        additional consistency check, which is not needed for the
#        proof, also B_L, B_R, and the cover loop of the word LR.
#   (P3) Empty invariant parts of all segments (Proposition 5.5).
#   (P4) Proper pairs: Vertex classes on the glued slices.
#   (P5) The exit set of the chamber (departure and arrival bands
#        identified exactly) and the chamber transfer signs (Lemma 5.4).
#
# Usage (from the top folder of this repository):
#
#     julia --project=. -t 4 validate.jl [blockfile]
#
# This takes about 10-15 minutes with 4 threads. The report is written
# to data/validation_report.txt, or to [blockfile].validation.txt.
#

using Printf, StaticArrays, LinearAlgebra
include(joinpath(@__DIR__, "src", "ExactTransversality.jl"))
include(joinpath(@__DIR__, "src", "LorenzBlock.jl"))
using .ExactTransversality, .LorenzBlock

###############################################################################
#                                                                             #
#   Report and setup                                                          #
#                                                                             #
###############################################################################

const REPORT = IOBuffer()

"""
    say(args...)

Print a line to the console and to the report.
"""
function say(args...)
    s = string(args...)
    println(s)
    println(REPORT, s)
    flush(stdout)
end

# The overall result, set to false by the first failed check

allok = true

"""
    check(name, cond) -> Bool

Print the statement `name` with `OK` or `FAILED`, and record a failure.
"""
function check(name, cond)
    #
    # Report a verified statement
    #

    say(@sprintf("  %-78s %s", name, cond ? "OK" : "FAILED"))
    global allok &= cond
    return cond
end

# Read the block, and convert its vertices exactly into rationals

t0 = time()
blockfile = length(ARGS) > 0 ? ARGS[1] : joinpath(@__DIR__, "data", "lorenz_block_r18.txt")
B = read_block(blockfile)

# Grid sizes of the tubes (notation of the paper): Slices a = 0..nslab,
# label index j = 0..J, and layer nu = 0..K

nslab, J, K = size(B.tubeL, 1) - 1, size(B.tubeL, 2) - 1, size(B.tubeL, 3) - 1
X = [exactify(x) for x in B.X]          # exact rational vertices
vf(x) = lorenz_exact(x)                 # Lorenz vector field with exact rational parameters
say("Lorenz block (sigma = 10, b = 8/3, r = 18): ", length(X), " vertices, ", length(B.cells), " cells (",
    count(==(:C), B.tags), " chamber tetrahedra, ", count(!=(:C), B.tags), " tube prisms); I = $nslab, J = $J, K = $K")

# The cells with the given indices

sel(ix) = [B.cells[i] for i in ix]

"""
    grid_positions(tb) -> Dict{Int,NTuple{3,Int}}

Grid position `(a, j, nu)` of every vertex of the tube grid `tb`.
"""
function grid_positions(tb)
    #
    # Grid positions of the tube vertices
    #

    pos = Dict{Int,NTuple{3,Int}}()
    for a in 0:nslab, j in 0:J, nu in 0:K
        pos[tb[a+1, j+1, nu+1]] = (a, j, nu)
    end
    return pos
end

###############################################################################
#                                                                             #
#   (P1) Cell complex and embedding                                           #
#                                                                             #
###############################################################################

say("\n(P1) cell complex and embedding")
cells = B.cells

# Hypotheses (a) and (b) of Lemma 5.2: Positive Jacobians, every face
# in one or two cells, and consistent orientation

js = zeros(Int, length(cells))
Threads.@threads for i in eachindex(cells)
    js[i] = cell_jacobian_sign(cells[i][1], collect(cells[i][2]), X)
end
check("all cell Jacobians certified positive ($(count(>(0), js)) of $(length(cells)))", all(>(0), js))
fm = face_multiplicity(cells, X)
check("every face lies in one or two cells (multiplicities $(fm))", issubset(keys(fm), Set([1, 2])))
check("cells consistently oriented (outward normals opposite on every interior face)",
      interior_face_orientation(cells, X) == 0)

# |K| is a compact 3-manifold with boundary (vertex links), and it is
# connected: Every component of |K| meets the boundary, since all
# vertices lie on it, and the boundary is connected

bfaces = boundary_patches(cells, X)
bverts = Set(vcat([P.v for P in bfaces]...))
lk = vertex_links(cells, bverts)
check("vertex links: $(lk.interior_vertices) interior (2-spheres), $(lk.boundary_vertices) boundary (disks)", lk.bad == 0)
check("all $(length(X)) vertices lie on the boundary", lk.interior_vertices == 0 && length(bverts) == length(X))
check("boundary surface connected ($(length(bfaces)) faces)", boundary_components(bfaces) == 1)

# Hypothesis (c) of Lemma 5.2: The map Psi is injective on the boundary.
# Every face is injective (the triangles are nondegenerate by (P2)), and
# any two faces meet at most in a common vertex or edge

check("every bilinear boundary face injective", all(P -> patch_injective(P, X), bfaces))
t = @elapsed sep = boundary_separation(bfaces, X; h=0.5)
check("boundary faces pairwise separated ($(sep.pairs) pairs with overlapping boxes, $(round(Int, t)) s)",
      sep.uncertified == 0)
say("    (of these, $(sep.side_tests) pairs of triangles sharing one vertex certified by the side test)")

# Product structure of the tubes, used in the proof of Lemma 5.3: The
# grid vertices are distinct, every tube cell of slab a is a prism whose
# triangle A lies on slice a and B on slice a+1, with A_i and B_i at the
# same grid point (j, nu), and all slabs consist of the same 16
# triangles of the (j, nu)-pattern. Every triangle of the pattern has a
# vertex off the u-edges j = 0, J (used in (P4))

say("    product structure of the tubes (proof of Lemma 5.3)")
for (side, tb) in ((:L, B.tubeL), (:R, B.tubeR))
    pos = grid_positions(tb)
    distinct = length(pos) == length(tb)
    ok = true
    prisms_per_slab = zeros(Int, nslab)
    patterns = [Set{Vector{Tuple{Int,Int}}}() for _ in 1:nslab]

    # Check every prism of the tube, and collect the triangle pattern of
    # every slab

    for ci in eachindex(B.cells)
        B.tags[ci] == side || continue
        kind, v = B.cells[ci]
        a = B.slab[ci]
        if kind != :prism || !(0 <= a < nslab) || !all(haskey(pos, x) for x in v)
            ok = false
            continue
        end
        pA = [pos[v[i]] for i in 1:3]
        pB = [pos[v[i]] for i in 4:6]
        ok &= all(p[1] == a for p in pA) && all(p[1] == a + 1 for p in pB) &&
              all(pA[i][2:3] == pB[i][2:3] for i in 1:3)
        prisms_per_slab[a+1] += 1
        push!(patterns[a+1], sort([p[2:3] for p in pA]))
    end

    # All slabs have the same pattern of 2J*K triangles

    pattern = patterns[1]
    same_pattern = all(==(pattern), patterns) && length(pattern) == 2J * K
    off_uedges = all(tri -> any(p -> 0 < p[1] < J, tri), pattern)
    check(@sprintf("%s: %d slabs of %d prisms between consecutive slices, one triangle pattern", side, nslab, 2J * K),
          distinct && ok && all(==(2J * K), prisms_per_slab) && same_pattern && off_uedges)
end

###############################################################################
#                                                                             #
#   (P2) Block conditions                                                     #
#                                                                             #
###############################################################################

say("\n(P2) block conditions (faces, edges, vertices) for all configurations; each configuration is also checked to be a")
say("     3-manifold with connected boundary, and its exit/entrance sets to have no points off the exit/entrance faces")

# Face signs, shared between the configurations

cache = Dict{Vector{Int},Tuple{Int,SVector{3,Q}}}()

"""
    blockcheck(name, cl; Xc=X, cache=cache)

Check a configuration with the cells `cl` and the vertices `Xc`.

The configuration has to satisfy the hypotheses (H1)-(H3) of Lemma 5.1,
it has to be a 3-manifold with connected boundary, and its exit and
entrance sets must not contain vertices which lie off the exit and
entrance faces. The function prints one report line and returns the
result of `check_cells`.
"""
function blockcheck(name, cl; Xc=X, cache=cache)
    #
    # Block conditions for one configuration
    #

    # Exact block check, vertex links, and face multiplicities

    t = @elapsed rp = check_cells(cl, Xc, vf; facesign=cache)
    lkc = vertex_links(cl, Set(vcat([P.v for P in rp.patches]...)))      # 3-manifold with boundary
    fmc = face_multiplicity(cl, Xc)

    # The hypotheses of Lemma 5.1 and the manifold conditions

    H1 = rp.jac_uncertified == 0 && rp.jac_neg == 0 && rp.uncertified_faces == 0
    H2 = rp.nonmanifold_edges == 0 && rp.mixed_edges_not_convex == 0
    H3 = rp.vertices[:pass_through] == 0 && rp.vertices[:degenerate] == 0 && rp.inconsistent_vertices == 0
    noisolated = rp.isolated_exit_vertices == 0 && rp.isolated_entrance_vertices == 0
    manifold = lkc.bad == 0 && boundary_components(rp.patches) == 1 && issubset(keys(fmc), Set([1, 2]))
    check(@sprintf("%-10s faces %6d (exit %5d, entrance %6d), mixed edges %5d convex, vertices %6d [%3.0f s]", name,
                   rp.nfaces, rp.exit_faces, rp.entrance_faces, rp.mixed_edges, rp.nverts, t),
          H1 && H2 && H3 && noisolated && manifold)
    return rp
end

# The nine segments, the ten consecutive unions, and the whole block

Cc = chamber_cells(B)
rpC = blockcheck("C", sel(Cc))
for side in (:L, :R), k in 1:4
    blockcheck("$(side)$(k)", sel(segment_cells(B, side, k)))
end
for side in (:L, :R)
    blockcheck("C+$(side)1", sel(vcat(Cc, segment_cells(B, side, 1))))
    for k in 1:3
        blockcheck("$(side)$(k)+$(side)$(k+1)", sel(segment_cells(B, side, k, k + 1)))
    end
    blockcheck("$(side)4+C", sel(vcat(segment_cells(B, side, 4), Cc)))
end
rpB = blockcheck("block", cells)
say("    vertices of the block: $(rpB.vertices[:exit]) exit, $(rpB.vertices[:entrance]) entrance, ",
    "$(rpB.vertices[:tangency]) external tangencies")

# Face types of the tube segments, face by face (Lemma 5.3): The type of
# every boundary face is determined from the grid positions of its
# vertices, and compared with its certified sign

say("    face types of the tube segments, face by face (Lemma 5.3: Z^- = u-sides + out-slice):")
for side in (:L, :R)
    pos = grid_positions(side == :L ? B.tubeL : B.tubeR)
    for k in 1:4
        rp = check_cells(sel(segment_cells(B, side, k)), X, vf; facesign=cache)
        a0 = first(SEGMENTS[k])
        a1 = last(SEGMENTS[k]) + 1      # in-slice and out-slice
        bad = 0
        ntype = Dict{Symbol,Int}()
        for (P, s) in zip(rp.patches, rp.facesigns)
            ps = [pos[v] for v in P.v]

            # Type of the face from the grid positions of its vertices,
            # and its expected sign (+1 exit, -1 entrance)

            if P.kind == :tri
                ftype, expected = all(p -> p[1] == a0, ps) ? (:in_slice, -1) :
                                  all(p -> p[1] == a1, ps) ? (:out_slice, 1) : (:other, 0)
            else
                ftype, expected = (all(p -> p[2] == 0, ps) || all(p -> p[2] == J, ps)) ? (:u_side, 1) :
                                  (all(p -> p[3] == 0, ps) || all(p -> p[3] == K, ps)) ? (:s_side, -1) : (:other, 0)
            end
            ntype[ftype] = get(ntype, ftype, 0) + 1
            s == expected || (bad += 1)
        end
        check(@sprintf("%s%d: u-sides (%d) and out-slice (%d) exit, s-sides (%d) and in-slice (%d) entrance", side, k,
                       get(ntype, :u_side, 0), get(ntype, :out_slice, 0), get(ntype, :s_side, 0),
                       get(ntype, :in_slice, 0)),
              bad == 0 && !haskey(ntype, :other))
    end
end

# Additional consistency check, which is not needed for the proof: The
# cover blocks of the words L, R, and LR (Lemma 4.3). These have their
# own vertex ids, and therefore their own face sign cache

say("    additional consistency check, not needed for the proof: B_L = C + T_L, B_R = C + T_R, and the loop union for the")
say("    word LR in the two-sheet cover (contains the junction configurations (L4,C,R1) and (R4,C,L1))")
for w in ("L", "R", "LR")
    pts, cl, _ = cover_cells(B, w)
    blockcheck("cover B_$w", cl; Xc=[exactify(x) for x in pts], cache=Dict{Vector{Int},Tuple{Int,SVector{3,Q}}}())
end

###############################################################################
#                                                                             #
#   (P3) Empty invariant parts                                                #
#                                                                             #
###############################################################################

say("\n(P3) empty invariant parts")

# The chamber lies in the convex hull of its vertices, and there one has
# zdot = xy - bz <= max|x| max|y| - b min z

cv = unique(reduce(vcat, [collect(B.cells[i][2]) for i in Cc]))
xm = maximum(abs(X[v][1]) for v in cv)
ym = maximum(abs(X[v][2]) for v in cv)
zmin = minimum(X[v][3] for v in cv)
bnd = xm * ym - LORENZ_B * zmin
check(@sprintf("Inv(C) = empty: zdot <= max|x| max|y| - b min z = %.4f < 0 on the box of C", Float64(bnd)), bnd < 0)

"""
    prism_bmin(c, v) -> Rational{BigInt}

Smallest Bernstein coefficient of `c.f` on the prism with vertices `v`.

The function `c.f(P(beta, w))` is of degree 2 in `beta` (on the triangle)
and of degree 2 in `w`. Its tensor Bernstein coefficients are computed
exactly. If the smallest one is positive, then `c.f > 0` on the prism.
"""
function prism_bmin(c, v)
    #
    # Smallest Bernstein coefficient of c.f on a prism
    #

    A = (X[v[1]], X[v[2]], X[v[3]])
    Bv = (X[v[4]], X[v[5]], X[v[6]])
    point(be, w) = (1 - w) * (be[1] * A[1] + be[2] * A[2] + be[3] * A[3]) + w * (be[1] * Bv[1] + be[2] * Bv[2] + be[3] * Bv[3])
    q(be, w) = dot(c, vf(point(be, w)))
    e = (SVector{3,Q}(1, 0, 0), SVector{3,Q}(0, 1, 0), SVector{3,Q}(0, 0, 1))

    # Triangle Bernstein coefficients at fixed w (each a quadratic
    # function of w)

    function tri(w)
        g1, g2, g3 = q(e[1], w), q(e[2], w), q(e[3], w)
        return [g1, g2, g3, 2q((e[1] + e[2]) / 2, w) - (g1 + g2) / 2, 2q((e[1] + e[3]) / 2, w) - (g1 + g3) / 2,
                2q((e[2] + e[3]) / 2, w) - (g2 + g3) / 2]
    end

    # Degree-2 Bernstein coefficients in w of these coefficients

    T0, T1, Th = tri(Q(0)), tri(Q(1)), tri(Q(1, 2))
    return minimum(vcat(T0, T1, 2 .* Th .- (T0 .+ T1) ./ 2))     # degree-2 Bernstein coefficients in w
end

# The tube segments: c_k.f > 0 on L_k, and M(c_k).f > 0 on R_k

for side in (:L, :R), k in 1:4
    d = LYAP_DIRECTIONS[k]
    dside = side == :L ? d : (-d[1], -d[2], d[3])                 # M(c_k) on R_k
    c = SVector{3,Q}(Q(dside[1], 1000), Q(dside[2], 1000), Q(dside[3], 1000))
    ix = segment_cells(B, side, k)
    bm = Vector{Q}(undef, length(ix))
    Threads.@threads for i in eachindex(ix)
        bm[i] = prism_bmin(c, collect(B.cells[ix[i]][2]))
    end
    check(@sprintf("Inv(%s%d) = empty: c.f >= %.3f > 0 on all %d prisms (Bernstein), c = %s/1000", side, k,
                   Float64(minimum(bm)), length(ix), string(dside)),
          minimum(bm) > 0)
end

###############################################################################
#                                                                             #
#   (P4) Proper pairs                                                         #
#                                                                             #
###############################################################################

say("\n(P4) consecutive pairs: vertex classes on the glued slices; vertex-set intersections of all segments")

# Vertex sets of the segments: Consecutive segments share exactly the
# vertices of their common slice, and other segments share no vertex

let segv = Dict{String,Set{Int}}()
    segv["C"] = Set(reduce(vcat, [collect(B.cells[i][2]) for i in Cc]))
    for side in (:L, :R), k in 1:4
        segv["$(side)$(k)"] = Set(reduce(vcat, [collect(B.cells[i][2]) for i in segment_cells(B, side, k)]))
    end
    slice(side, a) = Set(slice_vertices(B, side, a))

    # The consecutive pairs and the vertices of their slice

    expected = Dict{Tuple{String,String},Set{Int}}()
    for side in (:L, :R)
        expected[("C", "$(side)1")] = slice(side, 0)
        expected[("$(side)4", "C")] = slice(side, nslab)
        for k in 1:3
            expected[("$(side)$(k)", "$(side)$(k+1)")] = slice(side, last(SEGMENTS[k]) + 1)
        end
    end

    # Compare all pairs of segments

    segnames = sort(collect(keys(segv)))
    ok_consecutive = true
    ok_nonconsecutive = true
    for i in eachindex(segnames), j in i+1:length(segnames)
        a, b = segnames[i], segnames[j]
        shared = intersect(segv[a], segv[b])
        key = haskey(expected, (a, b)) ? (a, b) : haskey(expected, (b, a)) ? (b, a) : nothing
        if key === nothing
            ok_nonconsecutive &= isempty(shared)
        else
            ok_consecutive &= shared == expected[key]
        end
    end
    check("consecutive segments share exactly the vertices of their common slice", ok_consecutive)
    check("non-consecutive segments share no vertex", ok_nonconsecutive)
end

"""
    vclasses(ix, verts) -> Dict{Int,Symbol}

Vertex classes of the vertices `verts` in the configuration of cells `ix`.

The classes are those of `vertex_cone_class`, determined with respect
to the cells with indices in `ix` only (Lemma 5.1).
"""
function vclasses(ix, verts)
    #
    # Vertex classes with respect to a configuration
    #

    inc = Dict{Int,Vector{Int}}()
    for ci in ix, x in B.cells[ci][2]
        push!(get!(inc, x, Int[]), ci)
    end
    return Dict(x => vertex_cone_class(x, [(B.cells[c][1], collect(B.cells[c][2])) for c in inc[x]], X, vf)
                for x in verts)
end

# Vertex classes on the glued slices: For every consecutive pair (Z, Z'),
# all 18 vertices of the slice are external tangencies of Z. In Z', the
# 4 vertices of the u-edges are external tangencies, and the other 14
# are entrance points. Together with (P2) this gives the statements of
# (P4) in the paper, see the paragraph after (P4) there

for side in (:L, :R)
    tb = side == :L ? B.tubeL : B.tubeR
    segix(name) = name == "C" ? Cc : segment_cells(B, side, parse(Int, name[2:end]))

    # The consecutive pairs (Z, Z') and the slice a along which they are glued

    chain = vcat([("C", "$(side)1", 0)], [("$(side)$k", "$(side)$(k+1)", last(SEGMENTS[k]) + 1) for k in 1:3],
                 [("$(side)4", "C", nslab)])
    for (Zn, Zpn, a) in chain
        sig = vec(tb[a+1, :, :])                                         # the 18 vertices of the slice
        uverts = Set(vcat(vec(tb[a+1, 1, :]), vec(tb[a+1, J+1, :])))     # the 4 vertices of its two u-edges
        cZ = vclasses(segix(Zn), sig)
        cZp = vclasses(segix(Zpn), sig)
        okZ = all(x -> cZ[x] == :tangency, sig)                          # all external tangencies of Z
        okZp = all(x -> (x in uverts) ? cZp[x] == :tangency : cZp[x] == :entrance, sig)
        check("($Zn, $Zpn) on slice $a: Sigma in $(Zn)^- cap $(Zn)^+, Sigma in $(Zpn)^+, Sigma cap $(Zpn)^- = the two u-edges",
              okZ && okZp)
    end
end

###############################################################################
#                                                                             #
#   (P5) The exit set of the chamber and the transfer signs                   #
#                                                                             #
###############################################################################

say("\n(P5) exit set of the chamber and chamber transfers")

# The exit and entrance faces of C. The face tags of the data file are
# only used to name the parts of the chamber. A wrong tag can only make
# the following two checks fail, the transfer signs below do not use them

tagof(P) = get(B.ftag, Tuple(sort(P.v)), :untagged)       # face tags of the data file, only used descriptively
exitP = [P for (P, s) in zip(rpC.patches, rpC.facesigns) if s == 1]
entP = [P for (P, s) in zip(rpC.patches, rpC.facesigns) if s == -1]
check("exit faces of C: exactly the caps Xi_+-, the strip G_b and the bands D_L, D_R",
      Set(tagof.(exitP)) == Set([:C_cap, :C_bottom_free, :C_bottom_band]))
check("entrance faces of C: exactly the walls W_1, W_2, the strip G_t and the bands A_L, A_R",
      Set(tagof.(entP)) == Set([:C_wall, :C_top_free, :C_top_band]))
let caps = [P for P in exitP if tagof(P) == :C_cap]
    say("    (descriptive, by FACETAGS) caps: $(length(caps)) triangles in $(boundary_components(caps)) components; G_b: ",
        count(P -> tagof(P) == :C_bottom_free, exitP), " triangles")
end

# Helpers: The vertices of the departure bands D_L and D_R (slice 0 of
# the tubes), and the u-edges of the slices

S0 = Set(B.tubeL[1, :, :])
MS0 = Set(B.tubeR[1, :, :])   # vertices of slice 0 of L and R, i.e., of D_L and D_R
onband(P, Sset) = all(in(Sset), P.v)
uedge(tb, a, j) = Set(tb[a+1, j+1, :])                    # the u-edge j (= 0 or J) of slice a

"""
    vcomp(Ps) -> Dict{Int,Int}

Connected components of the union of the closed faces `Ps`.

Two faces are connected if they share a vertex. Since the complex is
embedded (P1), faces without a shared vertex are disjoint, so these are
the components of the union. The function returns a map from every
vertex to the id of its component.
"""
function vcomp(Ps)
    #
    # Components of a union of faces (union-find over shared vertices)
    #

    par = Dict{Int,Int}()
    function fnd(i)
        while par[i] != i
            par[i] = par[par[i]]
            i = par[i]
        end
        return i
    end
    for P in Ps, x in P.v
        haskey(par, x) || (par[x] = x)
    end
    for P in Ps, x in P.v[2:end]
        a, b = fnd(P.v[1]), fnd(x)
        a != b && (par[a] = b)
    end
    return Dict(x => fnd(x) for x in keys(par))
end

# The transfer signs eta(A, Omega)

eta = Dict{Tuple{Symbol,Symbol},Int}()

"""
    slice_triangles(tb, a) -> Set{Vector{Int}}

The `2J` triangles (sorted vertex ids) of slice `a` of the tube grid `tb`.
"""
function slice_triangles(tb, a)
    #
    # Triangles of a slice
    #

    tris = Set{Vector{Int}}()
    for j in 0:J-1
        push!(tris, sort([tb[a+1, j+1, 1], tb[a+1, j+2, 1], tb[a+1, j+2, 2]]))
        push!(tris, sort([tb[a+1, j+1, 1], tb[a+1, j+2, 2], tb[a+1, j+1, 2]]))
    end
    return tris
end

# The four transfers through the junction (Lemma 5.4), with the arrival
# band A = slice I of the tube `inside`, and the departure band
# Omega = slice 0 of the tube `outside`

for (inside, intb) in ((:L, B.tubeL), (:R, B.tubeR)), (outside, outtb, Oset) in ((:L, B.tubeL, S0), (:R, B.tubeR, MS0))

    # Once for each Omega: Its faces are exactly the 16 triangles of the band

    if inside == :L
        bandP = Set(sort(P.v) for P in exitP if onband(P, Oset))
        check("D_$(outside): the exit faces of C with all vertices on slice 0 are exactly the $(2J) band triangles",
              bandP == slice_triangles(outtb, 0))
    end

    # Once for each A: Its faces are exactly the 16 triangles of the band
    # (used for Z cap Z' = Pi in (P4), i.e., A is a face set of C)

    if outside == :L
        Aset = Set(intb[nslab+1, :, :])
        bandA = Set(sort(P.v) for P in entP if onband(P, Aset))
        check("A_$(inside): the entrance faces of C with all vertices on slice $nslab are exactly the $(2J) band triangles",
              bandA == slice_triangles(intb, nslab))
    end

    # E'_Omega = cl(C^- minus Omega), its components, and the u-edges of
    # Omega and A

    Eprime = [P for P in exitP if !onband(P, Oset)]
    comp = vcomp(Eprime)
    omega_verts = Set(vcat([P.v for P in exitP if onband(P, Oset)]...))
    u0, uJ = uedge(outtb, 0, 0), uedge(outtb, 0, J)          # the u-edges of Omega
    a0, aJ = uedge(intb, nslab, 0), uedge(intb, nslab, J)    # the u-edges of A

    # The component of E' containing the vertex set e (0 if e is not in
    # E', and -1 if e meets two components), and the edges of E'

    function component_of(e)
        cs = unique(get(comp, x, 0) for x in e)
        return length(cs) == 1 ? cs[1] : -1
    end
    Eedges = Set(minmax(P.v[i], P.v[mod1(i + 1, length(P.v))]) for P in Eprime for i in 1:length(P.v))
    function isedge(e)
        v = collect(e)
        return length(v) == 2 && minmax(v...) in Eedges
    end

    # Lemma 5.4 (iii): E' has exactly two components

    two_components = length(unique(values(comp))) == 2

    # The four u-edges are edges of faces of E', not only their vertices

    uedges_in_E = all(isedge, (u0, uJ, a0, aJ))

    # Lemma 5.4 (i): Omega and E' share exactly the vertices of the
    # u-edges of Omega. By (P1), faces meet only in common vertices and
    # edges, and the u-edges are the only edges of Omega between these
    # vertices, so Omega cap E' = the two u-edges

    meet_in_uedges = intersect(omega_verts, keys(comp)) == union(u0, uJ)

    # Lemma 5.4 (iii): The u-edges of Omega lie in different components,
    # and so do the u-edges of A

    c0, cJ = component_of(u0), component_of(uJ)
    omega_split = c0 > 0 && cJ > 0 && c0 != cJ
    arrival_split = component_of(a0) in (c0, cJ) && component_of(aJ) in (c0, cJ) && component_of(a0) != component_of(aJ)

    # Lemma 5.4 (ii), A cap C^- = the u-edges of A, and (i), Omega cap
    # (next segment)^- = the u-edges of Omega, are checked in (P4)

    ok = two_components && uedges_in_E && meet_in_uedges && omega_split && arrival_split
    sgn = ok ? (component_of(a0) == c0 ? 1 : -1) : 0          # eta(A, Omega)
    eta[(inside, outside)] = sgn

    # Descriptive: The parts (FACETAGS) forming the two components of E'

    if ok && inside == outside
        part(P) = onband(P, S0) ? "D_L" : onband(P, MS0) ? "D_R" : tagof(P) == :C_cap ? "caps" :
                  tagof(P) == :C_bottom_free ? "G_b" : string(tagof(P))
        desc(cid) = join(sort(unique(part(P) for P in Eprime if comp[P.v[1]] == cid)), ", ")
        say("    (descriptive) Omega = D_$(outside): component containing the u-edge j = 0: {", desc(c0),
            "}; containing j = J: {", desc(cJ), "}")
    end
    check(@sprintf("transfer %s4 -> C -> %s1: E' has 2 components; u-edges are edges of E'; D cap E' = u-edges of D; eta = %+d",
                   inside, outside, sgn), ok)
end
check("eta(A_L,D_L) = eta(A_R,D_R) = +1, eta(A_L,D_R) = eta(A_R,D_L) = -1",
      eta[(:L, :L)] == 1 && eta[(:R, :R)] == 1 && eta[(:L, :R)] == -1 && eta[(:R, :L)] == -1)

# The transfer of a loop is the product of the eta along the word (each
# tube transfer maps the arc class to the arc class by Lemma 5.3), and
# its Lefschetz number is -h, since only H_1 is nonzero

for w in ("L", "R", "LR", "LLR", "LRR", "LLRLR")
    h = prod(eta[(Symbol(w[i]), Symbol(w[mod1(i + 1, length(w))]))] for i in 1:length(w))
    say(@sprintf("  word %-6s: h_{B_s} = %+d on H_1, Lef(h_{B_s}) = %+d", w, h, -h))
end

###############################################################################
#                                                                             #
#   Result                                                                    #
#                                                                             #
###############################################################################

say(@sprintf("\nRESULT: %s   (total %.0f s)", allok ? "ALL HYPOTHESES VERIFIED" : "VERIFICATION FAILED", time() - t0))
reportfile = length(ARGS) > 0 ? ARGS[1] * ".validation.txt" : joinpath(@__DIR__, "data", "validation_report.txt")
open(reportfile, "w") do io
    write(io, String(take!(REPORT)))
end
exit(allok ? 0 : 1)

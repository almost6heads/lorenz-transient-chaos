# Computer-assisted proof, part 1: exact verification of all hypotheses of Theorem 5.6 for the Lorenz block
# in data/lorenz_block_r18.txt (sigma = 10, b = 8/3, r = 18). All tests use exact rational arithmetic.
#   (P1) cell complex: Jacobian signs, orientation, face multiplicities, vertex links (all vertices on the boundary),
#        boundary connected, faces injective, boundary faces pairwise separated (embedding, Lemma 5.2), and the
#        product structure of the tubes (used in the proof of Lemma 5.3)
#   (P2) block conditions (Lemma 5.1) for every segment, every consecutive union and the whole block;
#        face-by-face exit/entrance types of the tube segments (Lemma 5.3); as an additional consistency
#        check (not needed for the proof) also B_L, B_R and the LR cover loop
#   (P3) empty invariant parts of all segments (Proposition 5.5)
#   (P4) proper pairs: vertex classes on the glued slices
#   (P5) exit set of the chamber (departure and arrival band faces identified exactly) and the chamber transfer
#        signs (Lemma 5.4)
# usage (from the top folder of this repository): julia --project=. -t 4 validate.jl [blockfile]
#   (about 10-15 minutes with 4 threads)
using Printf, StaticArrays, LinearAlgebra
include(joinpath(@__DIR__, "src", "ExactTransversality.jl"))
include(joinpath(@__DIR__, "src", "LorenzBlock.jl"))
using .ExactTransversality, .LorenzBlock

const REPORT = IOBuffer()
"""Print a line to the console and to the report."""
say(args...) = (s = string(args...); println(s); println(REPORT, s); flush(stdout))
allok = true
"""Print the statement `name` with OK or FAILED, and record a failure."""
function check(name, cond)
    say(@sprintf("  %-78s %s", name, cond ? "OK" : "FAILED"))
    global allok &= cond
    return cond
end

t0 = time()
blockfile = length(ARGS) > 0 ? ARGS[1] : joinpath(@__DIR__, "data", "lorenz_block_r18.txt")
B = read_block(blockfile)
# grid sizes of the tubes (notation of the paper): slices a = 0..nslab, label index j = 0..J, layer nu = 0..K
nslab, J, K = size(B.tubeL, 1) - 1, size(B.tubeL, 2) - 1, size(B.tubeL, 3) - 1
X = [exactify(x) for x in B.X]          # exact rational vertices
vf(x) = lorenz_exact(x)                 # Lorenz vector field with exact rational parameters
say("Lorenz block (sigma = 10, b = 8/3, r = 18): ", length(X), " vertices, ", length(B.cells), " cells (",
    count(==(:C), B.tags), " chamber tetrahedra, ", count(!=(:C), B.tags), " tube prisms); I = $nslab, J = $J, K = $K")

sel(ix) = [B.cells[i] for i in ix]      # the cells with the given indices
"""Grid position (a, j, nu) of every vertex of a tube grid."""
function grid_positions(tb)
    pos = Dict{Int,NTuple{3,Int}}()
    for a in 0:nslab, j in 0:J, nu in 0:K
        pos[tb[a+1, j+1, nu+1]] = (a, j, nu)
    end
    return pos
end

# ------------------------------------------------------------------ (P1) embedding
say("\n(P1) cell complex and embedding")
cells = B.cells
js = zeros(Int, length(cells))
Threads.@threads for i in eachindex(cells)
    js[i] = cell_jacobian_sign(cells[i][1], collect(cells[i][2]), X)
end
check("all cell Jacobians certified positive ($(count(>(0), js)) of $(length(cells)))", all(>(0), js))
fm = face_multiplicity(cells, X)
check("every face lies in one or two cells (multiplicities $(fm))", issubset(keys(fm), Set([1, 2])))
check("cells consistently oriented (outward normals opposite on every interior face)",
      interior_face_orientation(cells, X) == 0)
bfaces = boundary_patches(cells, X)
bverts = Set(vcat([P.v for P in bfaces]...))
lk = vertex_links(cells, bverts)
check("vertex links: $(lk.interior_vertices) interior (2-spheres), $(lk.boundary_vertices) boundary (disks)", lk.bad == 0)
# every component of |K| then meets the boundary, which is connected (next check), so |K| is connected
check("all $(length(X)) vertices lie on the boundary", lk.interior_vertices == 0 && length(bverts) == length(X))
check("boundary surface connected ($(length(bfaces)) faces)", boundary_components(bfaces) == 1)
check("every bilinear boundary face injective", all(P -> patch_injective(P, X), bfaces))
t = @elapsed sep = boundary_separation(bfaces, X; h=0.5)
check("boundary faces pairwise separated ($(sep.pairs) pairs with overlapping boxes, $(round(Int, t)) s)",
      sep.uncertified == 0)
say("    (of these, $(sep.side_tests) pairs of triangles sharing one vertex certified by the side test)")

# Product structure of the tubes, used in the proof of Lemma 5.3: the grid vertices are distinct, every tube cell of
# slab a is a prism whose triangle A lies on slice a and B on slice a+1, with A_i and B_i at the same grid point (j, nu),
# and all slabs consist of the same 16 triangles (j, nu)-pattern. Every triangle of the pattern has a vertex off the
# u-edges j = 0, J (used in (P4)).
say("    product structure of the tubes (proof of Lemma 5.3)")
for (side, tb) in ((:L, B.tubeL), (:R, B.tubeR))
    pos = grid_positions(tb)
    distinct = length(pos) == length(tb)
    ok = true
    prisms_per_slab = zeros(Int, nslab)
    patterns = [Set{Vector{Tuple{Int,Int}}}() for _ in 1:nslab]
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
    pattern = patterns[1]
    same_pattern = all(==(pattern), patterns) && length(pattern) == 2J * K
    off_uedges = all(tri -> any(p -> 0 < p[1] < J, tri), pattern)
    check(@sprintf("%s: %d slabs of %d prisms between consecutive slices, one triangle pattern", side, nslab, 2J * K),
          distinct && ok && all(==(2J * K), prisms_per_slab) && same_pattern && off_uedges)
end

# ------------------------------------------------------------------ (P2) block conditions
say("\n(P2) block conditions (faces, edges, vertices) for all configurations; each configuration is also checked to be a")
say("     3-manifold with connected boundary, and its exit/entrance sets to have no points off the exit/entrance faces")
cache = Dict{Vector{Int},Tuple{Int,SVector{3,Q}}}()      # face signs, shared between the configurations
"""Hypotheses (H1)-(H3) of Lemma 5.1 for the configuration with cells `cl`, plus the manifold conditions."""
function blockcheck(name, cl; Xc=X, cache=cache)
    t = @elapsed rp = check_cells(cl, Xc, vf; facesign=cache)
    lkc = vertex_links(cl, Set(vcat([P.v for P in rp.patches]...)))      # 3-manifold with boundary
    fmc = face_multiplicity(cl, Xc)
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
say("    face types of the tube segments, face by face (Lemma 5.3: Z^- = u-sides + out-slice):")
for side in (:L, :R)
    pos = grid_positions(side == :L ? B.tubeL : B.tubeR)
    for k in 1:4
        rp = check_cells(sel(segment_cells(B, side, k)), X, vf; facesign=cache)
        a0 = first(SEGMENTS[k]); a1 = last(SEGMENTS[k]) + 1      # in-slice and out-slice
        bad = 0
        ntype = Dict{Symbol,Int}()
        for (P, s) in zip(rp.patches, rp.facesigns)
            ps = [pos[v] for v in P.v]
            # type of the face from the grid positions of its vertices, and its expected sign (+1 exit, -1 entrance)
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
say("    additional consistency check, not needed for the proof: B_L = C + T_L, B_R = C + T_R, and the loop union for the")
say("    word LR in the two-sheet cover (contains the junction configurations (L4,C,R1) and (R4,C,L1))")
for w in ("L", "R", "LR")
    pts, cl, _ = cover_cells(B, w)
    blockcheck("cover B_$w", cl; Xc=[exactify(x) for x in pts], cache=Dict{Vector{Int},Tuple{Int,SVector{3,Q}}}())
end

# ------------------------------------------------------------------ (P3) empty invariant parts
say("\n(P3) empty invariant parts")
# the chamber lies in the convex hull of its vertices, and there zdot = xy - bz <= max|x| max|y| - b min z
cv = unique(reduce(vcat, [collect(B.cells[i][2]) for i in Cc]))
xm = maximum(abs(X[v][1]) for v in cv)
ym = maximum(abs(X[v][2]) for v in cv)
zmin = minimum(X[v][3] for v in cv)
bnd = xm * ym - LORENZ_B * zmin
check(@sprintf("Inv(C) = empty: zdot <= max|x| max|y| - b min z = %.4f < 0 on the box of C", Float64(bnd)), bnd < 0)
"""Smallest Bernstein coefficient of c.f on a prism: degree 2 on the triangle (in beta) times degree 2 in w."""
function prism_bmin(c, v)
    A = (X[v[1]], X[v[2]], X[v[3]]); Bv = (X[v[4]], X[v[5]], X[v[6]])
    point(be, w) = (1 - w) * (be[1] * A[1] + be[2] * A[2] + be[3] * A[3]) + w * (be[1] * Bv[1] + be[2] * Bv[2] + be[3] * Bv[3])
    q(be, w) = dot(c, vf(point(be, w)))
    e = (SVector{3,Q}(1, 0, 0), SVector{3,Q}(0, 1, 0), SVector{3,Q}(0, 0, 1))
    # triangle Bernstein coefficients at fixed w (each a quadratic function of w)
    function tri(w)
        g1, g2, g3 = q(e[1], w), q(e[2], w), q(e[3], w)
        return [g1, g2, g3, 2q((e[1] + e[2]) / 2, w) - (g1 + g2) / 2, 2q((e[1] + e[3]) / 2, w) - (g1 + g3) / 2,
                2q((e[2] + e[3]) / 2, w) - (g2 + g3) / 2]
    end
    T0, T1, Th = tri(Q(0)), tri(Q(1)), tri(Q(1, 2))
    return minimum(vcat(T0, T1, 2 .* Th .- (T0 .+ T1) ./ 2))     # degree-2 Bernstein coefficients in w
end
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

# ------------------------------------------------------------------ (P4) proper pairs
say("\n(P4) consecutive pairs: vertex classes on the glued slices; vertex-set intersections of all segments")
let segv = Dict{String,Set{Int}}()
    segv["C"] = Set(reduce(vcat, [collect(B.cells[i][2]) for i in Cc]))
    for side in (:L, :R), k in 1:4
        segv["$(side)$(k)"] = Set(reduce(vcat, [collect(B.cells[i][2]) for i in segment_cells(B, side, k)]))
    end
    slice(side, a) = Set(slice_vertices(B, side, a))
    expected = Dict{Tuple{String,String},Set{Int}}()           # consecutive pairs and the vertices of their slice
    for side in (:L, :R)
        expected[("C", "$(side)1")] = slice(side, 0)
        expected[("$(side)4", "C")] = slice(side, nslab)
        for k in 1:3
            expected[("$(side)$(k)", "$(side)$(k+1)")] = slice(side, last(SEGMENTS[k]) + 1)
        end
    end
    segnames = sort(collect(keys(segv)))
    ok_consecutive = true; ok_nonconsecutive = true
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
"""Vertex classes (Lemma 5.1) of the vertices `verts` with respect to the configuration with cell indices `ix`."""
function vclasses(ix, verts)
    inc = Dict{Int,Vector{Int}}()
    for ci in ix, x in B.cells[ci][2]
        push!(get!(inc, x, Int[]), ci)
    end
    return Dict(x => vertex_cone_class(x, [(B.cells[c][1], collect(B.cells[c][2])) for c in inc[x]], X, vf)
                for x in verts)
end
for side in (:L, :R)
    tb = side == :L ? B.tubeL : B.tubeR
    segix(name) = name == "C" ? Cc : segment_cells(B, side, parse(Int, name[2:end]))
    # the consecutive pairs (Z, Z') and the slice a along which they are glued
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

# ------------------------------------------------------------------ (P5) chamber exit set and transfer signs
say("\n(P5) exit set of the chamber and chamber transfers")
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
S0 = Set(B.tubeL[1, :, :]); MS0 = Set(B.tubeR[1, :, :])   # vertices of slice 0 of L and R, i.e., of D_L and D_R
onband(P, Sset) = all(in(Sset), P.v)
uedge(tb, a, j) = Set(tb[a+1, j+1, :])                    # the u-edge j (= 0 or J) of slice a
"""Components (by shared vertices) of the union of the closed faces Ps; returns a map vertex -> component id."""
function vcomp(Ps)
    par = Dict{Int,Int}()
    fnd(i) = (while par[i] != i; par[i] = par[par[i]]; i = par[i]; end; i)
    for P in Ps, x in P.v
        haskey(par, x) || (par[x] = x)
    end
    for P in Ps, x in P.v[2:end]
        a, b = fnd(P.v[1]), fnd(x)
        a != b && (par[a] = b)
    end
    return Dict(x => fnd(x) for x in keys(par))
end
eta = Dict{Tuple{Symbol,Symbol},Int}()
"""The 2J triangles (sorted vertex ids) of slice a of the tube grid tb."""
function slice_triangles(tb, a)
    tris = Set{Vector{Int}}()
    for j in 0:J-1
        push!(tris, sort([tb[a+1, j+1, 1], tb[a+1, j+2, 1], tb[a+1, j+2, 2]]))
        push!(tris, sort([tb[a+1, j+1, 1], tb[a+1, j+2, 2], tb[a+1, j+1, 2]]))
    end
    return tris
end
# arrival band A = slice I of the tube `inside`, departure band Omega = slice 0 of the tube `outside`
for (inside, intb) in ((:L, B.tubeL), (:R, B.tubeR)), (outside, outtb, Oset) in ((:L, B.tubeL, S0), (:R, B.tubeR, MS0))
    if inside == :L                 # once for each Omega: its faces are exactly the 16 triangles of the band
        bandP = Set(sort(P.v) for P in exitP if onband(P, Oset))
        check("D_$(outside): the exit faces of C with all vertices on slice 0 are exactly the $(2J) band triangles",
              bandP == slice_triangles(outtb, 0))
    end
    if outside == :L                # once for each A: its faces are exactly the 16 triangles of the band (used for
        Aset = Set(intb[nslab+1, :, :])                       # Z cap Z' = Pi in (P4), i.e., A is a face set of C)
        bandA = Set(sort(P.v) for P in entP if onband(P, Aset))
        check("A_$(inside): the entrance faces of C with all vertices on slice $nslab are exactly the $(2J) band triangles",
              bandA == slice_triangles(intb, nslab))
    end
    Eprime = [P for P in exitP if !onband(P, Oset)]          # E'_Omega = cl(C^- minus Omega)
    comp = vcomp(Eprime)
    omega_verts = Set(vcat([P.v for P in exitP if onband(P, Oset)]...))
    u0, uJ = uedge(outtb, 0, 0), uedge(outtb, 0, J)          # the u-edges of Omega
    a0, aJ = uedge(intb, nslab, 0), uedge(intb, nslab, J)    # the u-edges of A
    component_of(e) = (cs = unique(get(comp, x, 0) for x in e); length(cs) == 1 ? cs[1] : -1)   # 0: not in E'
    Eedges = Set(minmax(P.v[i], P.v[mod1(i + 1, length(P.v))]) for P in Eprime for i in 1:length(P.v))
    isedge(e) = (v = collect(e); length(v) == 2 && minmax(v...) in Eedges)
    # Lemma 5.4 (iii): E' has exactly two components
    two_components = length(unique(values(comp))) == 2
    # the four u-edges are edges of faces of E', not only their vertices
    uedges_in_E = all(isedge, (u0, uJ, a0, aJ))
    # Lemma 5.4 (i): Omega and E' share exactly the vertices of the u-edges of Omega, so (by (P1): faces meet only in
    # common vertices and edges, and the u-edges are the only edges of Omega between these vertices) Omega cap E' =
    # the two u-edges
    meet_in_uedges = intersect(omega_verts, keys(comp)) == union(u0, uJ)
    # Lemma 5.4 (iii): the u-edges of Omega lie in different components, and so do the u-edges of A
    c0, cJ = component_of(u0), component_of(uJ)
    omega_split = c0 > 0 && cJ > 0 && c0 != cJ
    arrival_split = component_of(a0) in (c0, cJ) && component_of(aJ) in (c0, cJ) && component_of(a0) != component_of(aJ)
    # (ii) A cap C^- = the u-edges of A, and (i) Omega cap (next segment)^- = the u-edges of Omega, are checked in (P4)
    ok = two_components && uedges_in_E && meet_in_uedges && omega_split && arrival_split
    sgn = ok ? (component_of(a0) == c0 ? 1 : -1) : 0          # eta(A, Omega)
    eta[(inside, outside)] = sgn
    if ok && inside == outside              # descriptive: the parts (FACETAGS) forming the two components of E'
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
# the transfer of a loop is the product of the eta along the word (each tube transfer maps the arc class to the
# arc class by Lemma 5.3), and its Lefschetz number is -h (only H_1 is nonzero)
for w in ("L", "R", "LR", "LLR", "LRR", "LLRLR")
    h = prod(eta[(Symbol(w[i]), Symbol(w[mod1(i + 1, length(w))]))] for i in 1:length(w))
    say(@sprintf("  word %-6s: h_{B_s} = %+d on H_1, Lef(h_{B_s}) = %+d", w, h, -h))
end

say(@sprintf("\nRESULT: %s   (total %.0f s)", allok ? "ALL HYPOTHESES VERIFIED" : "VERIFICATION FAILED", time() - t0))
reportfile = length(ARGS) > 0 ? ARGS[1] * ".validation.txt" : joinpath(@__DIR__, "data", "validation_report.txt")
open(reportfile, "w") do io
    write(io, String(take!(REPORT)))
end
exit(allok ? 0 : 1)

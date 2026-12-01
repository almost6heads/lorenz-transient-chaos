#
# make_scad.jl
#
# OpenSCAD models of the Lorenz block for multicolor 3D printing. Three
# models are written to the folder print3d/:
#
#   lorenz_block_full.scad      the complete block (junction and both tubes)
#   lorenz_block_junction.scad  the junction C with four stubs (beginning
#                               of L_1, R_1, and end of L_4, R_4)
#   lorenz_block_segments.scad  the complete block, one color per segment
#                               (C, L_1..L_4, R_1..R_4), seams black
#
# Colors of models 1 and 2: Exit faces magenta, entrance faces green, and
# seams (where segments meet) yellow.
#
# Each color is a separate closed solid (no overlaps, and together they
# form the block), so that a multicolor slicer (e.g. Snapmaker Luban or
# Orca) can assign one filament per part. In each .scad file, set `part`
# to "exit", "entry", "seam", or "all" (preview). See README.md in this
# folder for the export commands.
#
# Volumes: The tubes are cut into cells (hexahedra between sampled
# slices). The cells of a thin band along each u-edge (exit faces) are
# magenta, the other cells green, and the cells within a short distance
# of a cut between two segments (and at the tube ends at the junction)
# yellow. The junction (filled by thin TetGen tetrahedra) is colored by a
# skin: Each exit region of its boundary (the caps and the bottom strip
# G_b) is offset inward by a fixed depth (0.8 mm at print scale) along
# the vertex normals, which gives thin shells. In OpenSCAD the exit part
# of the junction is (junction ∩ shells), and its entrance part is
# (junction minus shells). The tube parts are the boundaries of the
# unions of their cells, computed combinatorially, with consistent
# outward orientation. Use OpenSCAD's manifold backend
# (--backend=manifold) for the CSG of the junction.
#
# Thickness: The tubes are 0.4 units thick in the stable direction (2 mm
# at 5 mm per unit), which is too thin to print well. The models are
# therefore thickened to `thick=<mm>` (default 4 mm) at print scale:
# Every tube cross-section is stretched about its mid-surface in the
# thickness direction (the nu-direction of the tube grid), and the
# surface of the junction follows smoothly (see thicken!). Only the
# thickness is exaggerated. The center surfaces of the tubes, the widths
# of the tubes, and the shape of the junction in the other directions
# are unchanged, and thick=0 gives the true geometry.
#
# Usage (from the top folder of this repository):
#
#     julia --project=. print3d/make_scad.jl [full] [junction] [segments] [thick=<mm>]
#
# By default, all three models are written, with thick=4.
#

using StaticArrays, LinearAlgebra, SparseArrays, Printf
include(joinpath(@__DIR__, "..", "src", "LorenzBlock.jl"))
using .LorenzBlock

# The block, its true geometry X0, the options, and the tube thickness H0

B = read_block(joinpath(@__DIR__, "..", "data", "lorenz_block_r18.txt"))
I = size(B.tubeL, 1) - 1
J = size(B.tubeL, 2) - 1
const P3 = SVector{3,Float64}
const X0 = copy(B.X)                                               # true geometry; B.X is thickened per model
const THICK_MM = (i = findfirst(startswith("thick="), ARGS); i === nothing ? 4.0 : parse(Float64, ARGS[i][7:end]))
const MODELS = filter(!startswith("thick="), ARGS)
const H0 = norm(X0[B.tubeL[1, 1, 2]] - X0[B.tubeL[1, 1, 1]])     # tube thickness (0.4)

###############################################################################
#                                                                             #
#   Tube cells with shared vertices                                           #
#                                                                             #
###############################################################################

"""
    Model

The tube cells of a model, with shared vertices.

The struct has the following fields:
* `pts::Vector{P3}`: The vertices.
* `pid::Dict{NTuple{3,Float64},Int}`: The index of every vertex.
* `hexes::Vector{Tuple{NTuple{8,Int},Symbol}}`: The hexahedral cells, with
  the vertices `(v000,v100,v110,v010,v001,v101,v111,v011)` and a color.
"""
mutable struct Model
    pts::Vector{P3}
    pid::Dict{NTuple{3,Float64},Int}
    hexes::Vector{Tuple{NTuple{8,Int},Symbol}}       # (v000,v100,v110,v010,v001,v101,v111,v011), color
end
Model() = Model(P3[], Dict{NTuple{3,Float64},Int}(), [])

# The index of the vertex x, which is added if it is new

vid!(m::Model, x) = get!(m.pid, (x[1], x[2], x[3])) do
    push!(m.pts, P3(x))
    length(m.pts)
end

"""
    add_tube!(m, tb, sl; f=0.3, seam=(a, a2) -> false, override=(a, a2) -> nothing)

Add the cells of the tube grid `tb` between the sampled slices `sl`.

The cells are hexahedra between consecutive sampled slices `a, a2` and
consecutive label positions `0, f, 1, 2, ..., J-1, J-f, J`, i.e., the
first and the last label strip are split at the fraction `f`. The cells
of the outer bands of width `f` get the color `:exit`, the others
`:entry`. If `seam(a, a2)` is true, the cells get the color `:seam`. If
`override(a, a2)` returns a color, this color is used instead.
"""
function add_tube!(m::Model, tb, sl::Vector{Int}; f=0.3, seam=(a, a2) -> false, override=(a, a2) -> nothing)
    q(a, b, nu) = B.X[tb[a+1, b+1, nu+1]]

    # Label positions 0, f, 1, 2, ..., J-1, J-f, J. Fractional labels are
    # interpolated within a strip

    labs = vcat([0.0, f], collect(1.0:J-1), [J - f, Float64(J)])
    function pt(a, l, nu)
        b = clamp(floor(Int, l), 0, J - 1)
        w = l - b
        return (1 - w) * q(a, b, nu) + w * q(a, b + 1, nu)
    end
    for k in 1:length(sl)-1
        a, a2 = sl[k], sl[k+1]
        for i in 1:length(labs)-1
            l1, l2 = labs[i], labs[i+1]
            col = (i == 1 || i == length(labs) - 1) ? :exit : :entry
            seam(a, a2) && (col = :seam)
            ov = override(a, a2)
            ov === nothing || (col = ov)
            v = (vid!(m, pt(a, l1, 0)), vid!(m, pt(a2, l1, 0)), vid!(m, pt(a2, l2, 0)), vid!(m, pt(a, l2, 0)),
                 vid!(m, pt(a, l1, 1)), vid!(m, pt(a2, l1, 1)), vid!(m, pt(a2, l2, 1)), vid!(m, pt(a, l2, 1)))
            push!(m.hexes, (v, col))
        end
    end
end

###############################################################################
#                                                                             #
#   Junction surface and exit skins                                           #
#                                                                             #
###############################################################################

"""
    chamber_surface() -> Vector{Tuple{NTuple{3,Int},Symbol}}

Outward-oriented boundary triangles of the junction, with their color.

The triangles are the faces of the junction tetrahedra which belong to
only one tetrahedron. Their color is `:exit`, `:entry`, or `:band`.
"""
function chamber_surface()

    # Faces of the junction tetrahedra, with the centers of their cells

    occ = Dict{NTuple{3,Int},Vector{Tuple{NTuple{3,Int},P3}}}()
    for (i, (kind, v)) in enumerate(B.cells)
        B.tags[i] == :C || continue
        ctr = sum(B.X[j] for j in v) / 4
        for f in ((1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4))
            t = (v[f[1]], v[f[2]], v[f[3]])
            push!(get!(occ, Tuple(sort(collect(t))), []), (t, ctr))
        end
    end

    # Boundary faces, oriented away from the cell center

    out = Tuple{NTuple{3,Int},Symbol}[]
    for (k, o) in occ
        length(o) == 1 || continue
        t, ctr = o[1]
        a, b, c = B.X[t[1]], B.X[t[2]], B.X[t[3]]
        dot(cross(b - a, c - a), (a + b + c) / 3 - ctr) < 0 && (t = (t[1], t[3], t[2]))
        tg = get(B.ftag, k, :none)
        push!(out, (t, tg in (:C_cap, :C_bottom_free) ? :exit : tg in (:C_wall, :C_top_free) ? :entry : :band))
    end
    return out
end
const SURF = chamber_surface()          # orientation decided on the true geometry (the tets are not deformed)

"""
    thicken!(k)

Set `B.X` to the geometry with tubes `k` times thicker (`k >= 1`).

The tube vertices are moved as `q(a,b,nu) -> m + k (q - m)`, where `m` is
the midpoint of `q(a,b,0)` and `q(a,b,1)`. Hence the band vertices (shared
with the junction) move by `d = (k-1)(q - m)`, i.e., by `(k-1)H0/2` along
the thickness direction. The other vertices of the junction surface move
by a vector `d` which interpolates these:
* Along each crease between two faces (wall/cap, wall/G_b, cap/G_t, ...),
  linearly in arc length between its two end vertices (band corners).
* On the faces (walls, caps, G_t, G_b), by the discrete harmonic
  extension (mean-value weights) of the band and crease values.

So the walls move outward by about `(k-1)H0/2`, as the `s`-sides of the
tubes which they continue, and the caps widen accordingly. Interior
junction vertices are not moved, since only the surface is used for
printing.
"""
function thicken!(k)
    B.X .= X0
    k == 1 && return

    # Displacements of the tube vertices

    d = Dict{Int,P3}()
    for tb in (B.tubeL, B.tubeR), a in 1:size(tb, 1), b in 1:size(tb, 2)
        q0, q1 = X0[tb[a, b, 1]], X0[tb[a, b, 2]]
        h = (k - 1) * (q1 - q0) / 2
        d[tb[a, b, 1]] = -h
        d[tb[a, b, 2]] = h
    end

    # The surface graph of the junction

    tag(t) = get(B.ftag, Tuple(sort(collect(t))), :band)
    nbr = Dict{Int,Set{Int}}()
    emap = Dict{Tuple{Int,Int},Vector{Int}}()
    for (f, (t, _)) in enumerate(SURF), (i, j) in ((1, 2), (2, 3), (3, 1))
        push!(get!(nbr, t[i], Set{Int}()), t[j])
        push!(get!(nbr, t[j], Set{Int}()), t[i])
        push!(get!(emap, minmax(t[i], t[j]), Int[]), f)
    end

    # Creases: Edges between two different faces (walls, caps, G_t, G_b),
    # which form polylines between band corners. Their vertices are moved
    # by linear interpolation in arc length

    wc = [e for (e, fs) in emap if length(Set(tag(SURF[f][1]) for f in fs)) == 2 && !(e[1] in keys(d) && e[2] in keys(d))]
    adj = Dict{Int,Vector{Int}}()
    for (u, v) in wc
        push!(get!(adj, u, Int[]), v)
        push!(get!(adj, v, Int[]), u)
    end
    band = Set(keys(d))
    seen = Set{Int}()
    for s in keys(adj)
        (s in band && !(s in seen)) || continue                 # start at a band corner
        for nxt in adj[s]
            path = [s, nxt]
            while !(path[end] in band)
                length(adj[path[end]]) == 2 || error("thicken!: crease vertex of degree $(length(adj[path[end]]))")
                push!(path, first(v for v in adj[path[end]] if v != path[end-1]))
            end
            push!(seen, path[end])
            L = vcat(0.0, cumsum([norm(X0[path[i+1]] - X0[path[i]]) for i in 1:length(path)-1]))
            for i in 2:length(path)-1
                d[path[i]] = (1 - L[i] / L[end]) * d[path[1]] + L[i] / L[end] * d[path[end]]
            end
        end
        push!(seen, s)
    end

    # Mean-value weights on the surface, and the harmonic extension of the
    # displacements to the free vertices (sparse direct solve)

    w = Dict{Tuple{Int,Int},Float64}()
    for (t, _) in SURF, i in 1:3
        p, q, r = t[i], t[mod1(i + 1, 3)], t[mod1(i + 2, 3)]
        e1, e2 = X0[q] - X0[p], X0[r] - X0[p]
        th = atan(norm(cross(e1, e2)), dot(e1, e2))
        tn = tan(th / 2)
        w[(p, q)] = get(w, (p, q), 0.0) + tn / norm(e1)
        w[(p, r)] = get(w, (p, r), 0.0) + tn / norm(e2)
    end
    free = [v for v in keys(nbr) if !haskey(d, v)]
    fid = Dict(v => i for (i, v) in enumerate(free))
    Is = Int[]
    Js = Int[]
    Vs = Float64[]
    rhs = zeros(length(free), 3)
    for v in free, u in nbr[v]
        ww = w[(v, u)]
        i = fid[v]
        push!(Is, i)
        push!(Js, i)
        push!(Vs, ww)
        if haskey(fid, u)
            push!(Is, i)
            push!(Js, fid[u])
            push!(Vs, -ww)
        else
            rhs[i, :] .+= ww .* d[u]
        end
    end
    sol = sparse(Is, Js, Vs, length(free), length(free)) \ rhs
    for (i, v) in enumerate(free)
        d[v] = P3(sol[i, 1], sol[i, 2], sol[i, 3])
    end

    # Untangle: A few slivers at the corners of the junction (a vertex very
    # close to a band vertex) may flip. The non-band vertices of flipped
    # triangles are moved with their nearest neighbors (inverse squared
    # distance weights)

    flipped() = [t for (t, _) in SURF if dot(cross(X0[t[2]] - X0[t[1]], X0[t[3]] - X0[t[1]]),
                 cross(X0[t[2]] + d[t[2]] - X0[t[1]] - d[t[1]], X0[t[3]] + d[t[3]] - X0[t[1]] - d[t[1]])) <= 0]
    fl = flipped()
    nround = 0
    while !isempty(fl) && nround < 100
        nround += 1
        for v in Set(v for t in fl for v in t if !(v in band))
            ws = [1 / sum(abs2, X0[u] - X0[v]) for u in nbr[v]]
            d[v] = sum(w * d[u] for (w, u) in zip(ws, nbr[v])) / sum(ws)
        end
        fl = flipped()
    end
    isempty(fl) || @warn "thicken!: $(length(fl)) junction surface triangles still flipped"
    for (v, dv) in d
        B.X[v] = X0[v] + dv
    end
    return
end

# The thickening factor for a scale (in mm per unit), the factor of the
# current model, and the switch to a new scale

thickfactor(scale_mm) = max(1.0, THICK_MM / (H0 * scale_mm))
THICK_K = 1.0                            # factor of the current model (set by use_scale!)
function use_scale!(scale_mm)
    global THICK_K = thickfactor(scale_mm)
    thicken!(THICK_K)
end

"""
    exit_skins(surf, depth) -> Vector

Closed shells of depth `depth` below the exit regions of the junction surface.

There is one shell per connected component of the exit faces. Each shell
consists of the outer surface, the surface offset inward along the
vertex normals (reversed), and side walls along the boundary.
"""
function exit_skins(surf, depth)
    tris = [t for (t, c) in surf if c == :exit]

    # Connected components of the exit faces (shared edges)

    par = collect(1:length(tris))
    function fnd(i)
        while par[i] != i
            par[i] = par[par[i]]
            i = par[i]
        end
        return i
    end
    em = Dict{Tuple{Int,Int},Int}()
    for (k, t) in enumerate(tris), (i, j) in ((1, 2), (2, 3), (3, 1))
        e = minmax(t[i], t[j])
        if haskey(em, e)
            (a, b) = (fnd(k), fnd(em[e]))
            a != b && (par[a] = b)
        else
            em[e] = k
        end
    end

    # One shell per component

    shells = []
    for r in unique(fnd.(1:length(tris)))
        T = [tris[k] for k in eachindex(tris) if fnd(k) == r]

        # Vertex normals, and the offset vertices

        nrm = Dict{Int,P3}()
        for t in T
            a, b, c = B.X[t[1]], B.X[t[2]], B.X[t[3]]
            n = cross(b - a, c - a)
            for v in t
                nrm[v] = get(nrm, v, zero(P3)) + n
            end
        end
        vs = collect(keys(nrm))
        idx = Dict(v => k for (k, v) in enumerate(vs))
        nv = length(vs)
        pts = vcat([B.X[v] for v in vs], [B.X[v] - depth * normalize(nrm[v]) for v in vs])

        # The outer faces (outward) and the inner faces (reversed)

        faces = NTuple{3,Int}[]
        for t in T
            push!(faces, (idx[t[1]], idx[t[2]], idx[t[3]]))                      # outer (outward)
            push!(faces, (idx[t[1]] + nv, idx[t[3]] + nv, idx[t[2]] + nv))       # inner (reversed)
        end

        # Side walls along the boundary edges of the component

        cnt = Dict{Tuple{Int,Int},Int}()
        for t in T, (i, j) in ((1, 2), (2, 3), (3, 1))
            e = minmax(t[i], t[j])
            cnt[e] = get(cnt, e, 0) + 1
        end
        for t in T, (i, j) in ((1, 2), (2, 3), (3, 1))
            cnt[minmax(t[i], t[j])] == 1 || continue
            a, b = idx[t[i]], idx[t[j]]
            push!(faces, (b, a, a + nv))
            push!(faces, (b, a + nv, b + nv))
        end
        push!(shells, (pts, faces))
    end
    return shells
end

###############################################################################
#                                                                             #
#   Boundary of the union of the cells of one color                           #
#                                                                             #
###############################################################################

# The faces of a hexahedron (v000,v100,v110,v010,v001,v101,v111,v011)

const HEXFACES = ((1, 4, 3, 2), (5, 6, 7, 8), (1, 2, 6, 5), (2, 3, 7, 6), (3, 4, 8, 7), (4, 1, 5, 8))

"""
    part_triangles(m, col) -> Vector{NTuple{3,Int}}

Outward boundary triangles of the union of the cells of the color `col`.

The faces which belong to only one cell of this color form the boundary.
Quads are split along the diagonal through their smallest vertex id.
"""
function part_triangles(m::Model, col::Symbol)

    # Faces of the cells of this color: Sorted key -> occurrences
    # (ordered face, cell center)

    faces = Dict{Vector{Int},Vector{Tuple{Vector{Int},P3}}}()
    for (v, c) in m.hexes
        c == col || continue
        ctr = sum(m.pts[i] for i in v) / 8
        for f in HEXFACES
            fv = [v[i] for i in f]
            push!(get!(faces, sort(fv), []), (fv, ctr))
        end
    end

    # The faces which occur once, oriented outward

    tris = NTuple{3,Int}[]
    for (key, occ) in faces
        length(occ) == 1 || continue                     # interior face of this color region
        fv, ctr = occ[1]
        if length(fv) == 4

            # Quad: Orient the whole quad (normal from its diagonals), not
            # each triangle, since the triangles of thin, thick cells (exit
            # bands of thickened tubes) can tilt so far that a test per
            # triangle fails. Then split along the diagonal through the
            # smallest id

            p = [m.pts[i] for i in fv]
            dot(cross(p[3] - p[1], p[4] - p[2]), sum(p) / 4 - ctr) < 0 && (fv = reverse(fv))
            k = argmin(fv)
            fv = circshift(fv, 1 - k)
            append!(tris, [(fv[1], fv[2], fv[3]), (fv[1], fv[3], fv[4])])
        else
            a, b, c = m.pts[fv[1]], m.pts[fv[2]], m.pts[fv[3]]
            t = (fv[1], fv[2], fv[3])
            push!(tris, dot(cross(b - a, c - a), (a + b + c) / 3 - ctr) > 0 ? t : (t[1], t[3], t[2]))   # outward
        end
    end
    return tris
end

###############################################################################
#                                                                             #
#   OpenSCAD output                                                           #
#                                                                             #
###############################################################################

# The colors of models 1 and 2

const RGB = Dict(:exit => "#E0009A", :entry => "#3CB043", :seam => "#FFD000")

"""
    write_scad(file, m, scale_mm, title; skin_mm=0.8) -> (counts, nvertices)

Write an OpenSCAD model with the parts exit, entry, and seam.

The tube parts are the boundaries of the unions of the cells of `m` of
each color. The junction is its closed boundary surface, split into the
exit part (the intersection with the exit skins of depth `skin_mm`) and
the entrance part (the rest).
"""
function write_scad(file, m::Model, scale_mm, title; skin_mm=0.8)
    io = open(file, "w")

    # Header, with the parameters `part` and `scale_mm`

    println(io, "// ", title)
    println(io, "// Lorenz block for sigma = 10, b = 8/3, r = 18 (paper: On detecting periodic orbits and Lorenz-like chaotic dynamics).")
    println(io, "// EXIT faces magenta, ENTRANCE faces green, SEAMS between segments yellow. Each color is a separate closed solid.")
    THICK_K > 1 ? @printf(io, "// Thickness exaggerated: tubes %.2f mm thick at scale_mm = %g (true thickness %.2f mm); see make_scad.jl.\n",
                          THICK_K * H0 * scale_mm, scale_mm, H0 * scale_mm) :
                  @printf(io, "// True thickness: tubes %.2f mm thick at scale_mm = %g.\n", H0 * scale_mm, scale_mm)
    println(io, "// Export one STL per color, e.g.  openscad -D 'part=\"exit\"' -o exit.stl ", basename(file))
    println(io, "part = \"all\";        // \"all\" (preview), \"exit\", \"entry\", \"seam\"")
    @printf(io, "scale_mm = %g;        // millimetres per unit of the Lorenz coordinates\n\n", scale_mm)

    # The tube parts: Points and faces

    used = Int[]
    parts = Dict{Symbol,Vector{NTuple{3,Int}}}()
    for col in (:exit, :entry, :seam)
        tris = part_triangles(m, col)
        parts[col] = tris
        append!(used, [i for t in tris for i in t])
    end
    used = sort(unique(used))
    newid = Dict(v => k - 1 for (k, v) in enumerate(used))
    println(io, "P = [")
    for v in used
        x = m.pts[v]
        @printf(io, "[%.6f,%.6f,%.6f],\n", x[1], x[2], x[3])
    end
    println(io, "];\n")
    for col in (:exit, :entry, :seam)
        println(io, "F_", col, " = [")
        for t in parts[col]
            # OpenSCAD expects faces ordered clockwise when seen from outside
            @printf(io, "[%d,%d,%d],\n", newid[t[1]], newid[t[3]], newid[t[2]])
        end
        println(io, "];\n")
    end

    # The junction: Outward surface and exit skins (OpenSCAD faces are
    # clockwise from outside, so the orientation is reversed)

    surf = SURF
    cid = Dict{Int,Int}()
    CP = P3[]
    for (t, _) in surf, v in t
        haskey(cid, v) || (push!(CP, B.X[v]); cid[v] = length(CP) - 1)
    end
    println(io, "PC = [")
    for x in CP
        @printf(io, "[%.6f,%.6f,%.6f],\n", x[1], x[2], x[3])
    end
    println(io, "];")
    println(io, "FC = [")
    for (t, _) in surf
        @printf(io, "[%d,%d,%d],\n", cid[t[1]], cid[t[3]], cid[t[2]])
    end
    println(io, "];\n")
    shells = exit_skins(surf, skin_mm / scale_mm)
    for (k, (pts, faces)) in enumerate(shells)
        println(io, "PS$(k) = [")
        for x in pts
            @printf(io, "[%.6f,%.6f,%.6f],\n", x[1], x[2], x[3])
        end
        println(io, "];")
        println(io, "FS$(k) = [")
        for t in faces
            @printf(io, "[%d,%d,%d],\n", t[1] - 1, t[3] - 1, t[2] - 1)
        end
        println(io, "];")
    end

    # The CSG: The parts exit, entry, and seam

    println(io, "\nmodule junction() polyhedron(points = PC, faces = FC, convexity = 10);")
    println(io, "module skins() union() {", join(["polyhedron(points = PS$(k), faces = FS$(k), convexity = 10);" for k in eachindex(shells)], " "), "}\n")
    println(io, "if (part == \"all\" || part == \"exit\") color(\"$(RGB[:exit])\") scale(scale_mm) union() {")
    println(io, "    polyhedron(points = P, faces = F_exit, convexity = 10);")
    println(io, "    intersection() { junction(); skins(); }\n}")
    println(io, "if (part == \"all\" || part == \"entry\") color(\"$(RGB[:entry])\") scale(scale_mm) union() {")
    println(io, "    polyhedron(points = P, faces = F_entry, convexity = 10);")
    println(io, "    difference() { junction(); skins(); }\n}")
    println(io, "if (part == \"all\" || part == \"seam\") color(\"$(RGB[:seam])\") scale(scale_mm) polyhedron(points = P, faces = F_seam, convexity = 10);")
    close(io)
    return Dict(c => length(parts[c]) for c in keys(parts)), length(used)
end

# Is the model `name` requested on the command line?

want(name) = isempty(MODELS) || name in MODELS

###############################################################################
#                                                                             #
#   Model 1: The complete block                                               #
#                                                                             #
###############################################################################

# The tubes are sampled every `step` slices, and at the cuts 0, 1217,
# 2143, 3075, 3200 and at distance `w` from them. The slabs within `w`
# of a cut are seams

cuts = vcat([0], [last(s) + 1 for s in SEGMENTS[1:3]], [I])         # 0, 1217, 2143, 3075, 3200
step = 16                                                           # sampling step
w = 16                                                              # half-width of the seam rings
sl1 = sort(unique(vcat(collect(0:step:I), cuts, [c - w for c in cuts if c - w >= 0], [c + w for c in cuts if c + w <= I])))
isseam(a, a2) = any(c -> (a >= c - w && a2 <= c + w), cuts)
if want("full")
    use_scale!(5.0)
    m1 = Model()
    for tb in (B.tubeL, B.tubeR)
        add_tube!(m1, tb, sl1; f=0.3, seam=isseam)
    end
    c1, nv1 = write_scad(joinpath(@__DIR__, "lorenz_block_full.scad"), m1, 5.0, "Model 1: the complete Lorenz block (junction and both wings)")
    println("model 1: ", length(m1.hexes), " tube cells; tube triangles ", c1, ", vertices ", nv1)
end

###############################################################################
#                                                                             #
#   Model 2: The junction with four stubs                                     #
#                                                                             #
###############################################################################

# The stubs have the length `stub` (in slabs), are sampled every `step2`
# slices, have seam rings of width `w2` at the junction, and end layers
# of width `endw` (exit at the end of a departing stub, entrance at the
# beginning of an arriving stub)

stub = 200                                                          # stub length in slabs
step2 = 8                                                           # sampling step
w2 = 16                                                             # width of the seam ring
endw = 4                                                            # width of the end layer
if want("junction")
    use_scale!(10.0)
    m2 = Model()
    for tb in (B.tubeL, B.tubeR)
        s_dep = sort(unique(vcat(collect(0:step2:stub), [w2, stub - endw])))                  # departing stub (L_1 / R_1)
        add_tube!(m2, tb, s_dep; f=0.25, seam=(a, a2) -> a2 <= w2, override=(a, a2) -> a >= stub - endw ? :exit : nothing)
        s_arr = sort(unique(vcat(collect(I-stub:step2:I), [I - w2, I - stub + endw])))           # arriving stub (L_4 / R_4)
        add_tube!(m2, tb, s_arr; f=0.25, seam=(a, a2) -> a >= I - w2, override=(a, a2) -> a2 <= I - stub + endw ? :entry : nothing)
    end
    c2, nv2 = write_scad(joinpath(@__DIR__, "lorenz_block_junction.scad"), m2, 10.0, "Model 2: the junction C with stubs of L_1, R_1 (departing) and L_4, R_4 (arriving)")
    println("model 2: ", length(m2.hexes), " tube cells; tube triangles ", c2, ", vertices ", nv2)
end

###############################################################################
#                                                                             #
#   Model 3: The complete block, one color per segment                        #
#                                                                             #
###############################################################################

# Same geometry and sampling as model 1. Every tube cell gets the color
# of its segment (L_1..L_4, R_1..R_4 = M(L_k)), the junction C is one
# solid of its own color, and the cells within `w` slices of a cut
# between two segments (also at the junction, i.e., next to the bands
# A_L, A_R, D_L, D_R) form the seams (the transitions), in a separate
# color. The colors are those of Figure 11 of the paper
# (figures/blk_overview_segments.png), except that C is light gray (the
# dark gray of the figure is hard to tell from the black seams in print).
# The seams are black, as the outlines of the glued slices there

const SEGRGB = Dict(:C => "#BDBDBD", :L1 => "#1F78B5", :L2 => "#66B3E6", :L3 => "#1A9E78", :L4 => "#8C66BF",
                    :R1 => "#D95E00", :R2 => "#FCAD4D", :R3 => "#CC3333", :R4 => "#A68C26", :seam => "#1A1A1A")
const SEGPARTS = (:C, :L1, :L2, :L3, :L4, :R1, :R2, :R3, :R4, :seam)

"""
    write_scad_segments(file, m, scale_mm, title) -> (counts, nvertices)

Write an OpenSCAD model with one part per segment, and the seams.
"""
function write_scad_segments(file, m::Model, scale_mm, title)
    io = open(file, "w")

    # Header, with the parameters `part` and `scale_mm`

    println(io, "// ", title)
    println(io, "// Lorenz block for sigma = 10, b = 8/3, r = 18 (paper: On detecting periodic orbits and Lorenz-like chaotic dynamics).")
    println(io, "// One color per segment (C, L1..L4, R1..R4); the seams (transitions between consecutive segments) black.")
    THICK_K > 1 ? @printf(io, "// Thickness exaggerated: tubes %.2f mm thick at scale_mm = %g (true thickness %.2f mm); see make_scad.jl.\n",
                          THICK_K * H0 * scale_mm, scale_mm, H0 * scale_mm) :
                  @printf(io, "// True thickness: tubes %.2f mm thick at scale_mm = %g.\n", H0 * scale_mm, scale_mm)
    println(io, "// Each part is a separate closed solid. Export one STL per part, e.g.  openscad -D 'part=\"L1\"' -o L1.stl ", basename(file))
    println(io, "part = \"all\";        // \"all\" (preview), ", join(["\"$(p)\"" for p in SEGPARTS], ", "))
    @printf(io, "scale_mm = %g;        // millimetres per unit of the Lorenz coordinates\n\n", scale_mm)

    # The tube parts: Points and faces (clockwise from outside)

    tubeparts = [p for p in SEGPARTS if p != :C]
    used = Int[]
    parts = Dict{Symbol,Vector{NTuple{3,Int}}}()
    for col in tubeparts
        tris = part_triangles(m, col)
        parts[col] = tris
        append!(used, [i for t in tris for i in t])
    end
    used = sort(unique(used))
    newid = Dict(v => k - 1 for (k, v) in enumerate(used))
    println(io, "P = [")
    for v in used
        x = m.pts[v]
        @printf(io, "[%.6f,%.6f,%.6f],\n", x[1], x[2], x[3])
    end
    println(io, "];\n")
    for col in tubeparts
        println(io, "F_", col, " = [")
        for t in parts[col]
            @printf(io, "[%d,%d,%d],\n", newid[t[1]], newid[t[3]], newid[t[2]])
        end
        println(io, "];\n")
    end

    # The junction: Its closed outward boundary

    surf = SURF
    cid = Dict{Int,Int}()
    CP = P3[]
    for (t, _) in surf, v in t
        haskey(cid, v) || (push!(CP, B.X[v]); cid[v] = length(CP) - 1)
    end
    println(io, "PC = [")
    for x in CP
        @printf(io, "[%.6f,%.6f,%.6f],\n", x[1], x[2], x[3])
    end
    println(io, "];")
    println(io, "FC = [")
    for (t, _) in surf
        @printf(io, "[%d,%d,%d],\n", cid[t[1]], cid[t[3]], cid[t[2]])
    end
    println(io, "];\n")

    # One part per segment

    println(io, "if (part == \"all\" || part == \"C\") color(\"$(SEGRGB[:C])\") scale(scale_mm) polyhedron(points = PC, faces = FC, convexity = 10);")
    for col in tubeparts
        println(io, "if (part == \"all\" || part == \"$(col)\") color(\"$(SEGRGB[col])\") scale(scale_mm) polyhedron(points = P, faces = F_$(col), convexity = 10);")
    end
    close(io)
    parts[:C] = [t for (t, _) in surf]
    return Dict(c => length(parts[c]) for c in keys(parts)), length(used)
end
if want("segments")
    use_scale!(5.0)
    m3 = Model()
    segof(a) = findfirst(r -> a in r, SEGMENTS)
    for (tb, side) in ((B.tubeL, "L"), (B.tubeR, "R"))
        add_tube!(m3, tb, sl1; f=0.3, override=(a, a2) -> isseam(a, a2) ? :seam : Symbol(side, segof(a)))
    end
    c3, nv3 = write_scad_segments(joinpath(@__DIR__, "lorenz_block_segments.scad"), m3, 5.0,
                                  "Model 3: the complete Lorenz block, one color per segment, seams between segments black")
    println("model 3: ", length(m3.hexes), " tube cells; triangles per part ", c3, ", tube vertices ", nv3)
end

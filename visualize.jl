#
# visualize.jl
#
# Figures of the Lorenz block (sigma = 10, b = 8/3, r = 18) for the paper:
# The segments, the exit and entrance sets, the individual pieces, the
# junction (chamber) and its faces, cross-sections, the discretization
# of the tubes, and the bottom of the junction. Not part of the proof.
#
# Color code: Exit faces in shades of magenta, entrance faces in shades
# of green, and glued faces (slices and bands shared by consecutive
# segments) in yellow.
#
# Names of the junction faces in the code and in the paper:
#
#     :A, :MA    arrival bands A_L, A_R          (top, glued to L_4, R_4)
#     :G         top strip G_t                   (entrance)
#     :S, :MS    departure bands D_L, D_R        (bottom, glued to L_1, R_1)
#     :F         bottom strip G_b                (exit)
#     :W1, :W2   walls W_1, W_2                  (entrance)
#     :Kp, :Km   caps Xi_+, Xi_-                 (exit)
#
# Usage (from the top folder of this repository):
#
#     julia --project=. visualize.jl
#
# The figures blk_*.png are written to the folder figures/.
#

using StaticArrays, LinearAlgebra, Statistics, Printf
using CairoMakie, GeometryBasics, LaTeXStrings
CairoMakie.activate!()
set_theme!(theme_latexfonts(), fontsize=17, Axis=(titlefont=:regular,), Axis3=(titlefont=:regular,))      # one font family (Computer Modern) in all figures
include(joinpath(@__DIR__, "src", "LorenzBlock.jl"))
using .LorenzBlock

# The block, its tube grid sizes, and the segments

B = read_block(joinpath(@__DIR__, "data", "lorenz_block_r18.txt"))
P = B.X
I = size(B.tubeL, 1) - 1
J = size(B.tubeL, 2) - 1
K = size(B.tubeL, 3) - 1
segs = SEGMENTS
OUT = joinpath(@__DIR__, "figures")
mkpath(OUT)

###############################################################################
#                                                                             #
#   Colors and labels                                                         #
#                                                                             #
###############################################################################

P3(x) = Point3f(x[1], x[2], x[3])
rgb(r, g, b, a=1.0) = RGBAf(r, g, b, a)

# Colors of the face types

COL = Dict(
    # exit (magenta family)
    :tube_u => rgb(0.88, 0.0, 0.60), :cap => rgb(0.50, 0.0, 0.42), :F => rgb(1.0, 0.45, 0.80),
    # entrance (green family)
    :tube_s => rgb(0.50, 0.82, 0.42), :wall => rgb(0.05, 0.42, 0.12), :G => rgb(0.0, 0.66, 0.56),
    # glued / cut faces
    :glued => rgb(1.0, 0.82, 0.0), :slice_in => rgb(0.80, 0.97, 0.72), :slice_out => rgb(1.0, 0.78, 0.92))

# Legend labels of the face types

LAB = Dict(:tube_u => rich("tube ", rich("u", font=:italic), "-sides (exit)"), :cap => L"\text{caps }\Xi_\pm\text{ (exit)}", :F => L"\text{bottom strip }G_b\text{ (exit)}",
           :tube_s => rich("tube ", rich("s", font=:italic), "-sides (entrance)"), :wall => L"\text{walls }W_1, W_2\text{ (entrance)}", :G => L"\text{top strip }G_t\text{ (entrance)}",
           :glued => L"\text{glued slices and bands}",
           :slice_in => "in-slice, arrival band (entrance of the segment)", :slice_out => "out-slice, departure band (exit of the segment)")

"""
    lab!(ax, pos, t; fontsize=24, color=:black, kw...)

Text label with a white outline, legible on any background.
"""
function lab!(ax, pos, t; fontsize=24, color=:black, kw...)
    text!(ax, pos, text=t, fontsize=fontsize, color=:white, strokecolor=:white, strokewidth=2.5; kw...)    # halo
    text!(ax, pos, text=t, fontsize=fontsize, color=color; kw...)
end

"""
    leader!(ax, anchor, pos, t; fontsize=24, color=:black, frac=0.82, kw...)

Label at `pos`, joined to the point `anchor` by a thin leader line.

This keeps the labels off the colored faces.
"""
function leader!(ax, anchor, pos, t; fontsize=24, color=:black, frac=0.82, kw...)
    lines!(ax, [Point3f(anchor), Point3f(anchor + frac * (pos - anchor))], color=:black, linewidth=1.3)
    lab!(ax, pos, t; fontsize=fontsize, color=color, align=(:center, :center), kw...)
end

"""
    screenpush(anchor, d, eye, dist)

The point `anchor + dist*d'`, where `d'` is the unit component of `d` orthogonal to the viewing direction `eye`.
"""
function screenpush(anchor, d, eye, dist)
    dp = d - dot(d, eye) * eye
    return anchor + dist * dp / max(norm(dp), 1e-9)
end

# Names of the segments, their LaTeX labels (L1 -> L_1), the names of
# the junction faces, and the colors of the segments

segnames = vcat(["C"], ["L$k" for k in 1:4], ["R$k" for k in 1:4])
tex(nm) = nm == "C" ? L"C" : latexstring(nm[1:1] * "_" * nm[2:end])        # L1 -> L_1
RAW = Dict(:A => "A_L", :MA => "A_R", :S => "D_L", :MS => "D_R", :G => "G_t", :F => "G_b", :W1 => "W_1", :W2 => "W_2", :Kp => "\\Xi_+", :Km => "\\Xi_-")
plab(s) = latexstring(RAW[s])
SEGCOL = Dict("C" => rgb(0.35, 0.35, 0.38), "L1" => rgb(0.12, 0.47, 0.71), "L2" => rgb(0.40, 0.70, 0.90),
              "L3" => rgb(0.10, 0.62, 0.47), "L4" => rgb(0.55, 0.40, 0.75), "R1" => rgb(0.85, 0.37, 0.0),
              "R2" => rgb(0.99, 0.68, 0.30), "R3" => rgb(0.80, 0.20, 0.20), "R4" => rgb(0.65, 0.55, 0.15))

###############################################################################
#                                                                             #
#   Classification of the chamber faces                                       #
#                                                                             #
###############################################################################

# The FACETAGS of the data file distinguish walls, caps, bands, and the
# two strips. The walls W1/W2, the caps K+/K-, and the bands A/M(A),
# S/M(S) are split further by their position. Here dS is the in-plane
# direction from F to the outer u-edge of S, and nS is normal to it

xy(v) = SVector(v[1], v[2])
dS = normalize(xy(P[B.tubeL[1, J+1, 1]]) - xy(P[B.tubeL[1, 1, 1]]))
nS = SVector(-dS[2], dS[1])
Lend = Set(vec(B.tubeL[end, :, :]))
Lstart = Set(vec(B.tubeL[1, :, :]))
ctri = [(collect(k), v) for (k, v) in B.ftag]

"""
    subtag(k, v) -> Symbol

The junction face (`:W1`, `:W2`, `:Kp`, `:Km`, `:A`, `:MA`, `:S`, `:MS`,
`:G`, or `:F`) of the boundary triangle `k` with the FACETAG `v`.
"""
function subtag(k, v)
    c = xy(sum(P[i] for i in k) / 3)
    v == :C_wall && return dot(c, nS) > 0 ? :W1 : :W2
    v == :C_cap && return dot(c, dS) > 0 ? :Kp : :Km
    v == :C_top_band && return all(in(Lend), k) ? :A : :MA
    v == :C_bottom_band && return all(in(Lstart), k) ? :S : :MS
    v == :C_top_free && return :G
    v == :C_bottom_free && return :F
    return :other
end
csub = [subtag(k, v) for (k, v) in ctri]
SUBCOL = Dict(:W1 => COL[:wall], :W2 => COL[:wall], :Kp => COL[:cap], :Km => COL[:cap], :G => COL[:G], :F => COL[:F],
              :A => COL[:glued], :MA => COL[:glued], :S => COL[:glued], :MS => COL[:glued])
for s in (:W1, :W2, :Kp, :Km, :A, :MA, :S, :MS, :G, :F)
    @printf("chamber %-3s %6d triangles\n", s, count(==(s), csub))
end

###############################################################################
#                                                                             #
#   Triangle soups and drawing helpers                                        #
#                                                                             #
###############################################################################

"""
    Soup

A colored triangle soup: Points, triangles, and a color per point.
"""
mutable struct Soup
    pts::Vector{Point3f}
    tri::Vector{GeometryBasics.TriangleFace{Int}}
    col::Vector{RGBAf}
end
Soup() = Soup(Point3f[], GeometryBasics.TriangleFace{Int}[], RGBAf[])

# Add a triangle, or a quad as two triangles, shifted by `off`

function tri!(S::Soup, a, b, c, col; off=SVector(0.0, 0.0, 0.0))
    n = length(S.pts)
    append!(S.pts, [P3(a + off), P3(b + off), P3(c + off)])
    push!(S.tri, GeometryBasics.TriangleFace(n + 1, n + 2, n + 3))
    append!(S.col, fill(col, 3))
end
function quad!(S, a, b, c, d, col; off=SVector(0.0, 0.0, 0.0))
    tri!(S, a, b, c, col; off=off)
    tri!(S, a, c, d, col; off=off)
end

# The tube grid of a side, and its vertex q_{a,b,c}

tbof(name) = name == :L ? B.tubeL : B.tubeR
X(tb, a, b, c) = P[tb[a+1, b+1, c+1]]

"""
    tube!(S, name, ar, colf; off, inslice=nothing, outslice=nothing, keepk=k -> true)

Lateral faces of the slabs `ar` of the tube `name`, and optional end slices.

The faces are colored by their kind (`colf(:tube_u)` or `colf(:tube_s)`),
and only the kinds with `keepk(kind)` are drawn. The end slices are
drawn in the colors `inslice` and `outslice`, if given.
"""
function tube!(S, name, ar, colf; off=SVector(0.0, 0.0, 0.0), inslice=nothing, outslice=nothing, keepk=k -> true)
    tb = tbof(name)
    for a in ar
        if keepk(:tube_u)
            quad!(S, X(tb, a, 0, 0), X(tb, a+1, 0, 0), X(tb, a+1, 0, K), X(tb, a, 0, K), colf(:tube_u); off=off)
            quad!(S, X(tb, a, J, 0), X(tb, a+1, J, 0), X(tb, a+1, J, K), X(tb, a, J, K), colf(:tube_u); off=off)
        end
        keepk(:tube_s) || continue
        for b in 0:J-1
            quad!(S, X(tb, a, b, 0), X(tb, a+1, b, 0), X(tb, a+1, b+1, 0), X(tb, a, b+1, 0), colf(:tube_s); off=off)
            quad!(S, X(tb, a, b, K), X(tb, a+1, b, K), X(tb, a+1, b+1, K), X(tb, a, b+1, K), colf(:tube_s); off=off)
        end
    end
    for (sl, col) in ((inslice, :in), (outslice, :out))
        sl === nothing && continue
        a = col == :in ? first(ar) : last(ar) + 1
        for b in 0:J-1
            quad!(S, X(tb, a, b, 0), X(tb, a, b+1, 0), X(tb, a, b+1, K), X(tb, a, b, K), sl; off=off)
        end
    end
end

"""
    chamber!(S; off, colf=s -> SUBCOL[s], groupoff=nothing, keep=s -> true)

The boundary triangles of the junction, colored by their face.

Only the faces with `keep(s)` are drawn. Every face `s` can be shifted
by its own offset `groupoff[s]` (exploded views).
"""
function chamber!(S; off=SVector(0.0, 0.0, 0.0), colf=s -> SUBCOL[s], groupoff=nothing, keep=s -> true)
    for ((k, v), s) in zip(ctri, csub)
        keep(s) || continue
        o = groupoff === nothing ? off : off + get(groupoff, s, SVector(0.0, 0.0, 0.0))
        tri!(S, P[k[1]], P[k[2]], P[k[3]], colf(s); off=o)
    end
end

"""
    draw!(ax, S::Soup; shading=false, wire=0.0)

Draw a triangle soup as one mesh.
"""
function draw!(ax, S::Soup; shading=false, wire=0.0)
    isempty(S.tri) && return
    m = GeometryBasics.Mesh(S.pts, S.tri)
    mesh!(ax, m, color=S.col, shading=shading, transparency=any(c -> c.alpha < 1, S.col))
    wire > 0 && wireframe!(ax, m, color=(:black, wire), linewidth=0.2)
end

# The edges of the junction boundary, with the faces and triangles on
# either side

edgetags = Dict{Tuple{Int,Int},Vector{Symbol}}()
edgetris = Dict{Tuple{Int,Int},Vector{Int}}()
for (it, ((k, v), s_)) in enumerate(zip(ctri, csub)), (i, j) in ((1, 2), (2, 3), (3, 1))
    push!(get!(edgetags, minmax(k[i], k[j]), Symbol[]), s_)
    push!(get!(edgetris, minmax(k[i], k[j]), Int[]), it)
end

# Outward normals of the junction boundary triangles (away from the
# opposite vertex of their tetrahedron). They are used for hidden-line
# removal, since CairoMakie draws lines on top of meshes

oppv = Dict{Vector{Int},Int}()
for (ci, (kind, v)) in enumerate(B.cells)
    B.tags[ci] == :C || continue
    for i in 1:4
        oppv[sort([v[j] for j in 1:4 if j != i])] = v[i]
    end
end
function outn(k)
    a, b, c = P[k[1]], P[k[2]], P[k[3]]
    n = cross(b - a, c - a)
    return dot(n, P[oppv[sort(k)]] - a) > 0 ? -n : n
end
ctri_n = [outn(k) for (k, v) in ctri]
eyevec(az, el) = SVector(cos(el) * cos(az), cos(el) * sin(az), sin(el))
grpedges = [e for (e, t) in edgetags if length(unique(t)) > 1]

"""
    chamber_edges!(ax; off, groupoff=nothing, width=1.5, eye=nothing, strict=false)

Black lines along the boundaries between the junction faces.

The faces are `W1`, `W2`, `K+-`, `A`, `M(A)`, `G`, `S`, `M(S)`, and `F`,
and the boundary of `F` is drawn in pink. If the viewing direction `eye`
is given, hidden edges are omitted. With `strict`, both adjacent
triangles have to face the viewer, which also removes edges seen through
the other side.
"""
function chamber_edges!(ax; off=SVector(0.0, 0.0, 0.0), groupoff=nothing, width=1.5, eye=nothing, strict=false)
    pts = Point3f[]
    fpts = Point3f[]
    for e in grpedges

        # Hidden edge (strict: both adjacent triangles have to face the
        # viewer, which removes edges seen through the other side)

        eye === nothing || (strict ? all : any)(t -> dot(ctri_n[t], eye) > 0, edgetris[e]) || continue
        ts = unique(edgetags[e])
        if groupoff === nothing
            append!(pts, [P3(P[e[1]] + off), P3(P[e[2]] + off)])
            :F in ts && append!(fpts, [P3(P[e[1]] + off), P3(P[e[2]] + off)])
        else
            for t in ts
                eye === nothing || any(it -> csub[it] == t && dot(ctri_n[it], eye) > 0, edgetris[e]) || continue
                o = off + get(groupoff, t, SVector(0.0, 0.0, 0.0))
                append!(pts, [P3(P[e[1]] + o), P3(P[e[2]] + o)])
                t == :F && append!(fpts, [P3(P[e[1]] + o), P3(P[e[2]] + o)])
            end
        end
    end
    linesegments!(ax, pts, color=:black, linewidth=width)
    isempty(fpts) || linesegments!(ax, fpts, color=COL[:F], linewidth=5)
end

# The outline of slice a, and the center line of the u-side b of the
# slabs ar

function slice_outline(name, a; off=SVector(0.0, 0.0, 0.0))
    tb = tbof(name)
    return [P3(x + off) for x in vcat([X(tb, a, b, 0) for b in 0:J], [X(tb, a, b, K) for b in J:-1:0], [X(tb, a, 0, 0)])]
end
function uedge_line(name, ar, b; off=SVector(0.0, 0.0, 0.0))
    tb = tbof(name)
    return [P3((X(tb, a, b, 0) + X(tb, a, b, K)) / 2 + off) for a in first(ar):last(ar)+1]
end

# The symmetry M, the side and slab range of a segment, and its centroid

mirror(v) = SVector(-v[1], -v[2], v[3])
segcells(nm) = nm == "C" ? nothing : (nm[1] == 'L' ? :L : :R, segs[parse(Int, nm[2:end])])
function segcentroid(nm)
    nm == "C" && return mean(P[i] for (k, v) in ctri for i in k)
    name, ar = segcells(nm)
    tb = tbof(name)
    return mean(X(tb, a, b, c) for a in first(ar):last(ar)+1 for b in (0, J) for c in (0, K))
end

# Legend of face types, and a 3D axis with the common settings

function legend!(fig, pos, keys; nbanks=2)
    Legend(fig[pos...], [PolyElement(color=COL[k], strokecolor=:black, strokewidth=0.5) for k in keys], [LAB[k] for k in keys],
           orientation=:horizontal, nbanks=nbanks, tellwidth=false, tellheight=true, framevisible=true, labelsize=15)
end
function newax(fig, pos; az, el, title="", lim=nothing, deco=true)
    ax = Axis3(fig[pos...], azimuth=az, elevation=el, aspect=:data, title=title, titlesize=20, xlabel=L"x", ylabel=L"y", zlabel=L"z",
               perspectiveness=0.0, viewmode=:fitzoom, protrusions=deco ? 45 : (0, 0, 0, title == "" ? 0 : 35))
    lim === nothing || limits!(ax, lim...)
    deco || (hidedecorations!(ax); hidespines!(ax))
    return ax
end
exitentry(k) = COL[k]

# The slices along which the tube segments are cut, and the two views

cutslices = [last(s) + 1 for s in segs[1:end-1]]           # 1217, 2143, 3075
VIEWS = [(0.25pi, 0.15pi), (1.15pi, 0.2pi)]

###############################################################################
#                                                                             #
#   Figure 1: Overview colored by segment                                     #
#                                                                             #
###############################################################################

# The segments are identified by the legend (blk_overview_segments.png)

let fig = Figure(size=(1700, 880))
    for (iv, (az, el)) in enumerate(VIEWS)
        ax = newax(fig, (1, iv); az=az, el=el, title="")
        S = Soup()
        chamber!(S; colf=s -> SEGCOL["C"])
        for nm in segnames[2:end]
            name, ar = segcells(nm)
            tube!(S, name, ar, k -> SEGCOL[nm])
        end
        draw!(ax, S)
        for name in (:L, :R), a in vcat([0], cutslices, [I])
            lines!(ax, slice_outline(name, a), color=:black, linewidth=3)
        end
    end
    Legend(fig[2, 1:2], [PolyElement(color=SEGCOL[n], strokecolor=:black, strokewidth=0.5) for n in segnames], [tex(n) for n in segnames],
           orientation=:horizontal, tellwidth=false, labelsize=20)
    save(joinpath(OUT, "blk_overview_segments.png"), fig, px_per_unit=1.5)
end

###############################################################################
#                                                                             #
#   Figure 2: Overview colored by exit and entrance                           #
#                                                                             #
###############################################################################

# Exit and entrance faces (blk_overview_exit_entry.png)

let fig = Figure(size=(1700, 930))
    for (iv, (az, el)) in enumerate(VIEWS)
        ax = newax(fig, (1, iv); az=az, el=el, title="")
        S = Soup()
        chamber!(S)
        for name in (:L, :R)
            tube!(S, name, 0:I-1, exitentry)
        end
        draw!(ax, S)
        chamber_edges!(ax; width=1.0, eye=eyevec(az, el))

        # The u-sides are drawn as thick lines, so that they are visible at
        # this scale

        for name in (:L, :R), b in (0, J)
            lines!(ax, uedge_line(name, 0:I-1, b), color=COL[:tube_u], linewidth=4)
        end
        for name in (:L, :R), a in cutslices
            lines!(ax, slice_outline(name, a), color=COL[:glued], linewidth=4)
        end
    end
    legend!(fig, (2, 1:2), [:tube_u, :cap, :F, :tube_s, :wall, :G, :glued]; nbanks=3)
    save(joinpath(OUT, "blk_overview_exit_entry.png"), fig, px_per_unit=1.5)
end

###############################################################################
#                                                                             #
#   Figure 3: The exit set and the entrance set                               #
#                                                                             #
###############################################################################

# Each set separately, with the rest of the block only outlined in gray
# (blk_exit_entry_sets.png)

let fig = Figure(size=(1700, 930))
    for (iv, (which, ttl)) in enumerate(((:exit, L"\text{exit set }\mathbf{B}^-"), (:entry, L"\text{entrance set }\mathbf{B}^+")))
        az, el = VIEWS[1]
        ax = newax(fig, (1, iv); az=az, el=el, title=ttl)
        isexit(k) = k in (:tube_u, :cap, :F, :Kp, :Km)
        isentry(k) = k in (:tube_s, :wall, :G, :W1, :W2)
        keepk(k) = which == :exit ? isexit(k) : isentry(k)
        S = Soup()
        chamber!(S; keep=keepk)
        for name in (:L, :R)
            tube!(S, name, 0:I-1, k -> COL[k]; keepk=keepk)
        end
        draw!(ax, S)

        # The outline of the block, and the u-sides as thick lines

        for name in (:L, :R), a in 0:160:I
            lines!(ax, slice_outline(name, a), color=(:gray45, 0.8), linewidth=0.8)
        end
        if which == :exit
            for name in (:L, :R), b in (0, J)
                lines!(ax, uedge_line(name, 0:I-1, b), color=COL[:tube_u], linewidth=5)
            end
        end
    end
    Legend(fig[2, 1:2], vcat([PolyElement(color=COL[k], strokecolor=:black, strokewidth=0.5) for k in (:tube_u, :cap, :F, :tube_s, :wall, :G)],
                             [LineElement(color=:gray45, linewidth=2)]),
           vcat([LAB[k] for k in (:tube_u, :cap, :F, :tube_s, :wall, :G)], [L"\text{outline of the block (every 160th slice)}"]),
           orientation=:horizontal, nbanks=3, tellwidth=false, labelsize=17)
    save(joinpath(OUT, "blk_exit_entry_sets.png"), fig, px_per_unit=1.5)
end

###############################################################################
#                                                                             #
#   Figure 4: Exploded segments                                               #
#                                                                             #
###############################################################################

# The segments moved apart, with the glued slices and connectors between
# partner slices (blk_exploded.png)

let fig = Figure(size=(1200, 800))

    # Offsets of the segments: Away from the chamber, with the ends near
    # the chamber pushed further away from it. The short end pieces L_4,
    # R_4 are pushed further out and up, so that they do not overlap
    # L_3, R_3, and C

    ctr = segcentroid("C")
    offs = Dict(nm => (nm == "C" ? SVector(0.0, 0.0, 0.0) : 0.45 * (segcentroid(nm) - ctr)) for nm in segnames)
    for nm in ("L1", "R1")
        offs[nm] += SVector(0.0, 0.0, -3.0)
    end
    for nm in ("L4", "R4")
        offs[nm] = 0.9 * (segcentroid(nm) - ctr) + SVector(0.0, 0.0, 5.0)
    end

    # A view in which both L_4 and R_4 are seen from the side (not along
    # the thin direction of the tubes)

    for (iv, (az, el)) in enumerate([(0.65pi, 0.2pi)])
        ax = newax(fig, (1, iv); az=az, el=el, title="", deco=false)
        S = Soup()
        chamber!(S; off=offs["C"])
        for nm in segnames[2:end]
            name, ar = segcells(nm)
            tube!(S, name, ar, exitentry; off=offs[nm], inslice=COL[:glued], outslice=COL[:glued])
        end
        draw!(ax, S)
        chamber_edges!(ax; off=offs["C"], width=1.0, eye=eyevec(az, el))

        # Outlines of the end slices and the u-sides of every segment

        for nm in segnames[2:end]
            name, ar = segcells(nm)
            for a in (first(ar), last(ar) + 1)
                lines!(ax, slice_outline(name, a; off=offs[nm]), color=:black, linewidth=2)
            end
        end
        for nm in segnames[2:end]
            name, ar = segcells(nm)
            for b in (0, J)
                lines!(ax, uedge_line(name, ar, b; off=offs[nm]), color=COL[:tube_u], linewidth=4)
            end
        end

        # Connectors between the corners of partner slices

        for name in (:L, :R)
            pre = name == :L ? "L" : "R"
            chain = vcat([("C", 0, "$(pre)1")], [("$(pre)$k", last(segs[k]) + 1, "$(pre)$(k+1)") for k in 1:3], [("$(pre)4", I, "C")])
            for (up, a, dn) in chain
                tb = tbof(name)
                for b in (0, J), c in (0, K)
                    x = X(tb, a, b, c)
                    lines!(ax, [P3(x + offs[up]), P3(x + offs[dn])], color=(:black, 0.6), linestyle=:dash, linewidth=1.5)
                end
            end
        end

        # Labels outside the pieces, joined by leader lines to a point of
        # the piece (the center of its middle slice)

        eye = eyevec(az, el)
        anch(nm) = nm == "C" ? ctr : begin
            nmx = segcells(nm)
            tb = tbof(nmx[1])
            am = (first(nmx[2]) + last(nmx[2]) + 1) ÷ 2
            mean(X(tb, am, b, cc) for b in (0, J) for cc in (0, K)) + offs[nm]
        end
        for nm in segnames
            c = anch(nm)
            d = nm == "C" ? c - (anch("R3") + anch("R4")) / 2 : c - ctr     # C: away from the pieces R_3, R_4 in front of it
            nm == "L4" && (d = normalize(d) + 1.2 * normalize(cross(SVector(0.0, 0.0, 1.0), eye)))   # L_4: to the right, off L_3
            leader!(ax, P3(c), P3(screenpush(c, d, eye, nm == "C" ? 8.0 : nm in ("L4", "R4", "R3") ? 6.5 : 5.0)), tex(nm); fontsize=30)
        end
    end
    legend!(fig, (2, 1), [:tube_u, :cap, :F, :tube_s, :wall, :G, :glued]; nbanks=3)
    rowgap!(fig.layout, 1, -120)    # the 3D axis cell is taller than the projected drawing; pull the legend up
    save(joinpath(OUT, "blk_exploded.png"), fig, px_per_unit=1.5)
end

###############################################################################
#                                                                             #
#   Figure 5: The individual pieces                                           #
#                                                                             #
###############################################################################

# The segments C, L_1, ..., L_4, each alone (blk_pieces.png)

let fig = Figure(size=(1800, 1150))
    pos = Dict("L1" => (1, 2), "L2" => (1, 3), "L3" => (2, 1), "L4" => (2, 2))

    # View along the mean s-direction (ribbon normal), tilted so that the
    # u-sides show

    function ribbon_view(nm)
        name, ar = segcells(nm)
        tb = tbof(name)
        es = normalize(sum(normalize(X(tb, a, 0, K) - X(tb, a, 0, 0)) + normalize(X(tb, a, J, K) - X(tb, a, J, 0)) for a in first(ar):last(ar)+1))
        el = asin(clamp(es[3], -1.0, 1.0))
        az = atan(es[2], es[1])
        return (az + 0.35, clamp(el + 0.25, -0.45pi, 0.45pi))
    end

    # The junction from above (arrival bands) and from below (departure
    # bands)

    gC = fig[1, 1] = GridLayout()
    Label(gC[0, 1:2], L"C", fontsize=22)
    for (ic, (az, el)) in enumerate(((0.15pi, 0.22pi), (1.15pi, -0.3pi)))
        ax = newax(gC, (1, ic); az=az, el=el, deco=false)
        S = Soup()
        chamber!(S; colf=s -> s in (:A, :MA) ? COL[:slice_in] : s in (:S, :MS) ? COL[:slice_out] : SUBCOL[s])
        draw!(ax, S)
        chamber_edges!(ax; eye=eyevec(az, el), strict=true)
        Label(gC[2, ic], ic == 1 ? L"\text{from above}" : L"\text{from below}", fontsize=17, tellwidth=false)
    end

    # The tube segments L_1, ..., L_4, with in-slice and out-slice

    for nm in ("L1", "L2", "L3", "L4")
        az, el = ribbon_view(nm)
        name, ar = segcells(nm)
        S = Soup()
        tube!(S, name, ar, exitentry; inslice=COL[:slice_in], outslice=COL[:slice_out])
        ttl = rich(rich(nm[1:1], font=:italic), subscript(nm[2:end]), "   (slabs $(first(ar))–$(last(ar)))")
        ax = newax(fig, pos[nm]; az=az, el=el, title=ttl, deco=false)
        draw!(ax, S)
        for b in (0, J)
            lines!(ax, uedge_line(name, ar, b), color=COL[:tube_u], linewidth=4)
        end
        for a in (first(ar), last(ar) + 1)
            lines!(ax, slice_outline(name, a), color=:black, linewidth=2)
        end

        # Labels "in" and "out" outside the segment, with leader lines

        tb = tbof(name)
        ext = maximum(norm(X(tb, a, b, 0) - segcentroid(nm)) for a in (first(ar), last(ar) + 1) for b in (0, J))
        for (a, t) in ((first(ar), L"\text{in}"), (last(ar) + 1, L"\text{out}"))
            c = mean(X(tb, a, b, cc) for b in (0, J) for cc in (0, K))
            leader!(ax, P3(c), P3(screenpush(c, c - segcentroid(nm), eyevec(az, el), 0.28 * ext)), t; fontsize=24)
        end
    end
    Legend(fig[2, 3], [PolyElement(color=COL[k], strokecolor=:black, strokewidth=0.5) for k in (:tube_u, :cap, :F, :slice_out, :tube_s, :wall, :G, :slice_in)],
           [LAB[k] for k in (:tube_u, :cap, :F, :slice_out, :tube_s, :wall, :G, :slice_in)], nbanks=1, tellwidth=false, tellheight=false,
           framevisible=true, labelsize=17, valign=:center)
    save(joinpath(OUT, "blk_pieces.png"), fig, px_per_unit=1.4)
end

###############################################################################
#                                                                             #
#   Figure 6: The junction with labels and tube stubs                         #
#                                                                             #
###############################################################################

# How the pieces connect at the junction (blk_chamber_labeled.png). The
# stubs are the first and the last 60 slabs of the tubes

stubL1 = 0:59
stubL4 = (I-60):(I-1)
function facelabelpos(s)
    ks = [k for ((k, v), t) in zip(ctri, csub) if t == s]
    return mean(P[i] for k in ks for i in k)
end
let fig = Figure(size=(1500, 1000))
    views = [((0.15pi, 0.25pi), L"\text{from above}"), ((1.15pi, -0.25pi), L"\text{from below}")]
    cpts = [P[i] for (k, v) in ctri for i in k]
    lo = minimum(reduce(hcat, cpts), dims=2) .- 2.6
    hi = maximum(reduce(hcat, cpts), dims=2) .+ 2.6
    for (iv, ((az, el), ttl)) in enumerate(views)
        ax = newax(fig, (1, iv); az=az, el=el, title=ttl, lim=(lo[1], hi[1], lo[2], hi[2], lo[3] - 0.5, hi[3] + 0.5))
        ax.titlegap = 30
        S = Soup()
        chamber!(S)
        lighten(c) = RGBAf(0.55 * c.r + 0.45, 0.55 * c.g + 0.45, 0.55 * c.b + 0.45, 1)

        # Only the s-sides of the stubs are drawn as faces. The u-sides
        # (thin strips, seen almost edge-on) are shown by thick magenta
        # lines

        for name in (:L, :R)
            tube!(S, name, stubL1, k -> lighten(COL[k]); keepk=k -> k != :tube_u)
            tube!(S, name, stubL4, k -> lighten(COL[k]); keepk=k -> k != :tube_u)
        end
        draw!(ax, S)
        chamber_edges!(ax; eye=eyevec(az, el))
        for name in (:L, :R)
            lines!(ax, slice_outline(name, 0), color=:black, linewidth=3)
            lines!(ax, slice_outline(name, I), color=:black, linewidth=3)
            for b in (0, J)
                lines!(ax, uedge_line(name, stubL1, b), color=COL[:tube_u], linewidth=3)
                lines!(ax, uedge_line(name, stubL4, b), color=COL[:tube_u], linewidth=3)
            end
        end

        # Labels of the junction faces. The bands are covered by the tube
        # stubs, and they are labelled by the stubs

        eye = eyevec(az, el)
        ctrC = mean(cpts)
        for s in (:G, :F, :W1, :W2, :Kp, :Km)
            push_ = s == :G ? SVector(0.0, 0.0, 1.0) : s == :F ? SVector(0.0, 0.0, -1.0) :
                s in (:W1, :W2) ? SVector((s == :W1 ? 1 : -1) * nS[1], (s == :W1 ? 1 : -1) * nS[2], 0.0) :
                SVector((s == :Kp ? 1 : -1) * dS[1], (s == :Kp ? 1 : -1) * dS[2], 0.0)
            dot(push_, eye) > 0 || continue          # faces on the far side are not labelled

            # Anchor: The centroid of the visible triangles of the face.
            # The label lies outside the junction, joined by a leader line

            vis = [mean(P[i] for i in k) for (it, ((k, v), t)) in enumerate(zip(ctri, csub)) if t == s && dot(ctri_n[it], eye) > 0]
            isempty(vis) && continue
            c = mean(vis)
            h = c - ctrC
            h = normalize(SVector(h[1], h[2], 0.0))
            d = s in (:G, :F) ? push_ + 0.6 * normalize(c - ctrC) : s in (:Kp, :Km) ? h + push_ + SVector(0.0, 0.0, -0.8) : c - ctrC + push_
            leader!(ax, P3(c), P3(screenpush(c, d, eye, s in (:G, :F) ? 2.4 : 3.2)), plab(s); fontsize=28)
        end

        # Labels of the stubs: Above for the stubs on top, below for those
        # at the bottom

        for (nm, name, a) in (("L1", :L, 45), ("R1", :R, 45), ("L4", :L, I - 45), ("R4", :R, I - 45))
            tb = tbof(name)
            c = mean(X(tb, a, b, cc) for b in (0, J) for cc in (0, K))
            d = normalize(c - ctrC) + SVector(0.0, 0.0, a < I / 2 ? -1.5 : 1.5)
            leader!(ax, P3(c), P3(screenpush(c, d, eye, 1.8)), tex(nm); fontsize=28, color=SEGCOL[nm])
        end
    end
    legend!(fig, (2, 1:2), [:tube_u, :cap, :F, :tube_s, :wall, :G, :glued]; nbanks=3)
    save(joinpath(OUT, "blk_chamber_labeled.png"), fig, px_per_unit=1.4)
end

###############################################################################
#                                                                             #
#   Figure 7: The exploded junction                                           #
#                                                                             #
###############################################################################

# The hexahedral structure of the junction (blk_chamber_exploded.png)

let fig = Figure(size=(1500, 860))

    # Offsets of the faces in space

    up = SVector(0.0, 0.0, 1.0)
    n3 = SVector(nS[1], nS[2], 0.0)
    d3 = SVector(dS[1], dS[2], 0.0)
    goff0 = Dict(:A => 4.5up - 1.4n3, :MA => 4.5up + 1.4n3, :G => 4.5up, :S => -4.0up + 1.6d3, :MS => -4.0up - 1.6d3, :F => -4.0up,
                :W1 => 5.5n3, :W2 => -5.5n3, :Kp => 6.5d3 - 1.0up, :Km => -6.5d3 - 1.0up)
    for (iv, (az, el)) in enumerate([(0.15pi, 0.25pi), (1.15pi, -0.25pi)])
        ax = newax(fig, (1, iv); az=az, el=el, title=iv == 1 ? L"\text{from above}" : L"\text{from below}", deco=false)

        # In addition to the offsets in space, every piece is moved
        # radially away from the center in the screen plane, so that no two
        # pieces overlap in this view

        eye_ = eyevec(az, el)
        ctrs = mean(P[i] for (k, v) in ctri for i in k)
        goff = Dict(t => o + (screenpush(ctrs, facelabelpos(t) + o - ctrs, eye_, t in (:A, :MA, :Kp, :Km) ? 4.5 : 3.0) - ctrs) for (t, o) in goff0)
        S = Soup()
        chamber!(S; groupoff=goff)
        draw!(ax, S)
        chamber_edges!(ax; groupoff=goff, eye=eyevec(az, el))

        # Labels outside the pieces, joined to them by leader lines

        eye = eyevec(az, el)
        ctr0 = mean(P[i] for (k, v) in ctri for i in k)
        for s in keys(RAW)
            c = facelabelpos(s) + goff[s]
            d = s == :A ? normalize(c - facelabelpos(:Km) - goff[:Km]) + up :       # away from the neighboring cap
                s == :MA ? normalize(c - facelabelpos(:Kp) - goff[:Kp]) + up :
                s == :G ? up + 0.5 * normalize(c - ctr0 - dot(c - ctr0, up) * up) :
                s in (:S, :MS, :F) ? -up + 0.5 * normalize(c - ctr0 - dot(c - ctr0, up) * up) : c - ctr0
            leader!(ax, P3(c), P3(screenpush(c, d, eye, s in (:F, :G) ? 2.2 : s in (:Kp, :Km, :W1, :W2) ? 3.0 : s in (:A, :MA) ? 2.6 : 2.0)), plab(s); fontsize=26)
        end
    end
    legend!(fig, (2, 1:2), [:cap, :F, :wall, :G, :glued]; nbanks=1)
    save(joinpath(OUT, "blk_chamber_exploded.png"), fig, px_per_unit=1.4)
end

###############################################################################
#                                                                             #
#   Figure 8: Horizontal sections of the junction                             #
#                                                                             #
###############################################################################

"""
    zsection(z0) -> Dict{Symbol,Vector{Point2f}}

Intersection of the junction boundary with the plane `z = z0`.

The result maps every junction face to its line segments in the plane,
given as consecutive pairs of points.
"""
function zsection(z0)
    segsout = Dict{Symbol,Vector{Point2f}}()
    for ((k, v), s) in zip(ctri, csub)
        a, b, c = P[k[1]], P[k[2]], P[k[3]]
        q = Point2f[]
        for (u, w) in ((a, b), (b, c), (c, a))
            (u[3] - z0) * (w[3] - z0) < 0 || continue
            t = (z0 - u[3]) / (w[3] - u[3])
            x = u + t * (w - u)
            push!(q, Point2f(x[1], x[2]))
        end
        length(q) == 2 && append!(get!(segsout, s, Point2f[]), q)
    end
    return segsout
end

# The sections at increasing heights (blk_cross_sections.png)

let fig = Figure(size=(1800, 1000))
    zs = [8.2, 8.6, 9.5, 11.0, 13.0, 15.0, 17.05, 17.3]
    for (i, z0) in enumerate(zs)
        ax = Axis(fig[fld1(i, 4), mod1(i, 4)], aspect=DataAspect(), title=latexstring(@sprintf("z = %.2f", z0)), xlabel=L"x", ylabel=L"y", titlesize=20)
        sec = zsection(z0)
        for (s, pts) in sec
            linesegments!(ax, pts, color=SUBCOL[s], linewidth=s in (:A, :MA, :S, :MS, :G, :F) ? 3 : 4)
        end

        # Labels next to the curves, on their outer side (away from the
        # center of the piece of the section)

        allc = sum(reduce(vcat, collect(values(sec)))) / sum(length, values(sec))
        for (s, pts) in sec
            c = sum(pts) / length(pts)
            mids = [(pts[2m-1] + pts[2m]) / 2 for m in 1:length(pts)÷2]
            q = mids[argmin([norm(x - c) for x in mids])]
            m = argmin([norm(x - c) for x in mids])
            t = pts[2m] - pts[2m-1]
            near = [x for x in reduce(vcat, collect(values(sec))) if norm(x - q) < 1.6]     # the piece containing q
            d = Point2f(-t[2], t[1])
            d = d / max(norm(d), 1e-9)                           # normal of the segment, pointing outwards
            dot(d, q - sum(near) / length(near)) < 0 && (d = -d)
            text!(ax, q, text=plab(s), fontsize=19, offset=(14 * d[1], 14 * d[2]),
                  align=(abs(d[1]) < 0.3 ? :center : d[1] > 0 ? :left : :right, abs(d[2]) < 0.3 ? :center : d[2] > 0 ? :bottom : :top))
        end

        # Each panel is zoomed to its section (different scales)

        allp = reduce(vcat, collect(values(sec)))
        xs = [p[1] for p in allp]
        ys = [p[2] for p in allp]
        cx, cy = (minimum(xs) + maximum(xs)) / 2, (minimum(ys) + maximum(ys)) / 2
        h = 1.12 * max(maximum(xs) - minimum(xs), maximum(ys) - minimum(ys)) / 2 + 0.25
        limits!(ax, cx - h, cx + h, cy - h, cy + h)
    end
    Legend(fig[3, 1:4], [PolyElement(color=COL[k]) for k in (:cap, :F, :wall, :G, :glued)],
           [LAB[k] for k in (:cap, :F, :wall, :G, :glued)], orientation=:horizontal, nbanks=1, tellwidth=false, labelsize=17)
    save(joinpath(OUT, "blk_cross_sections.png"), fig, px_per_unit=1.4)
end

###############################################################################
#                                                                             #
#   Figure 9: Schematic of the junction                                       #
#                                                                             #
###############################################################################

# The combinatorics of the junction faces and gluings, unfolded like the
# net of a box (blk_chamber_schematic.png)

let fig = Figure(size=(1700, 520))
    ax = Axis(fig[1, 1], aspect=DataAspect())
    hidedecorations!(ax)
    hidespines!(ax)
    function box!(x0, y0, w, h, col; txt="", fs=22, tc=:black)
        poly!(ax, Rect2f(x0, y0, w, h), color=col, strokecolor=:black, strokewidth=1.5)
        isempty(txt) || text!(ax, Point2f(x0 + w / 2, y0 + h / 2), text=txt, align=(:center, :center), fontsize=fs, color=tc)
    end

    # Top: A_L | G_t | A_R stacked across the long edges, with the walls
    # and caps folded out around them

    box!(0, 2.0, 6, 1.0, COL[:glued]; txt=L"A_L = L_4\cap C")
    box!(0, 1.2, 6, 0.8, COL[:G]; txt=L"G_t\ \text{(entrance)}", tc=:white)
    box!(0, 0.2, 6, 1.0, COL[:glued]; txt=L"A_R = R_4\cap C")
    box!(0, 3.0, 6, 0.7, COL[:wall]; txt=L"W_2\ \text{(entrance)}", fs=20, tc=:white)
    box!(0, -0.5, 6, 0.7, COL[:wall]; txt=L"W_1\ \text{(entrance)}", fs=20, tc=:white)
    for (x, y, t) in ((0.15, 2.5, L"j=0"), (5.85, 2.5, L"j=8"), (0.15, 0.7, L"j=8"), (5.85, 0.7, L"j=0"))
        text!(ax, Point2f(x, y), text=t, align=(x < 3 ? :left : :right, :center), fontsize=17)
    end
    box!(-1.0, 0.2, 1.0, 2.8, COL[:cap]; txt=L"\Xi_-", fs=24, tc=:white)
    box!(6, 0.2, 1.0, 2.8, COL[:cap]; txt=L"\Xi_+", fs=24, tc=:white)
    text!(ax, Point2f(3, 4.1), text=L"\text{top face (entrance side), seen from above}", align=(:center, :center), fontsize=21)

    # Bottom: D_R | G_b | D_L in a row along u, with the walls and caps

    box!(9, 0.9, 3.4, 1.4, COL[:glued]; txt=L"D_R = C\cap R_1")
    box!(12.4, 0.9, 0.8, 1.4, COL[:F]; txt=L"G_b")
    box!(13.2, 0.9, 3.4, 1.4, COL[:glued]; txt=L"D_L = C\cap L_1")
    box!(9, 2.3, 7.6, 0.7, COL[:wall]; txt=L"W_1", fs=20, tc=:white)
    box!(9, 0.2, 7.6, 0.7, COL[:wall]; txt=L"W_2", fs=20, tc=:white)
    box!(8.0, 0.9, 1.0, 1.4, COL[:cap]; txt=L"\Xi_-", fs=24, tc=:white)
    box!(16.6, 0.9, 1.0, 1.4, COL[:cap]; txt=L"\Xi_+", fs=24, tc=:white)
    for (x, y, t, al) in ((9.1, 1.1, L"j=8", :left), (12.3, 1.1, L"j=0", :right), (13.3, 1.1, L"j=0", :left), (16.5, 1.1, L"j=8", :right))
        text!(ax, Point2f(x, y), text=t, align=(al, :center), fontsize=17)
    end
    text!(ax, Point2f(12.8, 4.1), text=L"\text{bottom face (exit side), seen from below}", align=(:center, :center), fontsize=21)
    limits!(ax, -1.5, 18.5, -0.8, 4.5)
    save(joinpath(OUT, "blk_chamber_schematic.png"), fig, px_per_unit=1.4)
end

###############################################################################
#                                                                             #
#   Figure 10: The discretization of the tubes                                #
#                                                                             #
###############################################################################

# One slice, and a stretch of slabs (blk_tube_detail.png). The canvas is
# small, so that the labels stay readable at text width

let fig = Figure(size=(1150, 520))

    #
    # Left: The slice Pi_1600 in local coordinates (u along the label
    # direction, s stretched by the factor sc)
    #

    tb = B.tubeL
    a = 1600
    o = X(tb, a, 0, 0)
    eu = normalize(X(tb, a, J, 0) - o)
    es0 = X(tb, a, 0, K) - o
    es = normalize(es0 - dot(es0, eu) * eu)
    sc = 3.0      # stretch of the stable direction (the true thickness is 0.4, the width about 3.5)
    loc(x) = Point2f(dot(x - o, eu), sc * dot(x - o, es))
    ax = Axis(fig[1, 1], xlabel=L"u\ \text{(label direction)}", ylabel=L"s\ \text{(stretched by the factor 3)}", titlesize=20,
              title=latexstring("\\text{slice }\\Pi_{$a}"), aspect=DataAspect())
    hideydecorations!(ax, label=false)

    # The two triangles of every strip b of the slice (as in the prisms)

    for b in 0:J-1
        for tri in ((X(tb, a, b, 0), X(tb, a, b+1, 0), X(tb, a, b+1, 1)), (X(tb, a, b, 0), X(tb, a, b+1, 1), X(tb, a, b, 1)))
            poly!(ax, [loc(x) for x in tri], color=(:gray80, 0.6), strokecolor=:black, strokewidth=1)
        end
    end

    # The u-edges, the s-edges, the vertices, and their labels

    lines!(ax, [loc(X(tb, a, 0, 0)), loc(X(tb, a, 0, K))], color=COL[:tube_u], linewidth=7)
    lines!(ax, [loc(X(tb, a, J, 0)), loc(X(tb, a, J, K))], color=COL[:tube_u], linewidth=7)
    lines!(ax, [loc(X(tb, a, b, 0)) for b in 0:J], color=COL[:tube_s], linewidth=5)
    lines!(ax, [loc(X(tb, a, b, K)) for b in 0:J], color=COL[:tube_s], linewidth=5)
    scatter!(ax, [loc(X(tb, a, b, c)) for b in 0:J for c in 0:K], color=:black, markersize=9)
    for b in 0:J
        text!(ax, loc(X(tb, a, b, 0)), text=(b == 0 ? L"j=0" : latexstring("$b")), align=(b == 0 ? (:right, :top) : (:center, :top)), offset=(b == 0 ? 6 : 0, -8), fontsize=19)
    end
    text!(ax, loc((X(tb, a, 0, 0) + X(tb, a, 0, K)) / 2), text=L"\partial^0\Pi", align=(:right, :center), offset=(-10, 0), fontsize=20, color=COL[:tube_u])
    text!(ax, loc((X(tb, a, J, 0) + X(tb, a, J, K)) / 2), text=L"\partial^J\Pi", align=(:left, :center), offset=(10, 0), fontsize=20, color=COL[:tube_u])
    lab!(ax, loc((X(tb, a, 4, K) + X(tb, a, 5, K)) / 2), rich(rich("s", font=:italic), "-edge  ", rich("ν", font=:italic), " = 1"); align=(:center, :bottom), offset=(0, 12), fontsize=19, color=COL[:wall])
    lab!(ax, loc((X(tb, a, 4, 0) + X(tb, a, 5, 0)) / 2), rich(rich("s", font=:italic), "-edge  ", rich("ν", font=:italic), " = 0"); align=(:center, :top), offset=(0, -36), fontsize=19, color=COL[:wall])
    ylims!(ax, -0.62, maximum(loc(X(tb, a, b, K))[2] for b in 0:J) + 0.3)
    xl = dot(X(tb, a, J, 0) - o, eu)
    xlims!(ax, -0.7, xl + 0.7)

    #
    # Right: A stretch of 200 slabs (every 20th slice outlined), with the
    # flow direction
    #

    ar = 1500:1699
    es_m = normalize(sum(normalize(X(tb, aa, 0, K) - X(tb, aa, 0, 0)) for aa in ar))
    az3 = atan(es_m[2], es_m[1]) + 0.5
    el3 = asin(clamp(es_m[3], -1, 1)) + 0.35
    ax3 = Axis3(fig[1, 2], azimuth=az3, elevation=el3, aspect=:data, perspectiveness=0.0, viewmode=:fitzoom,
                title="slabs 1500–1699", titlesize=20)

    # The end slices of the displayed stretch are drawn gray, since they
    # are not glued slices (the tube is cut elsewhere)

    S = Soup()
    tube!(S, :L, ar, exitentry; inslice=RGBAf(0.8, 0.8, 0.8, 1), outslice=RGBAf(0.8, 0.8, 0.8, 1))
    draw!(ax3, S)
    hidedecorations!(ax3)
    hidespines!(ax3)
    for aa in first(ar):20:last(ar)+1
        lines!(ax3, slice_outline(:L, aa), color=:black, linewidth=0.8)
    end
    for b in (0, J)
        lines!(ax3, uedge_line(:L, ar, b), color=COL[:tube_u], linewidth=5)
    end

    # The flow arrow, offset from the tube in the stable direction

    am = first(ar) + 100
    c0 = mean(X(tb, am, b, c) for b in (0, J) for c in (0, K))
    c1 = mean(X(tb, am + 40, b, c) for b in (0, J) for c in (0, K))
    nrm_ = normalize(es_m)
    p0 = c0 + 0.9 * nrm_
    v = c1 - c0
    arrows3d!(ax3, [P3(p0)], [Vec3f(v...)], color=:black, shaftradius=0.02, tipradius=0.06, tiplength=0.15)
    lab!(ax3, P3(p0 + v / 2), L"\text{flow}"; fontsize=22, align=(:left, :center), offset=(18, 0))
    colsize!(fig.layout, 1, Relative(0.5))
    legend!(fig, (2, 1:2), [:tube_u, :tube_s]; nbanks=1)
    save(joinpath(OUT, "blk_tube_detail.png"), fig, px_per_unit=1.4)
end

###############################################################################
#                                                                             #
#   Figure 11: The bottom of the junction                                     #
#                                                                             #
###############################################################################

# How the two departure bands leave the junction, and the gap G_b between
# them (blk_bottom.png). W^s(0) and the trajectories are computed
# numerically for illustration only, they are not used in the proof.
# Here lorf is the Lorenz field, rk4 an RK4 step, traj a trajectory, and
# branch the sign of x when the trajectory leaves |x| <= 3, i.e., the
# branch of W^u(0) that it follows

lorf(x) = SVector(10 * (x[2] - x[1]), x[1] * (18 - x[3]) - x[2], x[1] * x[2] - 8 / 3 * x[3])
function rk4(x, h)
    k1 = lorf(x)
    k2 = lorf(x + h / 2 * k1)
    k3 = lorf(x + h / 2 * k2)
    k4 = lorf(x + h * k3)
    return x + h / 6 * (k1 + 2k2 + 2k3 + k4)
end
function traj(x, T; h=2e-4)
    pts = [x]
    for _ in 1:round(Int, abs(T) / h)
        x = rk4(x, sign(T) * h)
        push!(pts, x)
    end
    return pts
end
function branch(x)
    for _ in 1:40000
        x = rk4(x, 2e-4)
        abs(x[1]) > 3 && return sign(x[1])
    end
    return 0.0
end
let

    # The bottom row, its height z0, and the inner u-edges (j = 0) of the
    # two bands. Here el is the direction of the u-edges, and ep the
    # direction perpendicular to them, pointing towards D_L

    bot = [i for (i, t) in enumerate(csub) if t in (:S, :MS, :F)]
    z0 = minimum(P[v][3] for i in bot for v in ctri[i][1])
    iL = [P[B.tubeL[1, 1, c]] for c in 1:2]
    iR = [P[B.tubeR[1, 1, c]] for c in 1:2]      # inner u-edges (j = 0)
    el = normalize(SVector(iL[2][1] - iL[1][1], iL[2][2] - iL[1][2]))
    ep = SVector(-el[2], el[1])
    ep = dot(ep, SVector(P[B.tubeL[1, J+1, 1]][1], P[B.tubeL[1, J+1, 1]][2])) > 0 ? ep : -ep      # e_perp points towards D_L
    tof(x) = dot(SVector(x[1], x[2]), ep)
    gapw = tof(iL[1]) - tof(iR[1])
    gapw2 = tof(iL[2]) - tof(iR[2])

    # W^s(0) in the plane z = z0 near G_b: Bisection on the branch of
    # W^u(0) that the trajectory follows

    wspts = SVector{3,Float64}[]
    for sv in range(-0.3, 0.3, length=7)
        a_, b_ = -0.2, 0.2
        pt(t) = SVector((sv * el + t * ep)..., z0)
        sa = branch(pt(a_))
        for _ in 1:30
            m = (a_ + b_) / 2
            branch(pt(m)) == sa ? (a_ = m) : (b_ = m)
        end
        push!(wspts, pt((a_ + b_) / 2))
    end
    @printf("bottom: z0 = %.4f, gap between the inner u-edges %.4f / %.4f, |W^s offset from the center line| <= %.1e\n",
            z0, gapw, gapw2, maximum(abs(tof(w)) for w in wspts))
    fig = Figure(size=(1800, 1250))

    #
    # (a) 3D close-up, seen along the u-edges and slightly from below: The
    #     valley D_R | G_b | D_L and the tube stubs
    #

    az, elv = atan(el[2], el[1]) + 0.25, -0.12pi
    ax = newax(fig, (1, 1); az=az, el=elv, title="(a) bottom of the junction and the first slabs of the tubes", deco=false)
    S = Soup()
    lowc(s_) = s_ in (:S, :MS, :F) || s_ in (:W1, :W2, :Kp, :Km)
    zcut = 10.0

    # The part of the junction below z = zcut (triangles clipped at zcut)

    for ((k, v), s_) in zip(ctri, csub)
        lowc(s_) || continue
        tv = [P[i] for i in k]
        poly = SVector{3,Float64}[]
        for m in 1:3
            u, w = tv[m], tv[mod1(m + 1, 3)]
            u[3] <= zcut && push!(poly, u)
            (u[3] - zcut) * (w[3] - zcut) < 0 && push!(poly, u + (zcut - u[3]) / (w[3] - u[3]) * (w - u))
        end
        for m in 2:length(poly)-1
            tri!(S, poly[1], poly[m], poly[m+1], SUBCOL[s_])
        end
    end

    # The first slabs of the tubes, the slices 0, the u-sides, and W^s(0)

    lighten(c) = RGBAf(0.55 * c.r + 0.45, 0.55 * c.g + 0.45, 0.55 * c.b + 0.45, 1)
    for name in (:L, :R)
        tube!(S, name, 0:120, k -> lighten(COL[k]))
    end
    draw!(ax, S)
    for name in (:L, :R)
        lines!(ax, slice_outline(name, 0), color=:black, linewidth=2.5)
        for b in (0, J)
            lines!(ax, uedge_line(name, 0:120, b), color=COL[:tube_u], linewidth=3)
        end
    end
    lines!(ax, [P3(w) for w in wspts], color=:black, linestyle=:dash, linewidth=2.5)

    # Trajectories through the bottom face: The center of D_L, two points
    # of G_b on either side of W^s(0), and the center of D_R

    cD(tb) = sum(P[tb[1, b+1, c+1]] for b in (3, 4, 5) for c in (0, 1)) / 6
    starts = [(cD(B.tubeL), SEGCOL["L1"]), (SVector((0.4gapw * ep)..., z0), rgb(0.85, 0.1, 0.1)),
              (SVector((-0.4gapw * ep)..., z0), rgb(0.85, 0.1, 0.1)), (cD(B.tubeR), SEGCOL["R1"])]
    for (x, col) in starts
        bw = traj(x, -0.04)
        fw = traj(x, 0.09)
        lines!(ax, [P3(q) for q in vcat(reverse(bw), fw)], color=col, linewidth=3)
        scatter!(ax, [P3(x)], color=col, markersize=12)
        arrows3d!(ax, [P3(fw[end-40])], [Vec3f((fw[end] - fw[end-40])...)], color=col, shaftradius=0.0, tipradius=0.08, tiplength=0.25)
    end

    # Labels outside the colored faces, joined to their objects by leader
    # lines

    eyea = eyevec(az, elv)
    ep3 = SVector(ep[1], ep[2], 0.0)
    up3 = SVector(0.0, 0.0, 1.0)
    leader!(ax, P3(cD(B.tubeL)), P3(screenpush(cD(B.tubeL), ep3 + 1.2up3, eyea, 1.3)), L"D_L"; fontsize=28)
    leader!(ax, P3(cD(B.tubeR)), P3(screenpush(cD(B.tubeR), -ep3 + 1.2up3, eyea, 1.3)), L"D_R"; fontsize=28)
    leader!(ax, P3(SVector(0.0, 0.0, z0)), P3(screenpush(SVector(0.0, 0.0, z0), -up3 + 0.25ep3, eyea, 1.9)), L"G_b"; fontsize=28)
    for (nm, tb, sg) in (("L1", B.tubeL, 1), ("R1", B.tubeR, -1))
        c = mean(X(tb, 60, b, cc) for b in (0, J) for cc in (0, K))
        leader!(ax, P3(c), P3(screenpush(c, sg * ep3 - 0.6up3, eyea, 1.6)), tex(nm); fontsize=28, color=SEGCOL[nm])
    end

    #
    # (b) Horizontal section of the first slabs of the two tubes below the
    #     junction: The slit between them
    #

    zc = [z0 - 0.4]
    axd = Axis(fig[1, 2], aspect=DataAspect(), title=latexstring(@sprintf("\\text{(b) section of }L_1\\text{ and }R_1\\text{ at } z=%.2f\\text{ (central part)}", zc[1])),
               xlabel=L"x", ylabel=L"y", titlesize=20)
    for (ic, zz) in enumerate(zc), name in (:L, :R)
        tb = tbof(name)
        for a in 0:400, (kind, faces) in ((:tube_u, [(b, :u) for b in (0, J)]), (:tube_s, [(b, :s) for b in 0:J-1]))
            for (b, typ) in faces, c in (typ == :u ? (0,) : (0, K))
                q = typ == :u ? (X(tb, a, b, 0), X(tb, a+1, b, 0), X(tb, a+1, b, K), X(tb, a, b, K)) :
                                (X(tb, a, b, c), X(tb, a+1, b, c), X(tb, a+1, b+1, c), X(tb, a, b+1, c))
                for tr in ((q[1], q[2], q[3]), (q[1], q[3], q[4]))
                    pts2 = Point2f[]
                    for (u, w) in ((tr[1], tr[2]), (tr[2], tr[3]), (tr[3], tr[1]))
                        (u[3] - zz) * (w[3] - zz) < 0 || continue
                        t = (zz - u[3]) / (w[3] - u[3])
                        x = u + t * (w - u)
                        push!(pts2, Point2f(x[1], x[2]))
                    end
                    length(pts2) == 2 && linesegments!(axd, pts2, color=COL[kind], linewidth=kind == :tube_u ? 4 : 2.5)
                end
            end
        end
    end
    scatter!(axd, [Point2f(0, 0)], color=:black, marker=:xcross, markersize=14)
    limits!(axd, -0.7, 0.7, -0.55, 0.55)
    lab!(axd, Point2f(0.42, 0.12), L"L_1"; fontsize=26, color=SEGCOL["L1"])
    lab!(axd, Point2f(-0.42, -0.12), L"R_1"; fontsize=26, color=SEGCOL["R1"])
    lab!(axd, Point2f(-0.42, 0.36), "slit outside the block"; fontsize=19, align=(:center, :bottom))
    arrows2d!(axd, [Point2f(-0.40, 0.35)], [Vec2f(0.37, -0.33)], color=:black, shaftwidth=1.5, tipwidth=9, tiplength=10)

    #
    # (c) The bottom row seen from above, projected to the (x,y)-plane
    #

    # A panel with the bottom row, its boundary colored by the adjacent
    # face, W^s(0), and the z-axis

    function rowpanel(pos, ttl, lim)
        ax2 = Axis(fig[pos...], aspect=DataAspect(), title=ttl, xlabel=L"x", ylabel=L"y", titlesize=20)
        for i in bot
            k = ctri[i][1]
            poly!(ax2, [Point2f(P[v][1], P[v][2]) for v in k], color=SUBCOL[csub[i]], strokewidth=0)
        end
        for (e, ts) in edgetags                  # boundary of the bottom row, colored by the adjacent face
            any(in((:S, :MS, :F)), ts) || continue
            other = [t for t in ts if !(t in (:S, :MS, :F))]
            col = isempty(other) ? nothing : other[1] in (:W1, :W2) ? COL[:wall] : other[1] in (:Kp, :Km) ? COL[:cap] : nothing
            if col === nothing && :F in ts && any(in((:S, :MS)), ts)
                col = COL[:tube_u]
            end
            col === nothing && continue
            lines!(ax2, [Point2f(P[e[1]][1], P[e[1]][2]), Point2f(P[e[2]][1], P[e[2]][2])], color=col, linewidth=col == COL[:tube_u] ? 5 : 4)
        end
        lines!(ax2, [Point2f(w[1], w[2]) for w in wspts], color=:black, linestyle=:dash, linewidth=2)
        scatter!(ax2, [Point2f(0, 0)], color=:black, marker=:xcross, markersize=14)
        limits!(ax2, lim...)
        return ax2
    end
    axb = rowpanel((2, 1), "(c) bottom row, seen from above", (-2.2, 2.2, -2.7, 2.7))
    for i in bot
        k = ctri[i][1]
        scatter!(axb, [Point2f(P[v][1], P[v][2]) for v in k], color=:black, markersize=4)
    end
    lab!(axb, Point2f(0.9, 1.25), L"D_L"; fontsize=24)
    lab!(axb, Point2f(-0.9, -1.25), L"D_R"; fontsize=24)
    poly!(axb, Rect2f(-0.32, -0.32, 0.64, 0.64), color=:transparent, strokecolor=:black, strokewidth=1.2, linestyle=:dot)
    lab!(axb, Point2f(0.36, -0.4), "(d)"; fontsize=20, align=(:left, :center))

    #
    # (d) Zoom on G_b
    #

    axc = rowpanel((2, 2), rich("(d) zoom: the gap ", rich("G", font=:italic), subscript("b", font=:italic), " between the two bands"), (-0.32, 0.32, -0.32, 0.32))
    gbv = unique(reduce(vcat, [ctri[i][1] for i in bot if csub[i] == :F]))
    scatter!(axc, [Point2f(P[v][1], P[v][2]) for v in gbv], color=:black, markersize=8)
    lab!(axc, Point2f(0.17, 0.2), L"D_L"; fontsize=24)
    lab!(axc, Point2f(-0.17, -0.2), L"D_R"; fontsize=24)
    lab!(axc, Point2f(-0.27, 0.22), L"G_b"; fontsize=24)
    arrows2d!(axc, [Point2f(-0.22, 0.20)], [Vec2f(0.18, -0.17)], color=:black, shaftwidth=1.5, tipwidth=9, tiplength=10)
    mL = (iL[1] + iL[2]) / 2
    mR = (iR[1] + iR[2]) / 2
    lab!(axc, Point2f(mL[1] + 0.07ep[1] + 0.06el[1], mL[2] + 0.07ep[2] + 0.06el[2]), L"\partial^0 D_L"; fontsize=21, color=COL[:tube_u], align=(:center, :center))
    lab!(axc, Point2f(mR[1] - 0.07ep[1] - 0.06el[1], mR[2] - 0.07ep[2] - 0.06el[2]), L"\partial^0 D_R"; fontsize=21, color=COL[:tube_u], align=(:center, :center))
    lab!(axc, Point2f(0.30, -0.28), latexstring(@sprintf("\\text{width of } G_b:\\ %.3f", (gapw + gapw2) / 2)); fontsize=19, align=(:right, :bottom))

    # The legend and the layout

    Legend(fig[3, 1:2], [PolyElement(color=COL[:glued], strokecolor=:black, strokewidth=0.5), PolyElement(color=COL[:F], strokecolor=:black, strokewidth=0.5),
                         LineElement(color=COL[:tube_u], linewidth=5), LineElement(color=COL[:wall], linewidth=4), LineElement(color=COL[:cap], linewidth=4),
                         LineElement(color=:black, linestyle=:dash, linewidth=2), MarkerElement(color=:black, marker=:xcross, markersize=14),
                         LineElement(color=[rgb(0.85, 0.1, 0.1), SEGCOL["L1"]], linewidth=3)],
           [L"\text{departure bands } D_L, D_R", L"\text{gap } G_b\text{ (exit face of } C\text{ and of }\mathbf{B})", rich("inner ", rich("u", font=:italic), "-edges of the two bands"),
            L"\text{edge with a wall (entrance)}", L"\text{edge with a cap (exit)}", L"W^s(0)\cap\{z=z_0\}\text{ (numerical)}", rich(rich("z", font=:italic), "-axis (contained in ", rich("W", font=:italic), superscript("s"), "(0))"),
            rich("trajectories through ", rich("G", font=:italic), subscript("b", font=:italic), " (red), ", rich("D", font=:italic), subscript("L", font=:italic), ", ", rich("D", font=:italic), subscript("R", font=:italic))],
           orientation=:horizontal, nbanks=2, tellwidth=false, labelsize=17)
    rowsize!(fig.layout, 1, Relative(0.47))

    # Widths of the slit between the inner u-sides of L_1 and R_1 (the
    # distance of the inner u-edges of slice a)

    for a in (0, 50, 100, 200, 400)
        @printf("slice %4d: z = %.3f, distance between the inner u-edges of L_1 and R_1: %.4f (nu=0), %.4f (nu=1)\n", a,
                X(B.tubeL, a, 0, 0)[3], norm(X(B.tubeL, a, 0, 0) - X(B.tubeR, a, 0, 1)), norm(X(B.tubeL, a, 0, 1) - X(B.tubeR, a, 0, 0)))
    end
    save(joinpath(OUT, "blk_bottom.png"), fig, px_per_unit=1.4)
end
println("block figures written to ", OUT)

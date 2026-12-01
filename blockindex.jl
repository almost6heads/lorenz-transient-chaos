#
# blockindex.jl
#
# Homology Conley index of the Lorenz block (Remark 5.8 of the paper).
# This computation is not part of the proof.
#
# For the whole block B, and for the loop blocks B_s of the words
# s = L, LR, LLR (the p-sheet covers in the proof of Theorem 4.4), this
# script computes the integral homology of the block, of its exit set
# B^-, of its entrance set B^+, and of the pair (B, B^-), i.e., the
# homology Conley index of the invariant part.
#
#   * Exit and entrance faces: The exact sign of the flux on every
#     boundary face is determined with ExactTransversality.face_sign,
#     as in validate.jl. Every face has to be strictly transversal.
#     Then B^- (B^+) is the union of the closed exit (entrance) faces.
#   * Homology: The cells are triangulated. Every prism is split into
#     three tetrahedra, and every quadrilateral face is cut along the
#     diagonal through its smallest vertex id, which makes the
#     triangulation consistent. The simplicial chain complex is reduced
#     over the integers by elementary collapses and coreductions,
#     followed by a Smith normal form of the small remaining complex.
#     The result is exact, including torsion.
#
# Usage (from the top folder of this repository):
#
#     julia --project=. -t 4 --heap-size-hint=6G blockindex.jl [blockfile] [words]
#
# This takes about 70 seconds with 4 threads and needs about 6.5 GB of
# memory. The report is written to data/blockindex_report.txt.
#

using Printf, StaticArrays, LinearAlgebra
include(joinpath(@__DIR__, "src", "ExactTransversality.jl"))
include(joinpath(@__DIR__, "src", "LorenzBlock.jl"))
using .ExactTransversality, .LorenzBlock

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

###############################################################################
#                                                                             #
#   Exact face types                                                          #
#                                                                             #
###############################################################################

"""
    face_types(B) -> (T, nfaces, nuncertified)

Exact exit and entrance types of all faces needed for the index.

The returned dictionary `T` maps the sorted vertex ids of a triangle to
`+1` (exit), `-1` (entrance), or `0` (not certified). It contains every
boundary face of `B`, and the faces of the chamber `C` on the bands
`D_L`, `D_R`, `A_L`, `A_R` (with the orientation of `C`), which become
boundary faces of a loop block `B_s` when a tube is missing. The tube
faces are the same in `B` and in every `B_s`. A bilinear face is entered
with all four 3-subsets of its vertices, so that both triangles of
either diagonal find it.
"""
function face_types(B)
    #
    # Exact face types of the block and of the bands of the chamber
    #

    # Boundary faces of B, and the faces of C which are not among them

    X = [exactify(x) for x in B.X]
    bp = boundary_patches(B.cells, X)
    seen = Set(sort(P.v) for P in bp)
    for P in boundary_patches([B.cells[i] for i in eachindex(B.cells) if B.tags[i] == :C], X)
        sort(P.v) in seen || push!(bp, P)
    end

    # Exact face signs

    sg = zeros(Int, length(bp))
    Threads.@threads for k in eachindex(bp)
        sg[k] = face_sign(bp[k], X, lorenz_exact)
    end

    # Enter every face with its triangles

    T = Dict{NTuple{3,Int},Int}()
    for (P, s) in zip(bp, sg)
        v = P.v
        subs = P.kind == :tri ? [v] : [v[[1, 2, 3]], v[[1, 2, 4]], v[[1, 3, 4]], v[[2, 3, 4]]]
        for t in subs
            T[Tuple(sort(t))] = s
        end
    end
    return T, length(bp), count(==(0), sg)
end

###############################################################################
#                                                                             #
#   Triangulation and simplicial chain complex                                #
#                                                                             #
###############################################################################

"""
    cell_tets(kind, v) -> Vector{NTuple{4,Int32}}

Tetrahedra (sorted vertex ids) of a cell.

A tetrahedron is returned unchanged. A prism `(A1,A2,A3,B1,B2,B3)` is
split into three tetrahedra such that every quadrilateral face is cut
along the diagonal through its smallest vertex id. This makes the
triangulation of the complex consistent.
"""
function cell_tets(kind, v)
    #
    # Triangulate a cell
    #

    kind == :tet && return [Tuple(sort(collect(Int32, v)))]

    # Relabel the prism so that its smallest vertex is a1

    A = [v[1], v[2], v[3]]
    Bv = [v[4], v[5], v[6]]
    m = argmin(collect(v))
    if m > 3
        A, Bv = Bv, A
        m -= 3
    end                                                         # the smallest vertex is A[m]
    a1, a2, a3 = A[m], A[mod1(m + 1, 3)], A[mod1(m + 2, 3)]
    b1, b2, b3 = Bv[m], Bv[mod1(m + 1, 3)], Bv[mod1(m + 2, 3)]

    # The tetrahedron (a1, b1, b2, b3) uses the diagonals a1-b2 and a1-b3
    # of the two quadrilaterals at a1. The remaining pyramid over the
    # quadrilateral (a2, a3, b3, b2) is cut along a2-b3 or a3-b2

    tets = [[a1, b1, b2, b3]]                                   # diagonals a1-b2 and a1-b3 of the two quads at a1
    if min(a2, b3) < min(a3, b2)                                # quad (a2, a3, b3, b2): diagonal a2-b3 or a3-b2
        append!(tets, [[a1, a2, a3, b3], [a1, a2, b3, b2]])
    else
        append!(tets, [[a1, a2, a3, b2], [a1, a3, b3, b2]])
    end
    return [Tuple(sort(Int32.(t))) for t in tets]
end

"""
    SComplex

Simplicial complex of a list of tetrahedra.

The cells are numbered by dimension: First the vertices, then the edges,
the triangles, and the tetrahedra. The struct has the following fields:
* `dim::Vector{Int8}`: The dimension of every cell.
* `bd::Vector{Vector{Int32}}`: The faces of every cell. The face opposite
  to the `i`-th vertex has the coefficient `(-1)^(i-1)` in the boundary.
* `cbd::Vector{Vector{Int32}}`: The cofaces of every cell.
* `tri::Dict{NTuple{3,Int32},Int32}`: The cell index of every triangle,
  given by its sorted vertex ids.
"""
struct SComplex
    dim::Vector{Int8}
    bd::Vector{Vector{Int32}}
    cbd::Vector{Vector{Int32}}
    tri::Dict{NTuple{3,Int32},Int32}
end

"""
    scomplex(tets, nv) -> SComplex

Create the simplicial complex of the tetrahedra `tets` on `nv` vertices.

The tetrahedra have to be given by sorted vertex ids.
"""
function scomplex(tets, nv)
    #
    # Simplicial complex of a list of tetrahedra
    #

    # Number the triangles and edges

    E = Dict{NTuple{2,Int32},Int32}()
    F = Dict{NTuple{3,Int32},Int32}()
    for t in tets, (i, j, k) in ((2, 3, 4), (1, 3, 4), (1, 2, 4), (1, 2, 3))
        get!(F, (t[i], t[j], t[k]), length(F) + 1)
    end
    for f in keys(F), (i, j) in ((2, 3), (1, 3), (1, 2))
        get!(E, (f[i], f[j]), length(E) + 1)
    end

    # Cell indices are offset by dimension: vertices, edges, triangles, tetrahedra

    ne, nt = length(E), length(F)
    off = (0, nv, nv + ne, nv + ne + nt)
    n = off[4] + length(tets)
    dim = Vector{Int8}(undef, n)
    bd = Vector{Vector{Int32}}(undef, n)

    # Boundaries, with the faces listed opposite to vertex 1, 2, ...

    for v in 1:nv
        dim[v] = 0
        bd[v] = Int32[]
    end
    for (e, k) in E
        dim[off[2]+k] = 1
        bd[off[2]+k] = Int32[e[2], e[1]]
    end
    for (f, k) in F
        dim[off[3]+k] = 2
        bd[off[3]+k] = Int32[off[2] + E[(f[2], f[3])], off[2] + E[(f[1], f[3])], off[2] + E[(f[1], f[2])]]
    end
    for (k, t) in enumerate(tets)
        dim[off[4]+k] = 3
        bd[off[4]+k] = Int32[off[3] + F[(t[2], t[3], t[4])], off[3] + F[(t[1], t[3], t[4])],
                             off[3] + F[(t[1], t[2], t[4])], off[3] + F[(t[1], t[2], t[3])]]
    end

    # Coboundaries and the triangle index

    cbd = [Int32[] for _ in 1:n]
    for c in 1:n, f in bd[c]
        push!(cbd[f], c)
    end
    tri = Dict{NTuple{3,Int32},Int32}(f => Int32(off[3] + k) for (f, k) in F)
    return SComplex(dim, bd, cbd, tri)
end

"""
    closure(K::SComplex, tris) -> BitVector

Cells of the closure of a set of triangles.
"""
function closure(K::SComplex, tris)
    #
    # Closure of a set of triangles
    #

    S = falses(length(K.dim))
    for t in tris
        S[t] = true
        for e in K.bd[t]
            S[e] = true
            for v in K.bd[e]
                S[v] = true
            end
        end
    end
    return S
end

###############################################################################
#                                                                             #
#   Integral homology                                                         #
#                                                                             #
###############################################################################

"""
    homology_Z(K, alive) -> (betti, torsion, ncritical)

Integral homology of the chain complex spanned by the cells in `alive`.

The set `alive` has to be locally closed, for example the cells of a
subcomplex, or the cells of `K` minus those of a subcomplex `A` for the
relative homology of `(K, A)`. The computation proceeds as follows:
* Elementary collapses (a face `a` whose only remaining coface is `b`)
  and coreductions (a cell `b` whose only remaining face is `a`) are
  removed first. The coefficient of `a` in the boundary of `b` is then
  `+-1`, and no other boundary changes except that `a` and `b` are
  dropped.
* The rest is reduced by sparse elimination of pairs with coefficient
  `+-1`, which is Gaussian elimination of a chain complex over the
  integers and preserves homology.
* What remains (a few cells) is handled by Smith normal forms.

The function returns the Betti numbers in degrees 0 to 3, the torsion
coefficients per degree, and the number of remaining cells.
"""
function homology_Z(K::SComplex, alive0::BitVector)
    #
    # Integral homology of a locally closed set of cells
    #

    # Count the remaining faces and cofaces of every cell

    alive = copy(alive0)
    n = length(K.dim)
    nf = zeros(Int8, n)
    nc = zeros(Int16, n)
    for c in 1:n
        alive[c] || continue
        nf[c] = count(f -> alive[f], K.bd[c])
        nc[c] = count(g -> alive[g], K.cbd[c])
    end

    # Work queue of cells which may admit a collapse or a coreduction

    queue = Int32.(findall(alive))
    inq = copy(alive)
    push_(c) = (alive[c] && !inq[c]) && (inq[c] = true; push!(queue, c))
    function kill(c)
        alive[c] = false
        for f in K.bd[c]
            alive[f] && (nc[f] -= 1; push_(f))
        end
        for g in K.cbd[c]
            alive[g] && (nf[g] -= 1; push_(g))
        end
    end

    # Collapses and coreductions

    while !isempty(queue)
        a = pop!(queue)
        inq[a] = false
        alive[a] || continue
        if nc[a] == 1                                      # collapse
            kill(K.cbd[a][findfirst(g -> alive[g], K.cbd[a])])
            kill(a)
        elseif nf[a] == 1                                  # coreduction
            kill(K.bd[a][findfirst(f -> alive[f], K.bd[a])])
            kill(a)
        end
    end

    # Sparse elimination of the remaining complex: For pairs (a, b) with
    # coefficient +-1 of a in the boundary of b, the boundary of every
    # other coface c of a becomes bd(c) - bd(c)[a] * bd(b) / bd(b)[a]

    rest = findall(alive)
    bd = Dict{Int32,Dict{Int32,Int}}()
    cb = Dict{Int32,Set{Int32}}(c => Set{Int32}() for c in rest)
    for c in rest
        bd[c] = Dict{Int32,Int}(f => (isodd(i) ? 1 : -1) for (i, f) in enumerate(K.bd[c]) if alive[f])
        for f in keys(bd[c])
            push!(cb[f], c)
        end
    end
    work = collect(Int32, rest)
    while !isempty(work)
        a = pop!(work)
        haskey(cb, a) || continue

        # The coface b of a with coefficient +-1 and the shortest boundary

        best = Int32(0)
        for b in cb[a]
            abs(bd[b][a]) == 1 && (best == 0 || length(bd[b]) < length(bd[best])) && (best = b)
        end
        best == 0 && continue
        b = best
        k = bd[b][a]

        # Eliminate a from the boundaries of the other cofaces of a

        for c in collect(cb[a])
            c == b && continue
            w = bd[c][a] * k                              # k = +-1, so 1/k = k
            for (d, x) in bd[b]
                y = get(bd[c], d, 0) - w * x
                if y == 0
                    delete!(bd[c], d)
                    delete!(cb[d], c)
                else
                    bd[c][d] = y
                    push!(cb[d], c)
                end
            end
            push!(work, c)
        end

        # Remove the pair (a, b) from the complex

        for d in keys(bd[b])
            d == a || (delete!(cb[d], b); push!(work, d))
        end
        for c in cb[b]
            delete!(bd[c], b)
            push!(work, c)
        end
        for d in keys(bd[a])
            delete!(cb[d], a)
        end
        delete!(bd, a)
        delete!(bd, b)
        delete!(cb, a)
        delete!(cb, b)
    end

    # Smith normal forms of the boundary maps C_d -> C_{d-1} of the
    # remaining cells, which give ranks and torsion

    rest = sort(collect(keys(bd)))
    bydim = [filter(c -> K.dim[c] == d, rest) for d in 0:3]
    pos = Dict(c => i for d in 1:4 for (i, c) in enumerate(bydim[d]))
    ranks = zeros(Int, 5)
    tors = [Int[] for _ in 1:4]
    for d in 1:3                                          # boundary map C_d -> C_{d-1}
        D = zeros(BigInt, length(bydim[d]), length(bydim[d+1]))
        for (j, c) in enumerate(bydim[d+1]), (f, x) in bd[c]
            D[pos[f], j] += x
        end
        inv = snf_diag(D)
        ranks[d+1] = length(inv)
        tors[d] = [Int(x) for x in inv if x > 1]          # torsion of H_{d-1}
    end
    return [length(bydim[d]) - ranks[d] - ranks[d+1] for d in 1:4], tors, length(rest)
end

"""
    snf_diag(A::Matrix{BigInt}) -> Vector{BigInt}

Nonzero invariant factors of an integer matrix.

The Smith normal form is computed by elementary row and column
operations, which is only meant for small matrices.
"""
function snf_diag(A::Matrix{BigInt})
    #
    # Invariant factors of an integer matrix
    #

    A = copy(A)
    m, n = size(A)
    out = BigInt[]
    t = 1
    while t <= min(m, n)

        # Move the entry of smallest absolute value to position (t, t)

        nz = [(abs(A[i, j]), i, j) for i in t:m, j in t:n if A[i, j] != 0]
        isempty(nz) && break
        _, i, j = minimum(nz)
        A[[t, i], :] = A[[i, t], :]
        A[:, [t, j]] = A[:, [j, t]]

        # Clear row t and column t. A nonzero remainder becomes the new,
        # smaller pivot, and the process is repeated

        done = false
        while !done
            done = true
            for i in t+1:m
                A[i, :] .-= div(A[i, t], A[t, t]) .* A[t, :]
                A[i, t] != 0 && (A[[t, i], :] = A[[i, t], :]; done = false)
            end
            for j in t+1:n
                A[:, j] .-= div(A[t, j], A[t, t]) .* A[:, t]
                A[t, j] != 0 && (A[:, [t, j]] = A[:, [j, t]]; done = false)
            end

            # Make A[t,t] divide the remaining block

            if done
                k = findfirst(x -> x % A[t, t] != 0, A[t+1:m, t+1:n])
                k === nothing || (A[t, :] .+= A[t+k[1], :]; done = false)
            end
        end
        push!(out, abs(A[t, t]))
        t += 1
    end
    return out
end

###############################################################################
#                                                                             #
#   One configuration                                                         #
#                                                                             #
###############################################################################

"""
    analyze(name, npts, cells, orig, T) -> Bool

Compute and report the homology of a block and of its exit and entrance sets.

The block has `npts` vertices and the given `cells`, and `orig` maps its
vertices to the vertices of the Lorenz block, whose face types are
given in `T`. The function returns `true` if the type of every boundary
triangle is known.
"""
function analyze(name, npts, cells, orig, T)
    #
    # Homology of one block
    #

    # Triangulate the block, and sort its boundary triangles by type

    t0 = time()
    K = scomplex(unique(vcat([cell_tets(kind, v) for (kind, v) in cells]...)), npts)
    ex = Int32[]
    en = Int32[]
    bad = 0
    nb = 0
    for (f, c) in K.tri
        count(g -> K.dim[g] == 3, K.cbd[c]) == 1 || continue          # boundary triangle
        nb += 1
        s = get(T, Tuple(sort([orig[f[1]], orig[f[2]], orig[f[3]]])), 0)
        s == 1 ? push!(ex, c) : s == -1 ? push!(en, c) : (bad += 1)
    end

    # Homology of B, B^-, B^+, and (B, B^-)

    exitc = closure(K, ex)
    entrc = closure(K, en)
    allc = trues(length(K.dim))
    fmt(h) = "Betti numbers " * string(h[1]) * (any(!isempty, h[2]) ? ", torsion " * string(h[2]) : ", no torsion")
    say(@sprintf("%s: %d cells; %d simplices (%d tetrahedra); %d boundary triangles (exit %d, entrance %d, unknown %d)",
                 name, length(cells), length(K.dim), count(==(3), K.dim), nb, length(ex), length(en), bad))
    say("    H(B)        ", fmt(homology_Z(K, allc)))
    say("    H(B^-)      ", fmt(homology_Z(K, exitc)))
    say("    H(B^+)      ", fmt(homology_Z(K, entrc)))
    say("    H(B, B^-)   ", fmt(homology_Z(K, allc .& .!exitc)), "   <- homology Conley index",
        @sprintf("   (%.0f s)", time() - t0))
    return bad == 0
end

###############################################################################
#                                                                             #
#   Main computation                                                          #
#                                                                             #
###############################################################################

# Read the block and the words

blockfile = length(ARGS) > 0 ? ARGS[1] : joinpath(@__DIR__, "data", "lorenz_block_r18.txt")
words = length(ARGS) > 1 ? split(ARGS[2], ",") : ["L", "LR", "LLR"]
B = read_block(blockfile)
say("Homology of the Lorenz block ", basename(blockfile), " and of its loop blocks B_s, integer coefficients")
say("(Betti numbers in degrees 0, 1, 2, 3; torsion coefficients per degree)\n")

# Exact face types

t = @elapsed ((T, nfaces, nunc) = face_types(B))
say(@sprintf("exact face types: %d faces (boundary of B, and chamber faces on the bands), not certified %d (%.0f s)\n",
             nfaces, nunc, t))
ok = nunc == 0

# The whole block and the loop blocks

ok &= analyze("whole block B", length(B.X), B.cells, collect(eachindex(B.X)), T)
for w in words
    pts, cl, orig = cover_cells(B, w)
    global ok &= analyze("loop block B_$w (p = $(length(w)))", length(pts), cl, orig, T)
end

# Write the report

say(ok ? "\nall boundary faces strictly transversal" : "\nWARNING: some boundary faces are not certified")
open(joinpath(@__DIR__, "data", "blockindex_report.txt"), "w") do io
    write(io, String(take!(REPORT)))
end

"""
    LorenzBlock

Data of the Lorenz block for `sigma = 10`, `b = 8/3`, `r = 18`.

This module reads the block from the data file `data/lorenz_block_r18.txt`,
and it provides the configurations used in the computer-assisted proof:
The segments `C`, `L_1, ..., L_4`, and `R_1, ..., R_4`, their consecutive
unions, and the cover blocks `B_s`. Coordinates are read as `Float64`
numbers. The shortest round-trip decimal strings of the file reproduce
the `Float64` values exactly, and `ExactTransversality.exactify` converts
them exactly into rationals.
"""
module LorenzBlock

using StaticArrays

export Block, read_block, LORENZ_SIGMA, LORENZ_B, LORENZ_R, lorenz_exact, lorenz_float, SEGMENTS, LYAP_DIRECTIONS,
       segment_cells, chamber_cells, cover_cells, slice_vertices, segment_names

###############################################################################
#                                                                             #
#   The Lorenz system and the segments                                        #
#                                                                             #
###############################################################################

# The parameters of the Lorenz system, as exact rationals

const LORENZ_SIGMA = 10 // 1
const LORENZ_B = 8 // 3
const LORENZ_R = 18 // 1

"""
    lorenz_exact(x)

Lorenz vector field with the exact rational parameters.

The result has the number type of `x`, so for rational `x` it is exact.
"""
lorenz_exact(x) = SVector(LORENZ_SIGMA * (x[2] - x[1]), x[1] * (LORENZ_R - x[3]) - x[2], x[1] * x[2] - LORENZ_B * x[3])

"""
    lorenz_float(x)

Lorenz vector field in `Float64` arithmetic.
"""
lorenz_float(x) = SVector(10.0 * (x[2] - x[1]), x[1] * (18.0 - x[3]) - x[2], x[1] * x[2] - (8 / 3) * x[3])

"""
    SEGMENTS

Slab ranges of the tube segments `L_1, ..., L_4`.

The segment `R_k = M(L_k)` has the same slab range as `L_k`. The slab `a`
lies between the slices `a` and `a+1`.
"""
const SEGMENTS = [0:1216, 1217:2142, 2143:3074, 3075:3199]

"""
    LYAP_DIRECTIONS

Directions `c_k` (times 1000) of linear functions increasing along the flow.

The function `x -> c_k.x` increases along the flow on `L_k`. On `R_k` the
direction `M(c_k) = (-c_k1, -c_k2, c_k3)` is used (Proposition 5.5).
"""
const LYAP_DIRECTIONS = [(447, 710, -544), (408, 97, 908), (-593, -798, -109), (-498, -30, -867)]

"""
    Block

The Lorenz block, as read from the data file.

The struct has the following fields:
* `params::Dict{String,String}`: The construction parameters.
* `X::Vector{SVector{3,Float64}}`: The vertex coordinates.
* `cells::Vector{Tuple{Symbol,Tuple}}`: The cells as `(kind, vertex ids)`,
  with `kind` equal to `:prism` or `:tet`.
* `tags::Vector{Symbol}`: The part of every cell, i.e., `:C` (chamber)
  or `:L`, `:R` (tubes).
* `slab::Vector{Int}`: The slab index of every tube cell, and `-1` for
  chamber cells.
* `tubeL::Array{Int,3}`: The vertex ids of the grid of the tube `L`,
  where `tubeL[a+1, b+1, c+1]` is the vertex `q_{a,b,c}` of the paper
  (slice `a`, label index `b`, layer `c`).
* `tubeR::Array{Int,3}`: The same for the tube `R`.
* `ftag::Dict{NTuple{3,Int},Symbol}`: The part of every boundary triangle
  of the chamber (sorted vertex ids). These tags are descriptive.
"""
struct Block
    params::Dict{String,String}
    X::Vector{SVector{3,Float64}}
    cells::Vector{Tuple{Symbol,Tuple}}
    tags::Vector{Symbol}                  # :C (chamber), :L, :R (tubes)
    slab::Vector{Int}                     # slab index of tube cells, -1 for chamber cells
    tubeL::Array{Int,3}                   # vertex ids of the L tube grid, indices (a+1, b+1, c+1)
    tubeR::Array{Int,3}
    ftag::Dict{NTuple{3,Int},Symbol}      # chamber boundary triangles (sorted vertex ids) -> part
end

###############################################################################
#                                                                             #
#   Reading the data file                                                     #
#                                                                             #
###############################################################################

"""
    read_block(file) -> Block

Read the Lorenz block from a data file.

The format of the file is described in the `README.md` of this
repository. It consists of the sections `PARAMS`, `VERTICES`, `CELLS`,
`TUBEL`, `TUBER`, and `FACETAGS`.
"""
function read_block(file)
    #
    # Read the Lorenz block from a data file
    #

    params = Dict{String,String}()
    X = SVector{3,Float64}[]
    cells = Tuple{Symbol,Tuple}[]
    tags = Symbol[]
    slab = Int[]
    tubes = Dict{String,Array{Int,3}}()
    ftag = Dict{NTuple{3,Int},Symbol}()
    open(file) do io
        while !eof(io)
            line = readline(io)
            (isempty(line) || startswith(line, "#")) && continue
            w = split(line)
            if w[1] == "PARAMS"

                # Construction parameters, one "key value" per line

                while (l = readline(io)) != "END"
                    kv = split(l)
                    params[kv[1]] = kv[2]
                end
            elseif w[1] == "VERTICES"

                # Vertex coordinates "x y z"

                for _ in 1:parse(Int, w[2])
                    v = split(readline(io))
                    push!(X, SVector(parse.(Float64, v)...))
                end
            elseif w[1] == "CELLS"

                # Cells "kind tag slab v1 ... vk"

                for _ in 1:parse(Int, w[2])
                    v = split(readline(io))
                    push!(cells, (Symbol(v[1]), Tuple(parse.(Int, v[4:end]))))
                    push!(tags, Symbol(v[2]))
                    push!(slab, parse(Int, v[3]))
                end
            elseif w[1] in ("TUBEL", "TUBER")

                # Tube grid: Line a+1 holds the vertex ids of slice a,
                # with the label index b running fastest

                n1, n2, n3 = parse.(Int, w[2:4])
                A = zeros(Int, n1, n2, n3)
                for a in 1:n1
                    A[a, :, :] = reshape(parse.(Int, split(readline(io))), n2, n3)
                end
                tubes[w[1]] = A
            elseif w[1] == "FACETAGS"

                # Chamber boundary triangles "v1 v2 v3 part"

                for _ in 1:parse(Int, w[2])
                    v = split(readline(io))
                    ftag[Tuple(parse.(Int, v[1:3]))] = Symbol(v[4])
                end
            end
        end
    end
    return Block(params, X, cells, tags, slab, tubes["TUBEL"], tubes["TUBER"], ftag)
end

###############################################################################
#                                                                             #
#   Segments and cover blocks                                                 #
#                                                                             #
###############################################################################

"""
    segment_names() -> Vector{String}

The names `"C"`, `"L1"`, ..., `"L4"`, `"R1"`, ..., `"R4"` of the segments.
"""
segment_names() = vcat(["C"], ["L$k" for k in 1:4], ["R$k" for k in 1:4])

"""
    chamber_cells(B::Block) -> Vector{Int}

Cell indices of the chamber (junction) `C`.
"""
chamber_cells(B::Block) = [i for i in eachindex(B.cells) if B.tags[i] == :C]

"""
    segment_cells(B::Block, side::Symbol, k::Int) -> Vector{Int}
    segment_cells(B::Block, side::Symbol, k1::Int, k2::Int) -> Vector{Int}

Cell indices of a tube segment, or of a union of consecutive segments.

The first method returns the cells of the segment `L_k` (for `side = :L`)
or `R_k` (for `side = :R`). The second method returns the cells of the
union of the segments `k1, ..., k2` of that tube.
"""
segment_cells(B::Block, side::Symbol, k::Int) = segment_cells(B, side, k, k)

function segment_cells(B::Block, side::Symbol, k1::Int, k2::Int)
    #
    # Cells of the union of the tube segments k1..k2
    #

    rng = first(SEGMENTS[k1]):last(SEGMENTS[k2])
    return [i for i in eachindex(B.cells) if B.tags[i] == side && B.slab[i] in rng]
end

"""
    slice_vertices(B::Block, side::Symbol, a::Int) -> Vector{Int}

Vertex ids of the slice `a` (`0 <= a <= I`) of the tube `side`.
"""
slice_vertices(B::Block, side::Symbol, a::Int) = vec((side == :L ? B.tubeL : B.tubeR)[a+1, :, :])

"""
    cover_cells(B, word) -> (points, cells, orig)

The `p`-sheet cover block `B_s` for the periodic word `s`.

Here `p = length(word)`, and `word` consists of the letters `L` and `R`.
The cover block consists of `p` copies `C(n)` of the chamber, and of the
tube `s_n` (`L` or `R`) of copy `n`, which leaves from the bottom of
`C(n)` and arrives at the top of `C(n+1)`, see Lemma 4.3. The function
returns the vertex coordinates `points` and the cells `cells` of the
cover, as well as the block vertex id `orig[i]` of every cover vertex `i`.
"""
function cover_cells(B::Block, word::AbstractString)
    #
    # Cells of the cyclic cover block for a word
    #

    # The vertices of the last slices of the tubes (the arrival bands)

    P = length(word)
    endL = Set(vec(B.tubeL[end, :, :]))
    endR = Set(vec(B.tubeR[end, :, :]))

    # The cover vertex of block vertex v in copy c, created on demand

    pts = SVector{3,Float64}[]
    orig = Int[]
    idx = Dict{Tuple{Int,Int},Int}()
    nid(c, v) = get!(idx, (c, v)) do
        push!(pts, B.X[v])
        push!(orig, v)
        length(pts)
    end

    # Copy n contains the chamber and the tube word[n+1], whose
    # arrival band is glued to the chamber of copy n+1

    cells = Tuple{Symbol,Tuple}[]
    for n in 0:P-1, (ci, (kind, vs)) in enumerate(B.cells)
        t = B.tags[ci]
        if t == :C
            push!(cells, (kind, ntuple(i -> nid(n, vs[i]), length(vs))))
        elseif t == Symbol(word[n+1])
            ends = t == :L ? endL : endR
            push!(cells, (kind, ntuple(i -> nid(vs[i] in ends ? mod(n + 1, P) : n, vs[i]), length(vs))))
        end
    end
    return pts, cells, orig
end

end # module

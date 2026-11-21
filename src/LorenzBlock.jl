"""
    LorenzBlock

Data of the Lorenz block for sigma = 10, b = 8/3, r = 18 (file `data/lorenz_block_r18.txt`) and the configurations
used in the computer-assisted proof: the segments C, L_1..L_4, R_1..R_4, their consecutive unions and the cover blocks
B_s. Coordinates are read as Float64 (the shortest round-trip strings of the file reproduce the Float64 values
exactly) and converted exactly to rationals by `ExactTransversality.exactify`.
"""
module LorenzBlock

using StaticArrays

export Block, read_block, LORENZ_SIGMA, LORENZ_B, LORENZ_R, lorenz_exact, lorenz_float, SEGMENTS, LYAP_DIRECTIONS,
       segment_cells, chamber_cells, cover_cells, slice_vertices, segment_names

const LORENZ_SIGMA = 10 // 1
const LORENZ_B = 8 // 3
const LORENZ_R = 18 // 1

"""Lorenz vector field with exact rational parameters (generic in the number type of `x`)."""
lorenz_exact(x) = SVector(LORENZ_SIGMA * (x[2] - x[1]), x[1] * (LORENZ_R - x[3]) - x[2], x[1] * x[2] - LORENZ_B * x[3])
lorenz_float(x) = SVector(10.0 * (x[2] - x[1]), x[1] * (18.0 - x[3]) - x[2], x[1] * x[2] - (8 / 3) * x[3])

"""Slab ranges of the tube segments L_1..L_4 (and R_k = M(L_k)); slab a lies between the slices a and a+1."""
const SEGMENTS = [0:1216, 1217:2142, 2143:3074, 3075:3199]
"""Directions c_k (times 1000) of linear functions c_k.x increasing along the flow on L_k (R_k: (-c1, -c2, c3))."""
const LYAP_DIRECTIONS = [(447, 710, -544), (408, 97, 908), (-593, -798, -109), (-498, -30, -867)]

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

"""    read_block(file) -> Block"""
function read_block(file)
    params = Dict{String,String}(); X = SVector{3,Float64}[]; cells = Tuple{Symbol,Tuple}[]; tags = Symbol[]; slab = Int[]
    tubes = Dict{String,Array{Int,3}}(); ftag = Dict{NTuple{3,Int},Symbol}()
    open(file) do io
        while !eof(io)
            line = readline(io)
            (isempty(line) || startswith(line, "#")) && continue
            w = split(line)
            if w[1] == "PARAMS"
                while (l = readline(io)) != "END"; kv = split(l); params[kv[1]] = kv[2]; end
            elseif w[1] == "VERTICES"
                for _ in 1:parse(Int, w[2]); v = split(readline(io)); push!(X, SVector(parse.(Float64, v)...)); end
            elseif w[1] == "CELLS"
                for _ in 1:parse(Int, w[2])
                    v = split(readline(io))
                    push!(cells, (Symbol(v[1]), Tuple(parse.(Int, v[4:end])))); push!(tags, Symbol(v[2])); push!(slab, parse(Int, v[3]))
                end
            elseif w[1] in ("TUBEL", "TUBER")
                n1, n2, n3 = parse.(Int, w[2:4]); A = zeros(Int, n1, n2, n3)
                for a in 1:n1; A[a, :, :] = reshape(parse.(Int, split(readline(io))), n2, n3); end
                tubes[w[1]] = A
            elseif w[1] == "FACETAGS"
                for _ in 1:parse(Int, w[2]); v = split(readline(io)); ftag[Tuple(parse.(Int, v[1:3]))] = Symbol(v[4]); end
            end
        end
    end
    return Block(params, X, cells, tags, slab, tubes["TUBEL"], tubes["TUBER"], ftag)
end

segment_names() = vcat(["C"], ["L$k" for k in 1:4], ["R$k" for k in 1:4])
chamber_cells(B::Block) = [i for i in eachindex(B.cells) if B.tags[i] == :C]
"""Cell indices of the tube segment `side`_k (side = :L or :R), or of the union of segments k1..k2."""
segment_cells(B::Block, side::Symbol, k::Int) = segment_cells(B, side, k, k)
function segment_cells(B::Block, side::Symbol, k1::Int, k2::Int)
    rng = first(SEGMENTS[k1]):last(SEGMENTS[k2])
    return [i for i in eachindex(B.cells) if B.tags[i] == side && B.slab[i] in rng]
end
"""Vertex ids of slice a (0..I) of the tube `side`."""
slice_vertices(B::Block, side::Symbol, a::Int) = vec((side == :L ? B.tubeL : B.tubeR)[a+1, :, :])

"""
    cover_cells(B, word) -> (points, cells, orig)

The p-sheet cover block B_s for the periodic word s (p = length(word)): p copies C(n) of the chamber, and the tube
s_n (L or R) of copy n leaving from the bottom of C(n) and arriving at the top of C(n+1). `orig[i]` is the block
vertex id of cover vertex i.
"""
function cover_cells(B::Block, word::AbstractString)
    P = length(word); endL = Set(vec(B.tubeL[end, :, :])); endR = Set(vec(B.tubeR[end, :, :]))
    pts = SVector{3,Float64}[]; orig = Int[]; idx = Dict{Tuple{Int,Int},Int}()
    nid(c, v) = get!(idx, (c, v)) do; push!(pts, B.X[v]); push!(orig, v); length(pts); end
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

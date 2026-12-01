#
# build_block.jl
#
# Construction of the Lorenz block for sigma = 10, b = 8/3, r = 18,
# following Sections 5.1 and 5.2 of the paper. The script builds the two
# prism tubes L and R = M(L), and the junction C (lateral surfaces from
# corrected flow surfaces, volume filled by TetGen), and writes the block
# in the format of data/lorenz_block_r18.txt.
#
# Note: TetGen is not deterministic, so the junction tetrahedra of a
# rebuilt block may differ from those of the block used in the paper
# (data/lorenz_block_r18.txt). A rebuilt block has to be validated again:
#
#     julia --project=. -t 4 validate.jl data/rebuilt/lorenz_block_r18_rebuilt.txt
#
# Usage (from the top folder of this repository):
#
#     julia --project=. -t 4 construct/build_block.jl [outfile]
#
# This takes about 1-2 minutes. The default output file is
# data/rebuilt/lorenz_block_r18_rebuilt.txt.
#

using StaticArrays, LinearAlgebra, Printf
include(joinpath(@__DIR__, "src", "LorenzTools.jl"))
include(joinpath(@__DIR__, "src", "LoopMesh.jl"))
include(joinpath(@__DIR__, "src", "Chamber.jl"))
include(joinpath(@__DIR__, "src", "Chamber2.jl"))
using .LorenzTools, .LoopMesh, .Chamber, .Chamber2, .SurfaceCheck
out = length(ARGS) > 0 ? ARGS[1] : joinpath(@__DIR__, "..", "data", "rebuilt", "lorenz_block_r18_rebuilt.txt")

# The parameters, and the periodic orbit Gamma_+ through (x, y, r-1),
# found by Newton refinement of a stored approximation

const p = LorenzParams(r=18.0)
x0, Tper, _ = find_po(SVector(2.11798555, 0.02424199, 17.0), 1.03575097, p; h=5e-4)

###############################################################################
#                                                                             #
#   The tube                                                                  #
#                                                                             #
###############################################################################

"""
    make_tube(; I=3200, J=8, K=1, h0=0.2, sigE=0.25, ya=-1.62, yb=0.668,
              nsig_flux=80, e_hi=0.15, e_lo_frac=0.7) -> NamedTuple

Construct the vertices of the tube `L` along `Gamma_+`.

The window `[ya, yb]` of labels on the invariant curve `Lambda` of the
return map to `Sigma = {z = r-1, zdot < 0}` is divided into the `J+1`
labels `yhat_j`, with preimages `ypre_j = f^{-1}(yhat_j)`. The start
labels `ystart_j` are slightly wider than the preimages (by `e_lo` below
and `e_hi` above). The label schedule is chosen by `optimal_schedule`
from the designed flux through the `u`-sides, and the layers are offset
by `+-h0` along the stable direction. The tube has `I` slabs, `J` label
strips, and `K = 1` layer. The slice parameters are adapted to the
curvature of a pilot tube, see `adaptive_uvals`.

The function returns the tube `T`, the curve `L`, the label `ystar`
of `W^s(0)`, the designed `u`-side margin, and `sigE`.
"""
function make_tube(; I=3200, J=8, K=1, h0=0.2, sigE=0.25, ya=-1.62, yb=0.668, nsig_flux=80, e_hi=0.15, e_lo_frac=0.7)
    #
    # Construct the tube L
    #

    # The invariant curve, and the label y* of W^s(0)

    L2 = build_lambda(p, x0, Tper; smin=1e-4, smax=4.5, ns=3000)
    ystar = find_ystar(L2)

    # Window labels, their preimages, and the start labels

    yhat = collect(range(ya, yb, length=J+1))
    br = (ystar + 1e-6, yb + 0.3)
    ypre = [LoopMesh.fpre(L2, y; ylo=br[1], yhi=br[2]) for y in yhat]
    e_lo = e_lo_frac * (ypre[1] - ystar)
    ystart = [ypre[j] - e_lo + (e_lo + e_hi) * (j - 1) / J for j in 1:J+1]

    # Label schedule from the designed u-side flux

    u, fl, fh = tube_flux_profile(L2, (ystart[1], ystart[end]), (ypre[1], ypre[end]), sigE; nsig=nsig_flux)
    sched, margin = optimal_schedule(u, fl, fh)

    # Pilot tube with uniform slices, and the final tube with slices
    # adapted to its curvature

    Tp = tube_vertex_coords(L2, I, J, K; yhat=yhat, ystart=ystart, sigE=sigE, h0=h0, sched=sched, bracket=br)
    uvals = adaptive_uvals(Tp.X, I)
    T = tube_vertex_coords(L2, I, J, K; yhat=yhat, ystart=ystart, sigE=sigE, h0=h0, sched=sched, bracket=br, uvals=uvals)
    return (T=T, L=L2, ystar=ystar, margin=margin, sigE=sigE)
end

###############################################################################
#                                                                             #
#   The block                                                                 #
#                                                                             #
###############################################################################

"""
    assemble(; I=3200, J=8, K=1, h0=0.2, e_hi=0.15, ya=-1.62, yb=0.668, Lc=80,
             nF=6, nG=11, nWextra=2) -> NamedTuple

Construct the Lorenz block from the tubes and the junction.

The function builds the tube `L`, the boundary surface of the junction
`C` (with `Lc` rows on the lateral surfaces), checks the surface for
self-intersections, and fills it with tetrahedra. It then numbers all
vertices (identifying equal coordinates), creates the prisms of both
tubes and the tetrahedra of the junction, and tags the boundary
triangles of the junction by their part. The result contains everything
needed for the data file.
"""
function assemble(; I=3200, J=8, K=1, h0=0.2, e_hi=0.15, ya=-1.62, yb=0.668, Lc=80, nF=6, nG=11, nWextra=2)
    #
    # Construct the Lorenz block
    #

    # The tube L

    S0 = make_tube(I=I, J=J, K=K, h0=h0, e_hi=e_hi, ya=ya, yb=yb)
    T = S0.T
    @printf("tube: I=%d J=%d K=%d h0=%.2f window [%.3f, %.3f], y* = %.6f, designed u-side margin %.5f\n", I, J, K, h0, ya, yb, S0.ystar, S0.margin)

    # The junction: Its boundary surface, which must not self-intersect,
    # and its tetrahedra. The start plane of L passes through the point
    # g0 of Gamma_+ at the time sigE*Tper, orthogonal to the flow

    g0 = flow(x0, p, S0.sigE * Tper; h=5e-4)
    nrm = normalize(lorenz(g0, p))
    cpts, ctris, cparts, cinfo = junction_chamber(p, T, S0.L, S0.ystar, S0.sigE, (g0, nrm); I=I, J=J, K=K, L=Lc, nF=nF, nG=nG,
                                                  nWextra=nWextra, profile=:equalize, beta=0.4, nAu=4)
    bad = self_intersections(cpts, ctris; maxreport=10)
    isempty(bad) || error("chamber surface self-intersects: $(bad)")
    tets, cpts2 = chamber_tets(cpts, ctris)
    @printf("chamber: %d surface points, %d triangles, %d tetrahedra\n", length(cpts), length(ctris), length(tets))

    # Global vertex numbering: Points with equal coordinates (the bands
    # shared by the tubes and the junction) get the same id

    vid(a, b, c) = a * (J+1) * (K+1) + b * (K+1) + c + 1
    gpts = SVector{3,Float64}[]
    gindex = Dict{NTuple{3,Float64},Int}()
    gid(x) = get!(gindex, (x[1], x[2], x[3])) do
        push!(gpts, SVector{3,Float64}(x))
        length(gpts)
    end
    tubeL = [gid(SVector{3,Float64}(T.coords[vid(a, b, c)])) for a in 0:I, b in 0:J, c in 0:K]
    tubeR = [gid(Chamber.mirror(SVector{3,Float64}(T.coords[vid(a, b, c)]))) for a in 0:I, b in 0:J, c in 0:K]
    cid = [gid(x) for x in cpts2]

    # The cells: Two prisms per grid quad of every slab of both tubes,
    # and the tetrahedra of the junction

    cells = Tuple{Symbol,Tuple}[]
    tags = Symbol[]
    slab = Int[]
    for (name, tb) in ((:L, tubeL), (:R, tubeR)), a in 0:I-1, b in 0:J-1, c in 0:K-1
        g(da, db, dc) = tb[a+1+da, b+1+db, c+1+dc]
        push!(cells, (:prism, (g(0,0,0), g(0,1,0), g(0,1,1), g(1,0,0), g(1,1,0), g(1,1,1))))
        push!(tags, name)
        push!(slab, a)
        push!(cells, (:prism, (g(0,0,0), g(0,1,1), g(0,0,1), g(1,0,0), g(1,1,1), g(1,0,1))))
        push!(tags, name)
        push!(slab, a)
    end
    for t in tets
        push!(cells, (:tet, ntuple(i -> cid[t[i]], 4)))
        push!(tags, :C)
        push!(slab, -1)
    end

    # Tags of the boundary triangles of the junction

    ftag = Dict{NTuple{3,Int},Symbol}()
    for nm in (:top_band, :top_free, :bottom_band, :bottom_free), k in cparts[nm]
        ftag[Tuple(sort([cid[i] for i in ctris[k]]))] = Symbol(:C_, nm)
    end
    for (ii, k) in enumerate(cparts[:lateral])
        ftag[Tuple(sort([cid[i] for i in ctris[k]]))] = cinfo.lat_kind[ii] == :cap ? :C_cap : :C_wall
    end
    params = (I=I, J=J, K=K, h0=h0, e_hi=e_hi, ya=ya, yb=yb, Lc=Lc, profile=:equalize, beta=0.4, nAu=4)
    return (gpts=gpts, cells=cells, tags=tags, slab=slab, tubeL=tubeL, tubeR=tubeR, ftag=ftag, params=params)
end

###############################################################################
#                                                                             #
#   Write the data file                                                       #
#                                                                             #
###############################################################################

# Coordinates are written by `string`, i.e., as the shortest decimal
# strings which round-trip to the Float64 values

Bk = assemble()
open(out, "w") do io
    println(io, "# Lorenz block for sigma = 10, b = 8/3, r = 18 (rebuilt by construct/build_block.jl); coordinates exact Float64")
    println(io, "PARAMS")
    for (k, v) in pairs(Bk.params)
        println(io, k, " ", v)
    end
    println(io, "END")
    println(io, "VERTICES ", length(Bk.gpts))
    for x in Bk.gpts
        println(io, string(x[1]), " ", string(x[2]), " ", string(x[3]))
    end
    println(io, "CELLS ", length(Bk.cells))
    for (i, (kind, v)) in enumerate(Bk.cells)
        println(io, kind, " ", Bk.tags[i], " ", Bk.slab[i], " ", join(v, " "))
    end
    for (name, tb) in (("TUBEL", Bk.tubeL), ("TUBER", Bk.tubeR))
        println(io, name, " ", size(tb, 1), " ", size(tb, 2), " ", size(tb, 3))
        for a in 1:size(tb, 1)
            println(io, join(vec(tb[a, :, :]), " "))
        end
    end
    println(io, "FACETAGS ", length(Bk.ftag))
    for (k, v) in Bk.ftag
        println(io, join(k, " "), " ", v)
    end
    println(io, "END")
end
println("block written to ", out)

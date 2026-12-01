#
# visualize_dynamics.jl
#
# Figures of the dynamical background at r = 18 (Section 5.1 of the
# paper, not part of the proof):
#
#   * dyn_orbits.png: The periodic orbits Gamma_+ and Gamma_-, the
#     unstable manifold of the origin, and the block.
#   * dyn_lorenzmap.png, .pdf: The section P = {z = r-1, zdot < 0} with
#     the invariant curves L_+-, the return map in a linear coordinate t
#     (as in Sparrow, Fig. 3.2), and the one-dimensional Lorenz map ell
#     on the curve L_+ with the window [y_-, y_+] used in the
#     construction.
#
# The notation is that of Section 5 of the paper. In the code, the window
# [y_-, y_+] is [ya, yb], and L2 is the invariant curve L_+.
#
# Usage (from the top folder of this repository):
#
#     julia --project=. -t 4 visualize_dynamics.jl
#
# The figures are written to the folder figures/.
#

using StaticArrays, LinearAlgebra, Printf, CairoMakie, GeometryBasics, LaTeXStrings
include(joinpath(@__DIR__, "construct", "src", "LorenzTools.jl"))
include(joinpath(@__DIR__, "construct", "src", "LoopMesh.jl"))
include(joinpath(@__DIR__, "src", "LorenzBlock.jl"))
using .LorenzTools, .LoopMesh, .LorenzBlock
set_theme!(theme_latexfonts(), fontsize=17, Axis=(titlefont=:regular,), Axis3=(titlefont=:regular,))
OUT = joinpath(@__DIR__, "figures")
mkpath(OUT)

# The periodic orbit Gamma_+ (Newton refinement of a stored
# approximation), a piece of W^u(0), the equilibria, and the block

p = LorenzParams(r=18.0)
x0 = SVector(2.11798555, 0.02424199, 17.0)
Tper = 1.03575097
x0, Tper, _ = find_po(x0, Tper, p; h=5e-4)
mir(x) = SVector(-x[1], -x[2], x[3])
G = po_trajectory(x0, Tper, p; n=600, h=5e-4)
Wu = unstable_manifold_origin(p; sgn=1, T=4.0, n=1500, h=5e-4)      # a few turns only
eq = equilibria(p)
B = read_block(joinpath(@__DIR__, "data", "lorenz_block_r18.txt"))

###############################################################################
#                                                                             #
#   Figure 1: Orbits, W^u(0), and the block                                   #
#                                                                             #
###############################################################################

# The orbits, W^u(0) (purple), and the block (light gray), with colors
# which are easy to tell apart

let fig = Figure(size=(1500, 800))
    for (iv, (az, el)) in enumerate([(0.25pi, 0.15pi), (1.15pi, 0.2pi)])

        # Large fonts: The figure is printed at text width, i.e., scaled
        # down by a factor of about 4

        ax = Axis3(fig[1, iv], azimuth=az, elevation=el, aspect=:data, xlabel=L"x", ylabel=L"y", zlabel=L"z", perspectiveness=0.0,
                   viewmode=:fitzoom, protrusions=80, xlabelsize=36, ylabelsize=36, zlabelsize=36,
                   xticklabelsize=30, yticklabelsize=30, zticklabelsize=30, xticks=-10:10:10, yticks=-10:10:10, zticks=0:10:30)

        # The block boundary: The u-edges of the tubes, and every 200th slice

        for tb in (B.tubeL, B.tubeR), b in (0, size(tb, 2) - 1)
            lines!(ax, [Point3f(B.X[tb[a, b+1, 1]]...) for a in 1:size(tb, 1)], color=:gray68, linewidth=2)
        end
        for tb in (B.tubeL, B.tubeR), a in 1:200:size(tb, 1)
            lines!(ax, [Point3f(B.X[tb[a, b, 1]]...) for b in 1:size(tb, 2)], color=:gray68, linewidth=1.2)
        end

        # The orbits and the equilibria

        lines!(ax, Point3f.(G), color=:royalblue3, linewidth=3.5)
        lines!(ax, Point3f.(mir.(G)), color=:darkorange2, linewidth=3.5)
        lines!(ax, Point3f.(Wu), color=RGBf(0.50, 0.10, 0.62), linewidth=2.0)
        lines!(ax, Point3f.(mir.(Wu)), color=RGBf(0.50, 0.10, 0.62), linewidth=2.0)
        scatter!(ax, [Point3f(e...) for e in eq], color=:red, markersize=13)
    end

    # The legend has two rows, filled column by column: (Gamma_+,
    # Gamma_-), (W^u(0), equilibria), (block)

    Legend(fig[2, 1:2], [LineElement(color=:royalblue3, linewidth=3.5), LineElement(color=:darkorange2, linewidth=3.5),
                         LineElement(color=RGBf(0.50, 0.10, 0.62), linewidth=2.0), MarkerElement(color=:red, marker=:circle, markersize=13),
                         LineElement(color=:gray68, linewidth=2)],
           [L"\Gamma_+", L"\Gamma_-=M(\Gamma_+)", L"W^u(0)", L"\text{equilibria } 0,\ Q_\pm", L"\text{block: edges of the tubes, every 200th slice}"],
           orientation=:horizontal, nbanks=2, tellwidth=false, labelsize=32, patchsize=(40, 20))
    save(joinpath(OUT, "dyn_orbits.png"), fig, px_per_unit=1.5)
end

###############################################################################
#                                                                             #
#   Figure 2: The section P, the return map, and the Lorenz map              #
#                                                                             #
###############################################################################

# The section P, the unfolded return map (as in Sparrow's book), and the
# folded Lorenz map. First the invariant curve L_+, the label y* of
# W^s(0), and the window

L2 = build_lambda(p, x0, Tper; smin=1e-4, smax=4.5, ns=3000)
ystar = find_ystar(L2)
ya, yb = -1.62, 0.668

# The return point in P of the point of L_+ with label y, and its label

retpt(y) = LoopMesh.ret_map(p, LoopMesh.cpoint(L2, y))[1]
land(y) = retpt(y)[2]

# The two branches of the folded map: The right branch lands on L_+
# (label y'), the left branch on L_- = M(L_+) (label -y')

yr = range(ystar + 1e-6, 1.4, length=400)
yl = range(-2.3, ystar - 1e-6, length=400)
fr = [land(y) for y in yr]                    # right branch: lands on Lambda_P (label y')
gl = [-land(y) for y in yl]                   # left branch: lands on Lambda_N = M(Lambda_P), label -y'

# The points p* = L_+ cap W^s(0) and M(p*), and the coordinate t on P
# perpendicular to the line through them. The coordinate t is linear,
# hence odd under M, i.e., t(M q) = -t(q)

pstar = LoopMesh.cpoint(L2, ystar)
nt = normalize(SVector(-pstar[2], pstar[1]))
tco(q) = nt[1] * q[1] + nt[2] * q[2]

# The first downward intersections w_+- of the two branches of W^u(0)
# with P, and the one on L_+

ev = origin_eigen(p)[2][:, 1]
ev = SVector{3}(ev / norm(ev))
wpts = [LorenzTools.cross_section(s * 1e-6 * ev, p, p.r - 1; dir=-1, h=5e-4)[1] for s in (1, -1)]
wplus = argmin(w -> norm(w - retpt(ystar + 1e-7)), wpts)

# The unfolded map in the coordinate t: Points of L_+, and (by symmetry)
# of L_-

ys = vcat(collect(range(-2.3, ystar - 1e-6, length=500)), collect(range(ystar + 1e-6, 1.4, length=500)))
Pp = [LoopMesh.cpoint(L2, y) for y in ys]
Qp = [retpt(y) for y in ys]
tP = tco.(Pp)
tQ = tco.(Qp)

# The data of L_+ and of L_- give the same graph: Compare them by linear
# interpolation in t, away from the jump at t = 0

function interp(ts, vs, t)
    i = searchsortedlast(ts, t)
    (i < 1 || i >= length(ts)) && return NaN
    return vs[i] + (vs[i+1] - vs[i]) * (t - ts[i]) / (ts[i+1] - ts[i])
end
perm = sortperm(tP)
tPs, tQs = tP[perm], tQ[perm]
dev = maximum(filter(!isnan, [abs(interp(tPs, tQs, t) + interp(tPs, tQs, -t)) for t in range(0.05, 2.1, length=400)]))
@printf("unfolded map: max |f_+(t) - f_-(t)| for 0.05 <= |t| <= 2.1: %.2e\n", dev)

# Parallelogram for the window (Sparrow's rectangle up to a linear change
# of coordinates): |t| <= Bw and |sigma| <= Sw, where sigma is the
# coordinate across the curves

dvec = normalize(LoopMesh.cpoint(L2, yb) - LoopMesh.cpoint(L2, ya))
mvec = SVector(-dvec[2], dvec[1])
sco(q) = mvec[1] * q[1] + mvec[2] * q[2]
Bw = max(-tco(LoopMesh.cpoint(L2, ya)), tco(LoopMesh.cpoint(L2, yb)))     # t(y_-) = -1.369, t(y_+) = 1.362
arc = filter(q -> abs(tco(q)) <= Bw, [LoopMesh.cpoint(L2, y) for y in range(-2.3, 1.4, length=600)])
Sw = maximum(abs.(sco.(arc))) + 0.35
A2 = [nt[1] nt[2]; mvec[1] mvec[2]]
function inP(t, s)                         # point of P with coordinates (t, sigma)
    xy = A2 \ [t, s]
    return SVector(xy[1], xy[2], p.r - 1)
end

# The curve onto which a point returns, encoded by the sign of sigma of
# the return point (sigma has opposite signs on L_+ and L_-, and 0 means
# that the point does not return)

function lands(q)
    F = LoopMesh.ret_map(p, q)[1]
    return F === nothing ? 0.0 : sign(sco(F))
end

# W^s(0) cap P inside the parallelogram: For each sigma, the t at which
# the landing curve switches (bisection)

function wsplit(s; a=-0.3, b=0.3)
    la = lands(inP(a, s))
    for _ in 1:40
        c = (a + b) / 2
        lands(inP(c, s)) == la ? (a = c) : (b = c)
    end
    return (a + b) / 2
end

# The point sigma = t = 0 lies on the z-axis, which belongs to W^s(0)
# and never returns to P. By symmetry the curve passes through it

sws = range(-Sw, Sw, length=41)
tws = [abs(s) < 1e-12 ? 0.0 : wsplit(s) for s in sws]
@printf("parallelogram |t| <= %.3f, |sigma| <= %.3f; W^s(0) in it: |t| <= %.4f\n", Bw, Sw, maximum(abs.(tws)))

# Images of the two halves H_+- of the parallelogram (sampled densely
# near W^s(0)). The key +1 denotes the half on the side t > 0 of p*

img = Dict(1 => SVector{3,Float64}[], -1 => SVector{3,Float64}[])
ks = range(0, 1, length=40)[2:end] .^ 3
for (s, t0) in zip(sws, tws), h in (1, -1), k in ks
    t = h > 0 ? t0 + k * (Bw - t0) : t0 - k * (Bw + t0)
    F = LoopMesh.ret_map(p, inP(t, s))[1]
    F === nothing || push!(img[h], F)
end

# The sign of sigma on L_+, and the distance of the images to the curves

sLp = sign(sco(LoopMesh.cpoint(L2, 0.0)))
Cfull = vcat([LoopMesh.cpoint(L2, y) for y in range(-2.3, 1.4, length=2000)], Qp[ys .> ystar])
dcurve(F, sg) = minimum(norm(SVector(F[1], F[2]) - sg * SVector(c[1], c[2])) for c in Cfull)
@printf("max distance of the images to the curves: %.2e\n", max(maximum(dcurve(F, 1) for F in img[1]), maximum(dcurve(F, -1) for F in img[-1])))
for h in (1, -1)
    @printf("image of H_%s: %d points, all land on %s: %s, t range %.3f .. %.3f\n", h > 0 ? "+" : "-", length(img[h]),
            h > 0 ? "L_+" : "L_-", all(sign(sco(F)) == h * sLp for F in img[h]), extrema(tco.(img[h]))...)
end

# The figure with the panels (a), (b), (c)

let fig = Figure(size=(2100, 860))
    fsz = 42    # the figure is printed at text width
    bl, og, pu, gd = :royalblue3, :darkorange2, RGBf(0.50, 0.10, 0.62), :goldenrod
    P2(q) = Point2f(q[1], q[2])

    #
    # (a) The section P with the parallelogram, its two halves H_+-
    #     (split by W^s(0)), and their images
    #

    ax1 = Axis(fig[1, 1], xlabel=L"x", ylabel=L"y", aspect=DataAspect(), title=L"\text{(a) the section } \mathcal{P}",
               titlesize=fsz, xlabelsize=fsz, ylabelsize=fsz, xticklabelsize=fsz - 6, yticklabelsize=fsz - 6)
    wsc = [inP(t, s) for (t, s) in zip(tws, sws)]
    Rp = vcat([P2(q) for q in wsc], [P2(inP(Bw, Sw)), P2(inP(Bw, -Sw))])
    Rm = vcat([P2(q) for q in wsc], [P2(inP(-Bw, Sw)), P2(inP(-Bw, -Sw))])
    poly!(ax1, Rp, color=(bl, 0.18))
    poly!(ax1, Rm, color=(og, 0.18))
    lines!(ax1, [P2(inP(t, s)) for (t, s) in ((Bw, Sw), (Bw, -Sw), (-Bw, -Sw), (-Bw, Sw), (Bw, Sw))], color=:black, linewidth=1.5)

    # L_+: The computed curve, continued down to w_+ by the return points
    # of L_+ near y* (they lie on L_+ as well)

    C = vcat([LoopMesh.cpoint(L2, y) for y in range(-2.3, 1.4, length=300)], Qp[ys .> ystar])
    C = C[sortperm([c[2] for c in C])]
    lines!(ax1, [c[1] for c in C], [c[2] for c in C], color=bl, linewidth=2)
    lines!(ax1, [-c[1] for c in C], [-c[2] for c in C], color=og, linewidth=2)

    # The images, which lie close to the curves (see the distance printed
    # above), drawn as the corresponding pieces of L_+-

    tlo, thi = extrema(tco.(img[1]))
    Cimg = filter(c -> tlo <= tco(c) <= thi, C)
    lines!(ax1, [c[1] for c in Cimg], [c[2] for c in Cimg], color=(bl, 0.75), linewidth=10)
    lines!(ax1, [-c[1] for c in Cimg], [-c[2] for c in Cimg], color=(og, 0.75), linewidth=10)

    # W^s(0), the points p*, M(p*), w_+-, and the labels

    lines!(ax1, P2.(wsc), color=:black, linestyle=:dot, linewidth=3)
    scatter!(ax1, [pstar[1], -pstar[1]], [pstar[2], -pstar[2]], color=:black, markersize=16)
    scatter!(ax1, [wplus[1], -wplus[1]], [wplus[2], -wplus[2]], color=pu, markersize=18)
    text!(ax1, 3.75, 1.9, text=L"\mathcal{L}_+", fontsize=fsz, color=bl, align=(:left, :center))
    text!(ax1, -3.75, -1.9, text=L"\mathcal{L}_-", fontsize=fsz, color=og, align=(:right, :center))
    text!(ax1, P2(inP(Bw, 0.0)) + Point2f(-0.15, 0.0), text=L"H_+", fontsize=fsz, color=bl, align=(:right, :center))
    text!(ax1, -1.3, -0.65, text=L"H_-", fontsize=fsz, color=og, align=(:center, :center))
    text!(ax1, wplus[1] + 0.15, wplus[2], text=L"w_+", fontsize=fsz, color=pu, align=(:left, :center))
    text!(ax1, -wplus[1] - 0.15, -wplus[2], text=L"w_-", fontsize=fsz, color=pu, align=(:right, :center))
    text!(ax1, 0.6, -0.25, text=L"W^s(0)", fontsize=fsz - 6, align=(:center, :top))
    limits!(ax1, -4.6, 4.6, -3.0, 3.0)

    #
    # (b) The return map in the coordinate t, with the square [-Bw, Bw]^2
    #     corresponding to the parallelogram
    #

    ax2 = Axis(fig[1, 2], xlabel=L"t", ylabel=L"t \text{ of the return point}", aspect=DataAspect(),
               title=L"\text{(b) in the coordinate } t", titlesize=fsz, xlabelsize=fsz, ylabelsize=fsz,
               xticklabelsize=fsz - 6, yticklabelsize=fsz - 6)

    # The window in the coordinate t, drawn as in (c) (plain yellow, not
    # split into the halves H_+-)

    poly!(ax2, Rect2f(-Bw, -Bw, 2Bw, 2Bw), color=(:gold, 0.25), strokecolor=gd, strokewidth=1.5)
    lines!(ax2, [-3.0, 3.0], [-3.0, 3.0], color=:gray50, linestyle=:dash)
    vlines!(ax2, [0.0], color=:black, linestyle=:dot, linewidth=2)

    # The branches, colored by the curve they land on. The data of L_+
    # are drawn thick, the data of L_- = M(L_+) thin and dashed on top

    lines!(ax2, tP[tP .> 0], tQ[tP .> 0], color=bl, linewidth=7)
    lines!(ax2, tP[tP .< 0], tQ[tP .< 0], color=og, linewidth=7)
    for sel in (tP .> 0, tP .< 0)
        lines!(ax2, -tP[sel], -tQ[sel], color=:black, linewidth=1.5, linestyle=:dash)
    end
    scatter!(ax2, [0.0, 0.0], [tco(wplus), -tco(wplus)], color=pu, markersize=18)
    text!(ax2, 0.12, tco(wplus), text=L"t(w_+)", fontsize=fsz - 2, color=pu, align=(:left, :center))
    text!(ax2, -0.12, -tco(wplus), text=L"t(w_-)", fontsize=fsz - 2, color=pu, align=(:right, :center))
    limits!(ax2, -2.7, 2.7, -3.0, 3.0)

    #
    # (c) The folded map ell (with M factored out)
    #

    ax3 = Axis(fig[1, 3], xlabel=L"\text{label } y \text{ on } \mathcal{L}_+", ylabel=L"\text{label of the return point}", aspect=DataAspect(),
               title=L"\text{(c) folded map } \ell", titlesize=fsz, xlabelsize=fsz, ylabelsize=fsz,
               xticklabelsize=fsz - 6, yticklabelsize=fsz - 6)
    poly!(ax3, Rect2f(ya, ya, yb - ya, yb - ya), color=(:gold, 0.25), strokecolor=gd, strokewidth=1.5)
    lines!(ax3, [-2.4, 1.5], [-2.4, 1.5], color=:gray50, linestyle=:dash)
    vlines!(ax3, [ya, yb], color=gd, linestyle=:dash)
    hlines!(ax3, [ya, yb], color=gd, linestyle=:dash)
    vlines!(ax3, [ystar], color=:black, linestyle=:dot, linewidth=2)
    lines!(ax3, collect(yr), fr, color=bl, linewidth=4)
    lines!(ax3, collect(yl), gl, color=og, linewidth=4)
    scatter!(ax3, [ystar], [wplus[2]], color=pu, markersize=18)
    text!(ax3, ystar + 0.08, wplus[2] + 0.04, text=L"w_+", fontsize=fsz - 2, color=pu, align=(:left, :bottom))
    text!(ax3, ystar + 0.05, 3.05, text=L"y^* \ (W^s(0))", fontsize=fsz - 4, align=(:left, :top))
    text!(ax3, 1.0, 2.0, text=L"\text{to } \mathcal{L}_+", fontsize=fsz - 4, color=bl, align=(:right, :bottom))
    text!(ax3, -2.3, 1.95, text=L"\text{to } \mathcal{L}_-", fontsize=fsz - 4, color=og, align=(:left, :bottom))
    limits!(ax3, -2.4, 1.5, -2.6, 3.1)

    # Layout: Panel (a) is the key panel

    colsize!(fig.layout, 1, Relative(0.40))    # panel (a) is the key panel
    colgap!(fig.layout, 50)
    save(joinpath(OUT, "dyn_lorenzmap.png"), fig, px_per_unit=1.5)
    save(joinpath(OUT, "dyn_lorenzmap.pdf"), fig)
end

# The covering slacks of the window, and the limit point w_+

@printf("y* = %.6f; covering slacks: ya - f(y*+) = %.3f, f(yb) - yb = %.3f, g(ya) - yb = %.3f, ya - g(y*-) = %.3f\n",
        ystar, ya - land(ystar + 1e-7), land(yb) - yb, -land(ya) - yb, ya + land(ystar - 1e-7))
@printf("w_+ = (%.4f, %.4f), label of the limit ell(y*+) = %.4f\n", wplus[1], wplus[2], land(ystar + 1e-7))
println("dynamics figures written to ", OUT)

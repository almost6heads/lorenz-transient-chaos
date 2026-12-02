# Computer-assisted proof of Lorenz-like chaos for r = 18: Code and data

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24731175.svg)](https://doi.org/10.5281/zenodo.24731175)

This repository contains everything needed to reproduce the computer-assisted part (Section 5) of the paper

> Marian Mrozek, Roman Srzednicki, and Thomas Wanner,
> *On detecting periodic orbits and Lorenz-like chaotic dynamics*,
> preprint, [arXiv:2612.02185](https://arxiv.org/abs/2612.02185) [math.DS], 2026.

That part shows that the Lorenz system

    x' = σ(y − x),   y' = x(r − z) − y,   z' = xy − bz,      σ = 10, b = 8/3, r = 18,

has a Lorenz block, which yields periodic orbits for all periodic symbol sequences and a semiconjugacy to the full
shift on two symbols (Theorem 5.6 of the paper).

<p align="center">
  <img src="print3d/photo_lorenz_block.jpg" width="600"
       alt="3D print of the Lorenz block for r = 18, colored by segments">
  <br>
  <em>A multicolor 3D print of the Lorenz block, colored by segments (see <a href="print3d/"><code>print3d/</code></a>).</em>
</p>

Theorem, lemma, remark, section and figure numbers in this repository refer to the version of the paper of
December 2026.

## Installation

1. **Install Julia.** The code was developed and tested with Julia 1.13.1, and other versions are untested. The
   easiest way to install Julia is the version manager `juliaup`, see <https://julialang.org/downloads/>. On macOS and
   Linux, for example:

       curl -fsSL https://install.julialang.org | sh
       juliaup add 1.13.1
       juliaup default 1.13.1

2. **Get the code.** Download or clone this repository, and open a terminal in its top folder. All commands below
   are run from there.

3. **Install the packages.** The packages and their exact versions are fixed in `Project.toml` and `Manifest.toml`.
   Install them once with

       julia --project=. -e 'using Pkg; Pkg.instantiate()'

   This downloads and precompiles all dependencies and takes a few minutes the first time.

## Running

    # Unit tests, a few seconds
    julia --project=. test/runtests.jl

    # The proof, about 10 minutes with 4 threads
    # (writes data/validation_report.txt)
    julia --project=. -t 4 validate.jl

    # Conley indices (Remark 5.8), about 70 seconds, 6.5 GB of memory
    julia --project=. -t 4 --heap-size-hint=6G blockindex.jl

    # Block figures, about 30 seconds (writes figures/blk_*.png)
    julia --project=. visualize.jl

    # Dynamics figures, about 1 minute (writes figures/dyn_*.pdf, .png)
    julia --project=. -t 4 visualize_dynamics.jl

    # Optional: Rebuild the block, about 30 seconds
    julia --project=. -t 4 construct/build_block.jl

The option `-t 4` runs Julia with four threads. Use the number of cores of your computer instead, or `-t auto`. The
option `--project=.` makes Julia use the package versions of this repository.

`validate.jl` prints one line per verified statement and ends with `RESULT: ALL HYPOTHESES VERIFIED` (exit code 0) or
`VERIFICATION FAILED` (exit code 1). The reports `data/validation_report.txt` and `data/blockindex_report.txt` in this
repository were produced by `validate.jl` and `blockindex.jl` on the block of the paper, so a new run can be compared
with them. The groups (P1)–(P5) are the items (P1)–(P5) of Section 5.4 of the paper:

* (P1) Cell complex and embedding: Cell Jacobians, consistent orientation, face multiplicities, vertex links (all
  vertices lie on the boundary), connected boundary, injective faces, and the pairwise separation of the boundary
  faces (Lemma 5.2). In addition, the product structure of the tubes used in the proof of Lemma 5.3 (every prism of
  slab a joins the grid points (a, j, ν) and (a+1, j, ν), with the same triangle pattern on all slices).
* (P2) Block conditions (Lemma 5.1) for C, L_1..L_4, R_1..R_4, all consecutive unions and the whole block. Each
  configuration is also checked to be a 3-manifold with connected boundary, and to have no exit (entrance) points
  outside its exit (entrance) faces. The exit/entrance type of every face of every tube segment is checked face by face
  (u-sides and out-slice exit, s-sides and in-slice entrance, Lemma 5.3). As an additional consistency check, which the
  proof does not need (the cover blocks are blocks by Lemma 4.3 of the paper), the same is verified for B_L = C + T_L,
  B_R = C + T_R and the loop union of the word LR in the two-sheet cover.
* (P3) Empty invariant parts (Proposition 5.5).
* (P4) Proper pairs: Vertex classes on the glued slices and vertex-set intersections of all segments. All 18 slice
  vertices are external tangencies of the segment before the slice. In the segment after it, the 4 vertices of the
  u-edges are external tangencies and the other 14 are entrance points.
* (P5) The exit set of the chamber and the transfer signs (Lemma 5.4): The exit faces of C on slice 0 are exactly the
  16 triangles of the departure band, and the entrance faces of C on the last slice are exactly the 16 triangles of
  the arrival band. After removing a departure band exactly two components remain, and the u-edges are edges of its
  faces. The transfer signs use only the tube grids and the exact face types. The FACETAGS of the data
  file are only used for the lines marked "descriptive", which report which parts of the chamber form the components
  and are not used in the proof.

## Files

| file | content |
|---|---|
| `data/lorenz_block_r18.txt` | the block used in the paper: 130440 vertices, 151041 cells (102400 prisms, 48641 tetrahedra). SHA-256 `601938da4525354115c84b2471aba291b905db8fed826e4cd733cbeb280fb291` |
| `data/validation_report.txt`, `data/validate_run.log` | report and console output of `validate.jl` for the block of the paper |
| `data/blockindex_report.txt` | report of `blockindex.jl` for the block of the paper |
| `data/rebuilt/` | a block rebuilt by `construct/build_block.jl`, with its validation report and log (see "Notes" below) |
| `validate.jl` | **the proof computations**: Exact verification of all hypotheses (writes `data/validation_report.txt`) |
| `blockindex.jl` | not part of the proof: Integral homology of B, B^-, B^+ and of the pair (B, B^-) (the homology Conley index) for the whole block and the loop blocks B_L, B_LR, B_LLR (Remark 5.8), writes `data/blockindex_report.txt` |
| `visualize.jl` | figures of the block (`figures/blk_*.png`), including `blk_bottom.png` (how the departure bands leave the junction, and the gap G_b) |
| `visualize_dynamics.jl` | figures of the dynamical background (`figures/dyn_*.png`): Orbits, the one-dimensional Lorenz map and the window |
| `construct/build_block.jl` | construction of the block from scratch (tubes, chamber, TetGen), following Sections 5.1 and 5.2 of the paper |
| `src/ExactTransversality.jl` | general module: Exact (rational) verification of block conditions for complexes of tetrahedra and ruled prisms |
| `src/LorenzBlock.jl` | reading the data file, and the segments, consecutive unions and cover blocks used in the proof |
| `construct/src/*.jl` | construction modules: `LorenzTools` (flow, periodic orbits), `LoopMesh` (section, invariant curve, tubes), `Chamber`, `Chamber2` (junction chamber) |
| `test/runtests.jl` | unit tests of `ExactTransversality`, including negative tests (tangential faces, reflex edges, pass-through and degenerate vertex cones, pinched vertices, folded cells and patches, intersecting faces, Bernstein subdivision) |
| `print3d/` | OpenSCAD models of the block for multicolor 3D printing (full block colored by exit/entrance faces, junction with stubs, full block colored by segments), STL parts, a photo of a print, and a README with instructions |

The folder `figures/` is created by the two visualization scripts and is not part of the repository.

## The data file

Plain text. Coordinates are written as the shortest decimal strings that round-trip to the Float64 values. The block
is *defined* by these Float64 numbers, which are converted to rationals exactly. Sections:

* `PARAMS` … `END`: Construction parameters (I = 3200 slabs, J = 8 label strips, K = 1 layer, s-offset h0 = 0.2, window
  [ya, yb] = [−1.62, 0.668], e_hi = 0.15, chamber rows Lc = 80, correction profile `equalize`, β = 0.4, nAu = 4).
* `VERTICES n`: Followed by n lines `x y z`.
* `CELLS m`: Followed by m lines `kind tag slab v1 … vk`, with `kind` ∈ {`prism`, `tet`} and `tag` ∈ {`L`, `R`, `C`}. `slab` is the
  slab index a (cell between the slices a and a+1) for tube cells and −1 for chamber cells. Prism vertices are
  (A1, A2, A3, B1, B2, B3), with the triangle A on slice a, the triangle B on slice a+1, and A_i joined to B_i. The prism
  is the ruled solid P(β, w) = (1−w) Σ β_i A_i + w Σ β_i B_i.
* `TUBEL I1 I2 I3`, `TUBER …`: Vertex ids of the tube grids. Line a+1 lists the ids of slice a for (b, c) = (0,0),
  (1,0), …, (J,0), (0,1), …, (J,1). Here b is the label index (called j in the paper, where b = 0 and b = J are
  the u-edges) and c the layer (called ν in the paper, where c = 0, 1 are the two s-sides).
* `FACETAGS n`: Boundary triangles of the chamber (sorted vertex ids) with their part: `C_top_band` (A_L, A_R),
  `C_top_free` (G_t), `C_bottom_band` (D_L, D_R), `C_bottom_free` (G_b), `C_wall` (W_1, W_2), `C_cap` (the caps Ξ_± of the paper).

## Notes

* All verification is done in exact rational arithmetic (`Rational{BigInt}`): Bernstein coefficients for the sign of
  the flux on faces and edges, exact linear algebra for vertex cones, exactly checked separating planes. No
  floating-point evaluation enters a verified statement. Floating point is only used to *find* candidate separating
  planes, which are then checked exactly.
* TetGen is not deterministic. A block rebuilt by `construct/build_block.jl` has different chamber tetrahedra and must be
  validated again: `julia --project=. -t 4 validate.jl data/rebuilt/lorenz_block_r18_rebuilt.txt`. A block rebuilt this
  way passed the full validation (`data/rebuilt/`). By default, `construct/build_block.jl` overwrites
  `data/rebuilt/lorenz_block_r18_rebuilt.txt`. To keep that file, give another output file as its argument.
* The construction is tuned for r = 18. The same construction does not produce a valid block at r = 16 or r = 20
  without retuning the chamber, and the validator detects this.
* The optional block construction (`construct/build_block.jl`) uses the mesh generator TetGen through the Julia package
  TetGen.jl. TetGen itself is distributed under its own license (AGPL), which is not affected by the license of this
  repository. The proof (`validate.jl`) does not use TetGen.

## How to cite

If you use this code or data, please cite the paper:

    @article{mrozek:etal:p26a,
       author = {Marian Mrozek and Roman Srzednicki and Thomas Wanner},
       title = {On detecting periodic orbits and {L}orenz-like chaotic dynamics},
       journal = {Submitted for publication},
       note = {arXiv:2612.02185 [math.DS]},
       year = 2026
       }

The code and data are archived on Zenodo. To cite the software itself, use the DOI of the version you used. Version
v1.0.0, which accompanies the submitted paper, has the DOI
[10.5281/zenodo.24731176](https://doi.org/10.5281/zenodo.24731176):

    @software{mrozek:etal:zenodo26,
       author = {Marian Mrozek and Roman Srzednicki and Thomas Wanner},
       title = {Computer-assisted proof of {L}orenz-like chaos for $r = 18$: Code and data},
       version = {v1.0.0},
       publisher = {Zenodo},
       year = 2026,
       doi = {10.5281/zenodo.24731176}
       }

The DOI [10.5281/zenodo.24731175](https://doi.org/10.5281/zenodo.24731175) always refers to the latest version.

## License

The code and data in this repository are released under the MIT License, see [`LICENSE`](LICENSE).

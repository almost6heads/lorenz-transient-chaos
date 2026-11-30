# 3D-printable models of the Lorenz block (r = 18)

Three OpenSCAD models of the block of the paper (data: `../data/lorenz_block_r18.txt`), for multicolor printing:

| file | content | default scale | size (x × y × z) |
|---|---|---|---|
| `lorenz_block_full.scad` | the complete block: Junction C and both wings L_1..L_4, R_1..R_4 | 5 mm per unit | about 136 × 168 × 133 mm |
| `lorenz_block_junction.scad` | the junction C with four stubs: Beginnings of L_1, R_1 (departing) and ends of L_4, R_4 (arriving) | 10 mm per unit | about 111 × 63 × 177 mm |
| `lorenz_block_segments.scad` | the complete block, one color per segment (C, L_1..L_4, R_1..R_4), the transitions between segments black | 5 mm per unit | about 136 × 168 × 133 mm |

<p align="center">
  <img src="photo_lorenz_block.jpg" width="600"
       alt="3D print of the Lorenz block for r = 18, colored by segments">
  <br>
  <em>A print of model 3 (colored by segments). The filaments differ from the colors in the table below.</em>
</p>

## Colors (models 1 and 2)

* **magenta** `#E0009A`: Exit faces. These are the u-sides of the tubes (thin bands along the tube edges), the caps
  Ξ_± of the junction, and the bottom strip G_b.
* **green** `#3CB043`: Entrance faces. These are the s-sides of the tubes (the broad faces), the walls W_1, W_2 of the
  junction, and the top strip G_t.
* **yellow** `#FFD000`: Seams, i.e. short rings around the tubes where two segments meet:
  * Model 1: At the cuts between L_k and L_{k+1}, and where the wings meet the junction.
  * Model 2: Where the stubs meet the junction.

In model 2 the cut ends of the stubs are colored as if each stub were a segment on its own. The departing stubs
(L_1, R_1) end in an exit face (magenta), the arriving stubs (L_4, R_4) in an entrance face (green).

Each color is a **separate closed solid**. The three solids do not overlap and together form the model, so a
multicolor slicer can assign one filament to each.

## Colors (model 3)

Model 3 has the same geometry and sampling as model 1, but it shows the decomposition of the block into segments
instead of the exit and entrance sets. It consists of ten separate closed solids:

| part | color | part | color |
|---|---|---|---|
| `C` (junction) | light gray `#BDBDBD` | `seam` (transitions) | black `#1A1A1A` |
| `L1` | blue `#1F78B5` | `R1` | orange `#D95E00` |
| `L2` | light blue `#66B3E6` | `R2` | light orange `#FCAD4D` |
| `L3` | teal `#1A9E78` | `R3` | red `#CC3333` |
| `L4` | purple `#8C66BF` | `R4` | olive `#A68C26` |

The segment colors are those of Figure 11 of the paper (`figures/blk_overview_segments.png` in the top folder, produced by `visualize.jl`). Only C is lighter
(in the figure it is dark gray, which is hard to tell from the black seams in print). The seams are short rings around the tubes (16 slices on either side of a cut) at all eight
transitions: L_1|L_2, L_2|L_3, L_3|L_4, the same for R, and where the four tubes meet the junction (L_4 → C → L_1,
R_4 → C → R_1, i.e. at the bands A_L, D_L, A_R, D_R). A seam replaces the ends of the two segments it joins. The
junction itself is one solid. Its contact faces with the tubes are the four bands.

Ten filaments are more than most printers hold. In the slicer, any parts can share a filament. Two natural choices:
* 6 colors: L_k and R_k = M(L_k) get the same filament (the pairs are mirror images, so the picture stays readable).
* 3 colors: All L parts get one filament, all R parts another, plus black for C and the seams (or C in a fourth color).

## Export (one STL per color)

From this folder (the STLs are already provided in `stl/`):

    for m in full junction; do for p in exit entry seam; do
      openscad --backend=manifold -D "part=\"$p\"" -o stl/lorenz_block_${m}_${p}.stl lorenz_block_${m}.scad
    done; done
    for p in C L1 L2 L3 L4 R1 R2 R3 R4 seam; do
      openscad --backend=manifold -D "part=\"$p\"" -o stl/lorenz_block_segments_${p}.stl lorenz_block_segments.scad
    done

All exported STLs are closed and consistently oriented (every directed edge occurs once, its reverse once).

`--backend=manifold` is needed: The colored skin of the junction is computed by CSG (see below), which is very slow
with the old CGAL backend. Open a model in the OpenSCAD GUI with `part = "all"` for a colored preview (F5), or render
it (F6).

## Printing (Snapmaker Luban, Orca and similar)

1. Import the STLs of one model (three for models 1 and 2, ten for model 3) **together**, as one multi-part object. They share one coordinate frame, so do
   not center or move them individually.
2. Assign a filament (extruder) to each part: Exit magenta, entry green, seam yellow (models 1, 2). For model 3,
   see the table above.
3. The block is a thin, curved ribbon. The tubes are 4 mm thick in all three models (see "Thickness" below). Supports
   are needed, and tree supports work best.
   * Models 1 and 3: Print lying on the side of one loop.
   * Model 2: Print upright, standing on the departing stubs.

## Thickness

The true thickness of the tubes (in the stable direction) is 0.4 units, i.e. 2 mm at 5 mm per unit, which is too thin
to print well. Models 1 and 3 are therefore **thickened to 4 mm** (factor 2 in the thickness direction only): Every
tube cross-section is stretched about its mid-surface, and the surface of the junction follows smoothly (its walls move
outward like the s-sides of the tubes, the caps widen accordingly). Center surfaces and widths of the tubes and the shape
of the junction in the other directions are unchanged. Model 2 (10 mm per unit) has the true thickness, already 4 mm.
These are printing models only. The block of the paper (`../data/lorenz_block_r18.txt`) is not changed.

To choose another thickness, regenerate with `julia --project=. print3d/make_scad.jl thick=<mm>` from the top folder of
this repository, and re-export the STLs. The option `thick=0` gives the true geometry.

## Size

To change the size, edit `scale_mm` in the `.scad` file. The skin depth of the junction (0.8 mm) and the widths of the
bands and seams scale with it, and so does the (exaggerated) thickness. To keep the skin at 0.8 mm or the thickness
at 4 mm, regenerate with `make_scad.jl` instead.

## How the models are built (`make_scad.jl`)

Run from the top folder of this repository with `julia --project=. print3d/make_scad.jl` (all models), or name the models to write, e.g.
`julia --project=. print3d/make_scad.jl segments` (choices: `full`, `junction`, `segments`).

* **Tubes.**
  * Every 16th slice is used (every 8th for the stubs). The curvature is smooth, so nothing visible is lost.
  * Each slab between two sampled slices is cut into hexahedral cells along the label direction. The outermost
    30 % (25 % in model 2) of the first and last label strip forms the magenta exit band. The rest is green.
  * Slabs within 16 slices of a cut are yellow.
* **Junction.**
  * The TetGen tetrahedra of the junction are very thin, so they cannot carry the colors. Instead, the exit regions
    of the junction's boundary (caps and G_b) are offset inward by 0.8 mm along the vertex normals, which gives
    closed shells.
  * The magenta part of the junction is (junction ∩ shells), the green part is (junction minus shells). OpenSCAD
    computes both by CSG.
* **Model 3.** Tube cells as in model 1, colored by the segment of their slab (`SEGMENTS` in `../src/LorenzBlock.jl`:
  Slabs 0–1216, 1217–2142, 2143–3074, 3075–3199, mirrored for R). The cells within 16 slices of a cut form the seams.
  The junction is the closed boundary surface of its tetrahedra, no CSG.
* **Faces.** Each part is written as an OpenSCAD `polyhedron` (outward oriented, faces clockwise from outside).

These are visualizations, not part of the proof. The coarser sampling of the tubes is a faithful picture of the
verified block, not the verified block itself.

# V2.5 mathematical data flow

This document describes the existing implementation. It does not imply that every module is jointly optimized.

## 1. Per-view observations and depth

For each RGB view `I_v`, Qwen returns semantic detections `o_vj = (category, box, visibility, description)`. SAM 3 takes an image and a Qwen box and returns an instance mask `M_vj`. UniDepthV2 estimates per-pixel depth `Dᵁ_v(u)` and confidence. VGGT estimates intrinsics `K_v`, world-to-camera transform `T_cw,v`, depth `Dⱽ_v`, and world point maps `P_v` from multiple views. VGGT point coordinates retain an arbitrary global scale unless a separate metric observation is supplied.

For a pixel `u = (x,y,1)ᵀ`, camera-space back-projection is

```text
X_c = D(u) K⁻¹ u
X_w = T_cw⁻¹ X_c
```

Image resize or padding is represented by an affine transform `A`; intrinsics are mapped between image coordinate systems by `K_original = A⁻¹ K_network`.

## 2. Cross-view identity and visible cuboids

Each detection creates an observation. The current matcher combines geometry, point overlap, local features, appearance, shape, visibility, and semantic compatibility:

```text
S_ij = 0.33 g_ij + 0.23 o_ij + 0.20 f_ij + 0.10 a_ij
     + 0.05 q_ij + 0.06 v_ij + 0.03 s_ij
```

The current implementation clusters observations into `physical_object_id` values, then estimates visible-surface axes and extents. Horizontal PCA provides candidate L/W directions; vertical extent gives H. These are observed-surface cuboids and may not represent the hidden full furniture volume.

## 3. Relative and metric dimensions

Let `r_ik` be a V2.1 relative extent for object `i`, axis `k`, and let `s` be the estimated metres per VGGT unit. Conversion is

```text
d_ik = s r_ik
```

The room-anchor route compares measured room dimensions `D_j` with recovered room extents `R_j` in log scale:

```text
α̂ = argmin_α Σ_j w_j ρ(α + log R_j − log D_j)
ŝ = exp(α̂)
```

The selected route, supporting anchors, residuals, and uncertainty are stored with the output. An unavailable relative edge remains null. An unavailable absolute scale is not inferred from furniture measurements.

## 4. Current non-equivalences

The pipeline contains local camera pose refinement and post-hoc projection diagnostics, but no global optimizer jointly updating all cameras, objects, and pixels. Qwen currently supplies semantic/image observations rather than iterative 3D corrections. The code fuses observed points but does not implement matrix/tensor completion or synthesize unobserved surfaces. The metric workflow adds estimates to frozen cuboids; it does not change their centers or orientations.

# Replacement Composite

**Replacement Composite** (`FilmComp/Composite`) matches a render's color, tone, sharpness, and black level to the plate. It fits the matte to the new subject's edges and fills gaps from neighboring frames. Choose `per frame`, `whole shot`, or `full frame`. Leave `grain` at `0` if **Film Grain Match** follows. Otherwise, `1.0` adds the measured grain. Try [08b with saved masks](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#08b-composite-with-saved-masks), [08 with tracking](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#08-composite-a-replacement-render), or [05 with generation](https://github.com/bardisty/comfyui-filmcomp/blob/main/README.md#05-replace-a-person).

Both **Replacement Composite** and **Detail Composite** accept `holdout_frames`. Enter frames and inclusive ranges counted from zero, such as `12, 47-55, 96-105`, to preserve the original input, or leave the field empty for a continuous blend. `holdout_fade` adds transition frames outside each range. **Replacement Composite** sets the matte to zero during a holdout. For a face pass, use the body composite as the original so turns retain the actor's hat and hair.

## Inputs

- **original** (IMAGE). The source footage at full resolution.
- **generated** (IMAGE). The replacement render; resized to the original if smaller.
- **original_mask** (MASK). The person being replaced, in the original (SAM3 track).
- **generated_mask** (MASK, optional). The new person in the generated video (SAM3 'person' is the reliable prompt; 'man' can miss most of the body). Only pieces touching the original person, within search_radius, are used, so bystanders are ignored.
- **original_props_mask** (MASK, optional). Objects the original person holds or wears (SAM3 'bottle', 'bag', ...). Without it they stay visible from the footage next to the new person's copy. Only the parts within search_radius of the original person are used.
- **exclude_mask** (MASK, optional). Other people in the original (e.g. Pick Tracked Person's 'others' from a SAM3 'person' track). They always stay the real footage, except where the new person covers them.
- **clean_plate** (IMAGE, optional). The footage with the original person removed (Temporal Clean Plate). Wherever the original person stood but the new one doesn't, this is shown instead of the render's background (needs edge: snap to the render).
- **clean_plate_valid** (MASK, optional). Where the clean plate is real (Temporal Clean Plate's valid output); elsewhere the render is used.
- **local_match** (INT, default `32`). Local tone match (blur radius, px): the render is corrected toward the footage by their smoothed difference on the background both show, so the band around the person blends in. 0 = off.
- **original_grow** (INT, default `6`). Extra growth of the area only the original person covered, beyond the feather (which is always kept outside them so they can't show through the soft edge). The new person's mask uses grow.
- **grow** (INT, default `12`). Pixels the combined mask is grown, at the original resolution.
- **feather** (INT, default `10`). Edge softness (gaussian sigma, pixels).
- **search_radius** (INT, default `160`). How far around the original person the generated person's mask may reach (the new person can be taller or wider). Generated-mask pixels further away are ignored.
- **matte** (COMBO, default `per frame`). per frame: the cutout follows the person frame by frame. whole shot: one fixed area (every frame's mask combined) for the whole shot, so no cutout edge moves over the background. Best for close-ups, where the person sweeps through much of the frame and the background is soft. full frame: the whole render, no cutout at all (still color-matched to the footage).
- **temporal_radius** (INT, default `1`). Each frame's mask also covers its neighbors' (+-frames), hiding mask flicker.
- **snap_paste** (BOOLEAN, off by default). For a paste without generated_mask (head render): cut the pasted frames along their own outline of the masked part together with the outline underneath (original_mask snapped in `generated` and in `original`), instead of a grown, feathered mask. Everything inside comes from the paste alone (no doubled features from blending two renders) and its own background stays out (no ring). Uses edge_radius and edge_blur.
- **shrink** (INT, default `0`). For a paste without generated_mask: with snap_paste, cut this many px inside the paste's own outline (its outermost rim stays out). Otherwise shrink the original_mask by this many px first, so the blend happens inside it. Use it when the pasted frames have a different background (a separate render): the outline then stays from the frames underneath and no ring of other background shows.
- **tone_lock** (FLOAT, default `0.0`). For a detail pass (no generated_mask): take only the fine detail from the refined frames and keep the broad light and shading of `original` (blur sigma, px, separating the two). A refine re-renders the face every frame and its brightness drifts, which flickers; the composite underneath follows the film's light. 0 = off; ~6 for a face about 200 px tall.
- **match_smoothing** (INT, default `4`). The color and tone match is measured on the background around the person, which changes as they and others move; smoothing it over this many frames (gaussian sigma) stops the person's brightness pumping from frame to frame. 0 = per frame.
- **color_match** (BOOLEAN, on by default). Match the generated layer's per-channel mean/contrast to the plate in a ring around the person, where both show the same background.
- **grain** (FLOAT, default `0.0`). Grain added to the generated layer. 0 = none, for Film Grain Match to add at the end. 1.0 matches the footage's measured grain: use it when Film Grain Match doesn't run after this node.
- **edge** (COMBO, default `snap to the render`). How the new person's outline is cut from the render (needs generated_mask; per frame matte). snap to the render: the mask is snapped to his real edges in the render (guided filter), so the footage runs right up to his hair and clothes. grow and feather: the mask grown by `grow` and blurred by `feather`. Where the original person stood, the area is always grown and feathered so they can't show.
- **edge_blur** (FLOAT, default `1.0`). snap to the render: softness of the new person's outline (gaussian sigma, px). Old film edges are soft; raise it if the outline looks cut out.
- **edge_radius** (INT, default `12`). snap to the render: how far (px) the outline may move from SAM3's mask to the edge in the render.
- **remnant_cleanup** (BOOLEAN, on by default). Renders sometimes keep bits of the original person around the new one (a strand of hair, a sliver of the old outline): render pixels where the original person stood that still match the footage there. These are filled from the render's own background next to them (needs edge: snap to the render).
- **limit_mask** (MASK, optional). The paste never reaches outside this mask (snapped to the edges in `original`). For a detail pass: the new person's mask from the render, so the refined crop can't replace the background around his head.
- **revealed_background** (COMBO, default `render`). What shows where the original person stood but the new one doesn't. render: the render's own background, which differs a little from the footage in texture and moves with the person, so it can read as an outline. footage: the footage's real background, brought in from the frames before and after along the camera's motion (optical flow; works for pans and tracking shots; needs edge: snap to the render). Background never uncovered within reveal_search frames stays the render's.
- **reveal_search** (INT, default `48`). revealed_background footage: how many frames before and after are searched for each covered pixel.
- **reveal_frames** (INT, default `2`). revealed_background footage: frames averaged per pixel (the grain this removes is added back). 1 is the sharpest, but its grain stays frozen while the pixel is covered.
- **black_match** (FLOAT, default `0.0`). Brings the new person's darkest tones (hair, dark clothes) to the footage's black level and tint around them. Renders often have lifted, neutral blacks where film has deep, warm ones, which makes the person look pasted in. Only shadows change. 0 = off, 1 = full match (needs generated_mask).
- **detail_match** (BOOLEAN, on by default). Match the render's sharpness to the footage, band by band (fine to coarse detail), measured on background both show. Renders and upscalers are crisper than old film, so an unmatched person looks cut out.
- **soften** (FLOAT, default `0.0`). Extra blur (gaussian sigma, px) on the render before it goes in, for footage softer than detail_match reaches (old film, defocus).
- **single_person** (BOOLEAN, on by default). Keep the original-person mask to one tracked person (the piece continuing from the previous frame), so a bystander the detector tags for a few frames isn't swapped.
- **seed** (INT, default `0`). Seed of the added grain.
- **holdout_frames** (STRING, empty by default). Keep the original on these frames, counted from 0, for example 12-19, 47. Leave empty to paste throughout.
- **holdout_fade** (INT, default `2`). Number of transition frames on either side of each holdout.

## Outputs

- **composite** (IMAGE). The footage with the new person in it.
- **mask** (MASK). The soft matte of what was pasted, per frame.

The [node reference](https://github.com/bardisty/comfyui-filmcomp/blob/main/docs/nodes.md) on GitHub covers every node, with screenshots.

"""World graph export and environment baking.

sky_bake owns worker scheduling; this module owns graph interpretation,
temporary Blender worlds, and the environment data stored in ExportContext.
"""
from __future__ import annotations

from contextlib import contextmanager
import time

import bpy

from . import material_export
from .export_context import ExportContext
from ._log import log as _emit


@contextmanager
def _temporary_world(name, *, source=None):
    """Remove a temporary world on success, early return, or any exception."""
    world = source.copy() if source is not None else bpy.data.worlds.new(name)
    try:
        world.name = name
        yield world
    finally:
        bpy.data.worlds.remove(world, do_unlink=True)


def _sun_dir_key(sky_node) -> str:
    """Compact, stable string for a Sky node's `sun_direction` vector (the
    authoritative sun position for PREETHAM / HOSEK_WILKIE). Empty string
    when the node has no such attribute (older builds), so those keys are
    unchanged."""
    d = getattr(sky_node, "sun_direction", None)
    if d is None:
        return ""
    return f"{d[0]:.4f},{d[1]:.4f},{d[2]:.4f}"


def _sky_node_cache_key(world, sky_node) -> str:
    """Stable key tying a baked envmap to (world, all Sky Texture controls).

    Anything that affects the rendered sky pixels participates in the key
    so a scene that flips `sun_elevation` or `turbidity` between renders
    re-bakes correctly.
    """
    return (
        f"__sky__{world.name}__{sky_node.sky_type}__1024x512__"
        f"se{sky_node.sun_elevation:.5f}_"
        f"sr{sky_node.sun_rotation:.5f}_"
        f"t{sky_node.turbidity:.4f}_"
        f"a{sky_node.altitude:.2f}_"
        f"ad{sky_node.air_density:.4f}_"
        f"dd{sky_node.aerosol_density:.4f}_"
        f"od{sky_node.ozone_density:.4f}_"
        f"sd{int(sky_node.sun_disc)}_"
        f"ss{sky_node.sun_size:.6f}_"
        f"si{sky_node.sun_intensity:.4f}_"
        f"ga{sky_node.ground_albedo:.4f}_"
        # sun_direction is authoritative for PREETHAM / HOSEK_WILKIE, so it
        # must participate or an animated sun (direction changing while the
        # stale sun_elevation stays put) would reuse the wrong bake.
        f"sdir{_sun_dir_key(sky_node)}"
    )


def _world_sky_node(world):
    """Return the ShaderNodeTexSky driving Background.Color, or None."""
    if world is None or not world.use_nodes or world.node_tree is None:
        return None
    out = world.node_tree.nodes.get("World Output")
    if out is None:
        out = next(
            (n for n in world.node_tree.nodes
             if n.bl_idname == "ShaderNodeOutputWorld"),
            None,
        )
    if out is None:
        return None
    surf = out.inputs.get("Surface")
    if surf is None or not surf.is_linked:
        return None
    bg = surf.links[0].from_node
    if bg.bl_idname != "ShaderNodeBackground":
        return None
    if bg.inputs["Strength"].is_linked:
        return None
    col = bg.inputs.get("Color")
    if col is None or not col.is_linked:
        return None
    src = col.links[0].from_node
    if src.bl_idname != "ShaderNodeTexSky":
        return None
    return src


def _world_generic_cache_key(world) -> str:
    """Cache key for a "bake the entire world" envmap. Used when
    `_export_world` can't recognise the world's shader graph (MixShader,
    nested colour math, etc.). The cache is cleared between renders so
    we just key on the world name — graph mutations within one render
    are unsupported anyway.
    """
    return f"__world_full__{world.name}__1024x512"


def _sky_node_alone_cache_key(world, sky_node) -> str:
    """Cache key for a per-Sky-node bake (a Sky Texture inside a
    MixShader, baked in isolation so option-A's Mixed envmap path can
    sample each layer at native resolution without paying for a
    combined-world bake)."""
    sun_rot = float(getattr(sky_node, "sun_rotation", 0.0))
    sun_elev = float(getattr(sky_node, "sun_elevation", 0.0))
    sun_size = float(getattr(sky_node, "sun_size", 0.0))
    sun_disc = bool(getattr(sky_node, "sun_disc", False))
    sky_type = getattr(sky_node, "sky_type", "?")
    # sun_direction is the authoritative sun position for PREETHAM /
    # HOSEK_WILKIE; without it two sunset skies differing only in direction
    # (identical stale sun_elevation) would collide on the same cached bake.
    return (f"__sky_alone__{world.name}__{sky_node.name}__{sky_type}__"
            f"{sun_rot}__{sun_elev}__{sun_size}__{sun_disc}__"
            f"{_sun_dir_key(sky_node)}__1024x512")


def _detect_mix_world_camera_ray_split(world):
    """Detect `MixShader(Background_a, Background_b, fac=Light Path.Is Camera Ray)`.

    This is the canonical archiviz idiom for separating a high-strength
    ambient lighting envmap from a low-strength backplate visible to
    the camera (and to specular reflections). The MixShader's factor is
    `is_camera_ray`, so:
      - fac=0 (non-camera rays: NEE / indirect / diffuse) → input 1 (lighting)
      - fac=1 (camera + specular-chain rays)              → input 2 (camera)

    Returns `(bg_lighting, bg_camera)` matching that mapping, or None
    if any of the topology requirements aren't met. The caller then
    bakes each branch separately.
    """
    if world is None or not world.use_nodes or world.node_tree is None:
        return None
    out = world.node_tree.nodes.get("World Output") or next(
        (n for n in world.node_tree.nodes
         if n.bl_idname == "ShaderNodeOutputWorld"),
        None,
    )
    if out is None:
        return None
    surf = out.inputs.get("Surface")
    if surf is None or not surf.is_linked:
        return None
    src = surf.links[0].from_node
    if src.bl_idname != "ShaderNodeMixShader":
        return None
    fac_sock = src.inputs[0]
    if not fac_sock.is_linked:
        return None
    fac_link = fac_sock.links[0]
    if fac_link.from_node.bl_idname != "ShaderNodeLightPath":
        return None
    if fac_link.from_socket.name != "Is Camera Ray":
        return None
    in1 = src.inputs[1]
    in2 = src.inputs[2]
    if not in1.is_linked or not in2.is_linked:
        return None
    bg_lighting = in1.links[0].from_node
    bg_camera = in2.links[0].from_node
    if bg_lighting.bl_idname != "ShaderNodeBackground":
        return None
    if bg_camera.bl_idname != "ShaderNodeBackground":
        return None
    return bg_lighting, bg_camera


def _world_branch_cache_key(world, branch_node, role: str) -> str:
    """Stable cache key for a Light-Path camera-ray-split branch bake.
    `role` is "lighting" or "camera" so the two halves stay distinct."""
    return f"__world_split__{world.name}__{role}__{branch_node.name}__2048x1024"


def _detect_mix_world(world):
    """If the world's Surface is `MixShader(Background, Background, fac=const)`,
    return `(bg_a, bg_b, fac)`. Otherwise None.

    Both Backgrounds must drive their Color from a recognised source
    (`ShaderNodeTexEnvironment` with an image, or `ShaderNodeTexSky`).
    Linked / non-foldable Mix factors fall through to None — the caller
    then takes the existing full-bake path.
    """
    if world is None or not world.use_nodes or world.node_tree is None:
        return None
    out = world.node_tree.nodes.get("World Output") or next(
        (n for n in world.node_tree.nodes
         if n.bl_idname == "ShaderNodeOutputWorld"),
        None,
    )
    if out is None:
        return None
    surf = out.inputs.get("Surface")
    if surf is None or not surf.is_linked:
        return None
    src = surf.links[0].from_node
    if src.bl_idname != "ShaderNodeMixShader":
        return None
    fac_sock = src.inputs[0]
    if fac_sock.is_linked:
        return None
    fac = float(fac_sock.default_value)
    in1 = src.inputs[1]
    in2 = src.inputs[2]
    if not in1.is_linked or not in2.is_linked:
        return None
    bg_a = in1.links[0].from_node
    bg_b = in2.links[0].from_node
    if bg_a.bl_idname != "ShaderNodeBackground":
        return None
    if bg_b.bl_idname != "ShaderNodeBackground":
        return None
    return bg_a, bg_b, fac


def _walk_world_for_sky_nodes(world):
    """Return every `ShaderNodeTexSky` reachable from the world's surface
    output. Used so the prebake step can render each Sky in isolation
    when it's wrapped inside a MixShader (pabellon's sunset world
    blends a Sky Texture with an HDRI backplate)."""
    if world is None or not world.use_nodes or world.node_tree is None:
        return []
    return [n for n in world.node_tree.nodes
            if n.bl_idname == "ShaderNodeTexSky"]


def _euler_xyz_to_matrix3(rx, ry, rz):
    """Compose a 3×3 row-major rotation matrix from intrinsic XYZ Euler
    angles (Blender's default for Mapping rotation). Matches
    `mathutils.Euler((rx,ry,rz), 'XYZ').to_matrix()`."""
    import math
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # R = Rz · Ry · Rx (intrinsic XYZ = Rx then Ry then Rz applied to vector)
    # Combined manually:
    m = [
        cy * cz,        sx * sy * cz - cx * sz,  cx * sy * cz + sx * sz,
        cy * sz,        sx * sy * sz + cx * cz,  cx * sy * sz - sx * cz,
        -sy,            sx * cy,                  cx * cy,
    ]
    return [float(v) for v in m]


_IDENTITY_3X3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]


def _mapping_rotation_matrix(mapping_node):
    """Extract a 3×3 row-major rotation matrix from a `ShaderNodeMapping`
    node, or identity if the node has any non-rotation transform we
    can't fold (location / non-unit scale)."""
    if mapping_node is None:
        return list(_IDENTITY_3X3)
    rot_sock = mapping_node.inputs.get("Rotation")
    if rot_sock is None:
        return list(_IDENTITY_3X3)
    rx, ry, rz = rot_sock.default_value
    return _euler_xyz_to_matrix3(float(rx), float(ry), float(rz))


def _try_export_layer_from_background(world, bg_node, writer, textures, *, context=None):
    """Convert one `ShaderNodeBackground` into the dict shape that
    `WorldDesc::Mixed.{a,b}` expects (texture id + 3×3 rotation +
    strength). Returns None when the background's source isn't one of
    the recognised options (TexEnvironment with image, TexSky cached)."""
    if context is None:
        context = ExportContext()
    strength_sock = bg_node.inputs.get("Strength")
    if strength_sock is not None and strength_sock.is_linked:
        # A linked Strength can't be folded into a constant — bail to
        # the full-bake path so the artist's animation still reads.
        return None
    strength = (float(strength_sock.default_value)
                if strength_sock is not None else 1.0)
    color_sock = bg_node.inputs.get("Color")
    if color_sock is None or not color_sock.is_linked:
        return None
    src = color_sock.links[0].from_node
    if src.bl_idname in ("ShaderNodeTexEnvironment", "ShaderNodeTexImage"):
        # Both nodes feed an image into the Color socket of a Background.
        # ShaderNodeTexEnvironment is always equirect-style (sphere
        # mapping); ShaderNodeTexImage carries an explicit `projection`
        # that drives a different direction → UV function. Pabellon's
        # sunset world routes a regular JPG photo through TexImage with
        # `projection='FLAT'`, which is fundamentally different from
        # equirect and must not be sampled as one.
        if src.image is None:
            return None
        # Walk back through an optional Mapping → TexCoord chain to
        # collect the rotation. Cycles Mapping (type='Point' default)
        # applies `R · v` to the input vector, so the kernel — which
        # also pre-multiplies the sample direction by `rotation` —
        # gets the same `R` we extract here. Non-unit scale and
        # non-zero location aren't representable as a 3×3 alone and
        # are silently ignored (rare on world-shader Mapping nodes).
        rotation = list(_IDENTITY_3X3)
        vec_sock = src.inputs.get("Vector")
        if vec_sock is not None and vec_sock.is_linked:
            mapping = vec_sock.links[0].from_node
            if mapping.bl_idname == "ShaderNodeMapping":
                rotation = _mapping_rotation_matrix(mapping)
        # Linear colorspace for HDRI assets that ship as EXR / HDR;
        # SRGB images get linearised at scene-load.
        colorspace = (
            "srgb" if src.image.colorspace_settings.name.lower().startswith("srgb")
            else "linear"
        )
        # Determine the projection mode we tell the host rasteriser.
        if src.bl_idname == "ShaderNodeTexEnvironment":
            env_proj = getattr(src, "projection", "EQUIRECTANGULAR")
            if env_proj == "EQUIRECTANGULAR":
                projection = "equirect"
            else:
                _emit(
                    f"[vibrt] warn: world {world.name!r}: TexEnvironment "
                    f"projection={env_proj!r} unsupported — falling back "
                    f"to equirect (image '{src.image.name}' will sample "
                    f"with a different mapping than Cycles)"
                )
                projection = "equirect"
            extension = "repeat"
        else:
            img_proj = getattr(src, "projection", "FLAT")
            proj_map = {
                "FLAT": "flat",
                # SPHERE / TUBE / BOX would need extra device-side code;
                # fall back to FLAT with a visible warning so the bug is
                # locatable rather than silently mis-sampling as equirect.
            }
            if img_proj not in proj_map:
                _emit(
                    f"[vibrt] warn: world {world.name!r}: TexImage "
                    f"projection={img_proj!r} unsupported — treating "
                    f"as FLAT (image '{src.image.name}' may render "
                    f"differently than Cycles)"
                )
            projection = proj_map.get(img_proj, "flat")
            ext_map = {"REPEAT": "repeat", "EXTEND": "extend", "CLIP": "clip"}
            ext_raw = getattr(src, "extension", "REPEAT")
            extension = ext_map.get(ext_raw, "repeat")
        tex_id = material_export.export_image_texture(
            src.image, writer, textures, colorspace=colorspace
        )
        return {
            "texture": int(tex_id),
            "rotation": rotation,
            "strength": strength,
            "projection": projection,
            "extension": extension,
        }
    if src.bl_idname == "ShaderNodeTexSky":
        key = _sky_node_alone_cache_key(world, src)
        baked = context.sky_maps.get(key)
        if baked is None:
            return None
        rgb, bw, bh, _sun = baked
        pb = material_export._PreBakedTexture(
            rgb=rgb, w=bw, h=bh, cache_key=key,
        )
        tex_id = material_export.export_image_texture(
            pb, writer, textures, colorspace="linear"
        )
        return {
            "texture": int(tex_id),
            "rotation": list(_IDENTITY_3X3),
            "strength": strength,
        }
    return None


def _try_export_mixed_world(world, mix_pat, writer, textures, lights_json, *, context=None):
    """Emit `WorldDesc::Mixed` for a world whose surface matches
    `MixShader(Background_a, Background_b, fac=const)`. Returns None
    when either layer can't be converted, so the caller falls back to
    the legacy combined-bake path."""
    if context is None:
        context = ExportContext()
    bg_a, bg_b, fac = mix_pat
    layer_a = _try_export_layer_from_background(world, bg_a, writer, textures, context=context)
    if layer_a is None:
        return None
    layer_b = _try_export_layer_from_background(world, bg_b, writer, textures, context=context)
    if layer_b is None:
        return None
    # Sun lights extracted from per-Sky bakes ride alongside the Mixed
    # envmap; their strength was already scaled by the Sky's
    # Background.Strength when extracted, so no further scaling here.
    if lights_json is not None:
        for bg in (bg_a, bg_b):
            color_sock = bg.inputs.get("Color")
            if color_sock is None or not color_sock.is_linked:
                continue
            src = color_sock.links[0].from_node
            if src.bl_idname != "ShaderNodeTexSky":
                continue
            key = _sky_node_alone_cache_key(world, src)
            baked = context.sky_maps.get(key)
            if baked is None:
                continue
            _rgb, _bw, _bh, sun_light = baked
            if sun_light is not None:
                lights_json.append(dict(sun_light))
    _emit(
        f"[vibrt] world {world.name!r}: emitting Mixed envmap "
        f"(a={'sky' if bg_a.inputs['Color'].links[0].from_node.bl_idname == 'ShaderNodeTexSky' else 'image'} "
        f"strength={layer_a['strength']:.2f}, "
        f"b={'sky' if bg_b.inputs['Color'].links[0].from_node.bl_idname == 'ShaderNodeTexSky' else 'image'} "
        f"strength={layer_b['strength']:.2f}, fac={fac:.3f})"
    )
    return {
        "type": "mixed",
        "a": layer_a,
        "b": layer_b,
        "fac": float(fac),
    }


def _try_export_split_world(world, split_pat, writer, textures, *, context=None):
    """Emit a Mixed envmap with `split_by_camera_ray=true` from a
    Light-Path-driven Mix Shader. Returns None when the per-branch
    bakes aren't in `context.sky_maps` (e.g. preparation didn't run, or a
    bake failed) so the caller falls back to the combined-bake path.

    Layer convention: `a` = lighting branch (drives the CDF / NEE),
    `b` = camera branch (camera-visible backplate). The bakes already
    fold Background.Strength + any upstream Mapping rotation into the
    pixels, so each layer carries strength=1.0 and identity rotation.
    """
    if context is None:
        context = ExportContext()
    bg_lighting, bg_camera = split_pat
    key_a = _world_branch_cache_key(world, bg_lighting, "lighting")
    key_b = _world_branch_cache_key(world, bg_camera, "camera")
    baked_a = context.sky_maps.get(key_a)
    baked_b = context.sky_maps.get(key_b)
    if baked_a is None or baked_b is None:
        _emit(
            f"[vibrt] warn: world {world.name!r}: camera-ray split "
            f"detected but per-branch bakes were not cached "
            f"(lighting={'OK' if baked_a is not None else 'MISSING'}, "
            f"camera={'OK' if baked_b is not None else 'MISSING'}) — "
            f"falling back to legacy combined bake. Run sky preparation "
            f"before exporting the world."
        )
        return None
    rgb_a, aw, ah, _ = baked_a
    rgb_b, bw, bh, _ = baked_b
    pb_a = material_export._PreBakedTexture(rgb=rgb_a, w=aw, h=ah, cache_key=key_a)
    pb_b = material_export._PreBakedTexture(rgb=rgb_b, w=bw, h=bh, cache_key=key_b)
    tex_a = material_export.export_image_texture(
        pb_a, writer, textures, colorspace="linear"
    )
    tex_b = material_export.export_image_texture(
        pb_b, writer, textures, colorspace="linear"
    )
    identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    _emit(
        f"[vibrt] world {world.name!r}: emitting camera-ray split "
        f"envmap (lighting={aw}x{ah}, camera={bw}x{bh})"
    )
    return {
        "type": "mixed",
        "a": {
            "texture": tex_a,
            "rotation": identity,
            "strength": 1.0,
            "projection": "equirect",
            "extension": "repeat",
        },
        "b": {
            "texture": tex_b,
            "rotation": identity,
            "strength": 1.0,
            "projection": "equirect",
            "extension": "repeat",
        },
        "fac": 0.0,
        "split_by_camera_ray": True,
    }


def _world_needs_full_bake(world) -> bool:
    """Evaluate graphs that cannot be exported as a direct Background layer.

    This includes shader mixes, linked strength and color processing between
    a texture and the Background. Preparation uses native sky evaluation or
    the isolated Cycles fallback, preserving the complete graph's radiance.
    """
    if world is None or not world.use_nodes or world.node_tree is None:
        return False
    out = world.node_tree.nodes.get("World Output") or next(
        (n for n in world.node_tree.nodes
         if n.bl_idname == "ShaderNodeOutputWorld"),
        None,
    )
    if out is None:
        return False
    surf = out.inputs.get("Surface")
    if surf is None or not surf.is_linked:
        return False
    node = surf.links[0].from_node
    if node.bl_idname != "ShaderNodeBackground":
        return True
    color = node.inputs.get("Color")
    return node.inputs["Strength"].is_linked or (
        color.is_linked and color.links[0].from_node.bl_idname not in {
            "ShaderNodeTexSky", "ShaderNodeTexEnvironment", "ShaderNodeRGB", "ShaderNodeBlackbody",
        }
    )


def _mixed_world_uses_layers(pattern):
    """Whether both branches fit the exporter's direct envmap-layer format."""
    for background in pattern[:2]:
        color = background.inputs["Color"]
        if background.inputs["Strength"].is_linked or not color.is_linked:
            return False
        source = color.links[0].from_node
        if source.bl_idname not in {"ShaderNodeTexSky", "ShaderNodeTexEnvironment", "ShaderNodeTexImage"}:
            return False
    return True


def prebake_sky_envmaps_for_world(world, w: int = 2048, h: int = 1024, *, context) -> None:
    """Bake a world's environment into `context.sky_maps` so the exporter
    has equirect pixels ready by the time it runs. Two paths share this
    cache:

    1. The world's Background.Color is driven by a ShaderNodeTexSky →
       bake the procedural sky and split out the sun disc as a delta
       sun light (firefly mitigation).
    2. The world's Surface is driven by anything else we can't fold
       host-side (MixShader, nested colour math, …) → bake the whole
       world via Cycles and use the result as a plain envmap.
       pabellon_barcelona's `mid day` / `sunset` / `night` worlds all
       hit this path because their surface is a MixShader of two
       Backgrounds, not a single Background.

    Safe to call repeatedly: returns early on cache hit. Run only outside
    an active render, on the background bake worker's main thread. Render
    callbacks must use sky_bake.prepare_scene instead.
    """
    sky = _world_sky_node(world)
    if sky is not None:
        _prebake_sky_texture(world, sky, w=w, h=h, context=context)
        return
    # Light-Path camera-ray split: bake each branch in isolation so the
    # camera-visible backplate and the lighting envmap stay separate
    # (Cycles' single-equirect render of this graph would only ever
    # capture is_camera_ray=1, dropping the lighting branch entirely).
    split = _detect_mix_world_camera_ray_split(world)
    if split is not None:
        bg_lighting, bg_camera = split
        _prebake_world_branch_alone(
            world, bg_lighting, w=w, h=h,
            cache_key=_world_branch_cache_key(world, bg_lighting, "lighting"),
            role="lighting",
            context=context,
        )
        _prebake_world_branch_alone(
            world, bg_camera, w=w, h=h,
            cache_key=_world_branch_cache_key(world, bg_camera, "camera"),
            role="camera",
            context=context,
        )
        return
    # If the world surface is `MixShader(Background_a, Background_b, fac=const)`,
    # bake each Sky Texture present in either branch separately so the
    # exporter's option-A path can emit `WorldDesc::Mixed` with per-layer
    # native-resolution textures. The full-world bake fallback below is
    # still kept for any topology we don't recognise.
    mix_pat = _detect_mix_world(world)
    if mix_pat is not None and _mixed_world_uses_layers(mix_pat):
        for sky_node in _walk_world_for_sky_nodes(world):
            _prebake_sky_node_alone(world, sky_node, w=w, h=h, context=context)
        return
    if _world_needs_full_bake(world):
        _prebake_world_full(world, w=w, h=h, context=context)


def _prebake_world_branch_alone(world, branch_bg, *, w, h, cache_key, role, context=None):
    """Bake one Background branch of a Light-Path-driven world Mix in
    isolation. Clones the world, rewires the clone's World Output to the
    branch's Background output (bypassing the MixShader), bakes via
    `_bake_sky_world_to_pixels`, then removes the clone. The bake captures
    Background.Strength and any upstream Mapping rotation in the pixels,
    so the resulting EnvmapLayer carries strength=1.0 and identity rotation.
    """
    if context is None:
        context = ExportContext()
    if cache_key in context.sky_maps:
        return
    if branch_bg is None or branch_bg.bl_idname != "ShaderNodeBackground":
        return
    t0 = time.perf_counter()
    with _temporary_world(f"__vibrt_world_branch_{role}_{branch_bg.name}", source=world) as tmp_world:
        nt = tmp_world.node_tree
        out_n = nt.nodes.get("World Output") or next(
            (n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputWorld"),
            None,
        )
        if out_n is None:
            return
        # `world.copy()` preserves node names, so the cloned counterpart of
        # the branch's Background is reachable by name.
        tmp_branch = nt.nodes.get(branch_bg.name)
        if tmp_branch is None:
            _emit(
                f"[vibrt] warn: world {world.name!r}: failed to find cloned "
                f"branch node {branch_bg.name!r} in temp world — skipping "
                f"camera-ray split bake for {role!r}"
            )
            return
        surf_sock = out_n.inputs.get("Surface")
        if surf_sock is None:
            return
        # Clear any existing links on Surface (the cloned MixShader chain) so
        # the rewired Background drives the bake by itself.
        for lk in list(surf_sock.links):
            nt.links.remove(lk)
        nt.links.new(tmp_branch.outputs["Background"], surf_sock)
        try:
            baked = _bake_sky_world_to_pixels(tmp_world, w=w, h=h)
        except Exception as ex:
            _emit(
                f"[vibrt] warn: world {world.name!r}: failed to bake "
                f"camera-ray split branch {role!r} ({branch_bg.name!r}): "
                f"{ex} — split path will fall back to combined bake"
            )
            return
        if baked is None:
            return
        rgb, bw, bh = baked
        context.sky_maps[cache_key] = (rgb, bw, bh, None)
        _emit(
            f"[vibrt] world {world.name!r}: pre-baked {role!r} branch "
            f"{branch_bg.name!r} (camera-ray split) to a {bw}x{bh} envmap "
            f"in {time.perf_counter() - t0:.2f}s"
        )


def _prebake_sky_node_alone(world, sky_node, w: int, h: int, *, context=None) -> None:
    """Bake a single Sky Texture node in isolation (its own temp world
    with `Output → Background → Sky`) so option-A's Mixed envmap can
    pick it up as one layer without re-rendering the whole world graph.
    Cached by Sky-node identity in `context.sky_maps`."""
    if context is None:
        context = ExportContext()
    key = _sky_node_alone_cache_key(world, sky_node)
    if key in context.sky_maps:
        return
    t0 = time.perf_counter()
    # Build a temp world with a single Background → this Sky Texture.
    # We can't render `world` directly because it's a MixShader of two
    # Backgrounds; we want only the Sky's contribution, so a fresh tiny
    # world tree gets fed to `_bake_sky_world_to_pixels`.
    with _temporary_world(f"__vibrt_sky_alone_{sky_node.name}") as tmp_world:
        tmp_world.use_nodes = True
        nt = tmp_world.node_tree
        nt.nodes.clear()
        out_n = nt.nodes.new("ShaderNodeOutputWorld")
        bg = nt.nodes.new("ShaderNodeBackground")
        bg.inputs["Strength"].default_value = 1.0
        sky_clone = nt.nodes.new("ShaderNodeTexSky")
        # Copy the Sky Texture's relevant attributes onto the clone so the
        # bake reproduces what the original node would emit. `sun_direction`
        # is authoritative for the PREETHAM / HOSEK_WILKIE models (the
        # sun_elevation / sun_rotation pair only drives NISHITA); it is copied
        # LAST so that, on a Preetham node, a preceding sun_elevation write
        # can't leave a stale direction. Omitting it made pabellon's warm
        # low-sun "sunset" world bake as a blue zenith-sun daytime sky.
        # `aerosol_density` is the current name for what older builds called
        # `dust_density`; copy both so either Blender version transfers the value.
        for attr in ("sky_type", "sun_disc", "sun_size", "sun_intensity",
                     "sun_elevation", "sun_rotation", "altitude",
                     "air_density", "dust_density", "aerosol_density",
                     "ozone_density", "ground_albedo", "turbidity",
                     "sun_direction"):
            if hasattr(sky_node, attr) and hasattr(sky_clone, attr):
                try:
                    setattr(sky_clone, attr, getattr(sky_node, attr))
                except (TypeError, AttributeError):
                    pass
        nt.links.new(sky_clone.outputs["Color"], bg.inputs["Color"])
        nt.links.new(bg.outputs["Background"], out_n.inputs["Surface"])
        try:
            baked = _bake_sky_world_to_pixels(tmp_world, w=w, h=h)
        except Exception as ex:
            _emit(
                f"[vibrt] warn: world {world.name!r}: failed to bake Sky "
                f"node {sky_node.name!r} alone: {ex} — Mixed envmap will "
                f"miss this layer's contribution"
            )
            return
        if baked is None:
            return
        rgb, bw, bh = baked
        sun_light = _extract_sun_from_bake_inplace(rgb, bw, bh, sky_node, world.name)
        context.sky_maps[key] = (rgb, bw, bh, sun_light)
        _emit(
            f"[vibrt] world {world.name!r}: pre-baked Sky node {sky_node.name!r} "
            f"alone ({sky_node.sky_type}) to {bw}x{bh} envmap in "
            f"{time.perf_counter() - t0:.2f}s"
            + (" + extracted sun" if sun_light is not None else "")
        )


def _prebake_sky_texture(world, sky, w: int, h: int, *, context=None) -> None:
    if context is None:
        context = ExportContext()
    key = _sky_node_cache_key(world, sky)
    if key in context.sky_maps:
        return
    t0 = time.perf_counter()
    try:
        baked = _bake_sky_world_to_pixels(world, w=w, h=h)
    except Exception as ex:
        _emit(
            f"[vibrt] warn: world {world.name!r}: failed to bake "
            f"ShaderNodeTexSky ({sky.sky_type}) via Cycles in the sky worker: "
            f"{ex} — world background will fall back to constant"
        )
        return
    if baked is None:
        _emit(
            f"[vibrt] warn: world {world.name!r}: Sky Texture "
            f"({sky.sky_type}) bake produced no pixels — world background "
            f"will fall back to constant"
        )
        return
    rgb, bw, bh = baked
    # _export_world applies Background.Strength to the sky and extracted sun.
    # The Cycles reference bake already includes it; remove it before caching.
    output = world.node_tree.nodes.get("World Output") or next(
        n for n in world.node_tree.nodes if n.bl_idname == "ShaderNodeOutputWorld"
    )
    background = output.inputs["Surface"].links[0].from_node
    if background.bl_idname == "ShaderNodeBackground":
        strength = float(background.inputs["Strength"].default_value)
        if strength != 0.0:
            rgb = rgb / strength
    sun_light = _extract_sun_from_bake_inplace(rgb, bw, bh, sky, world.name)
    context.sky_maps[key] = (rgb, bw, bh, sun_light)
    _emit(
        f"[vibrt] world {world.name!r}: pre-baked ShaderNodeTexSky "
        f"({sky.sky_type}) to a {baked[1]}x{baked[2]} envmap in "
        f"{time.perf_counter() - t0:.2f}s"
    )


def _prebake_world_full(world, w: int, h: int, *, context=None) -> None:
    if context is None:
        context = ExportContext()
    key = _world_generic_cache_key(world)
    if key in context.sky_maps:
        return
    t0 = time.perf_counter()
    try:
        baked = _bake_sky_world_to_pixels(world, w=w, h=h)
    except Exception as ex:
        _emit(
            f"[vibrt] warn: world {world.name!r}: failed to bake "
            f"complex world graph via Cycles in the sky worker: {ex} — "
            f"world background will fall back to constant"
        )
        return
    if baked is None:
        _emit(
            f"[vibrt] warn: world {world.name!r}: complex world bake "
            f"produced no pixels — world background will fall back to "
            f"constant"
        )
        return
    rgb, bw, bh = baked
    # Walk the world graph for any Sky Texture with `sun_disc=True`. If
    # one is present (typical: a MixShader blends a Nishita sky with a
    # backplate HDRI — pabellon's sunset world), use it to drive the sun
    # extraction; the bright-pixel heuristic + MixShader-strength
    # weighting matches the disc that's actually baked into the
    # equirect. Without this, complex worlds drop the sun entirely and
    # NEE on shaded surfaces (pebbles below the pool plane) only sees
    # the diffuse-sky envmap, which is too dim to compete with the
    # camera-side Fresnel reflection on the water.
    sun_light = None
    sky_node = _find_first_sky_node(world)
    if sky_node is not None and getattr(sky_node, "sun_disc", False):
        sun_light = _extract_sun_from_bake_inplace(rgb, bw, bh, sky_node, world.name)
    context.sky_maps[key] = (rgb, bw, bh, sun_light)
    _emit(
        f"[vibrt] world {world.name!r}: pre-baked complex world graph "
        f"to a {bw}x{bh} envmap in {time.perf_counter() - t0:.2f}s"
        + (f" + extracted sun" if sun_light is not None else "")
    )


def _portal_emission_cache_key(scene_name: str, mat_name: str, em_name: str) -> str:
    """Stable key for a per-material portal-emission bake."""
    return f"__portal_emit__{scene_name}__{mat_name}__{em_name}__1024x512"


def _copy_curve_mapping(src_cm, dst_cm) -> None:
    """Mirror a `bpy.types.CurveMapping` into a freshly-created one.
    Copies black/white levels, clip box, tone, and every CurveMap's
    points (location + handle_type). The destination's curves must
    already exist (they do — every `RGBCurves` node ships with the
    standard 4 curves)."""
    for attr in ("black_level", "white_level",
                 "clip_min_x", "clip_min_y", "clip_max_x", "clip_max_y",
                 "use_clip", "tone"):
        try:
            setattr(dst_cm, attr, getattr(src_cm, attr))
        except (TypeError, AttributeError):
            pass
    for src_curve, dst_curve in zip(src_cm.curves, dst_cm.curves):
        # Trim destination to two points (the API minimum), then add
        # extra points to match source.
        while len(dst_curve.points) > 2:
            dst_curve.points.remove(dst_curve.points[-1])
        for i, sp in enumerate(src_curve.points):
            if i < len(dst_curve.points):
                dst_curve.points[i].location = sp.location
                dst_curve.points[i].handle_type = sp.handle_type
            else:
                np_ = dst_curve.points.new(sp.location.x, sp.location.y)
                np_.handle_type = sp.handle_type
    dst_cm.update()


def _clone_shader_node(src_node, dst_tree):
    """Create a fresh node in `dst_tree` mirroring `src_node`'s class plus
    the type-specific data (CurveMapping, ColorRamp elements, Sky
    Texture controls). Doesn't wire inputs — caller does that. Returns
    the new node, or None if the class can't be created in dst_tree
    (rare — both world and material trees are ShaderNodeTrees).
    """
    try:
        new_node = dst_tree.nodes.new(src_node.bl_idname)
    except RuntimeError:
        return None
    bl = src_node.bl_idname
    if bl == "ShaderNodeTexSky":
        # `sun_direction` is authoritative for PREETHAM / HOSEK_WILKIE (the
        # sun_elevation/sun_rotation pair only drives NISHITA); copy it last
        # so a preceding sun_elevation write can't leave a stale direction.
        # See `_prebake_sky_node_alone` for the mixed-world variant of this bug.
        for attr in ("sky_type", "sun_disc", "sun_size", "sun_intensity",
                     "sun_elevation", "sun_rotation", "altitude",
                     "air_density", "aerosol_density", "ozone_density",
                     "ground_albedo", "turbidity", "sun_direction"):
            if hasattr(src_node, attr) and hasattr(new_node, attr):
                try:
                    setattr(new_node, attr, getattr(src_node, attr))
                except (TypeError, AttributeError):
                    pass
    elif bl == "ShaderNodeRGBCurve":
        _copy_curve_mapping(src_node.mapping, new_node.mapping)
    elif bl == "ShaderNodeValToRGB":
        src_ramp = src_node.color_ramp
        dst_ramp = new_node.color_ramp
        while len(dst_ramp.elements) > 1:
            dst_ramp.elements.remove(dst_ramp.elements[-1])
        for i, elt in enumerate(src_ramp.elements):
            if i < len(dst_ramp.elements):
                dst_ramp.elements[i].position = elt.position
                dst_ramp.elements[i].color = elt.color
            else:
                ne = dst_ramp.elements.new(elt.position)
                ne.color = elt.color
        try:
            dst_ramp.color_mode = src_ramp.color_mode
            dst_ramp.interpolation = src_ramp.interpolation
        except (TypeError, AttributeError):
            pass
    elif bl == "ShaderNodeMapping":
        for attr in ("vector_type",):
            if hasattr(src_node, attr) and hasattr(new_node, attr):
                try:
                    setattr(new_node, attr, getattr(src_node, attr))
                except (TypeError, AttributeError):
                    pass
    elif bl == "ShaderNodeMath":
        for attr in ("operation", "use_clamp"):
            if hasattr(src_node, attr) and hasattr(new_node, attr):
                try:
                    setattr(new_node, attr, getattr(src_node, attr))
                except (TypeError, AttributeError):
                    pass
    elif bl == "ShaderNodeMix":
        for attr in ("data_type", "blend_type", "clamp_factor",
                     "clamp_result", "factor_mode"):
            if hasattr(src_node, attr) and hasattr(new_node, attr):
                try:
                    setattr(new_node, attr, getattr(src_node, attr))
                except (TypeError, AttributeError):
                    pass
    elif bl == "ShaderNodeMixRGB":
        for attr in ("blend_type", "use_clamp"):
            if hasattr(src_node, attr) and hasattr(new_node, attr):
                try:
                    setattr(new_node, attr, getattr(src_node, attr))
                except (TypeError, AttributeError):
                    pass
    # Copy unlinked input default values (do this AFTER the type-specific
    # property copy so e.g. Math.operation is set before its Value
    # defaults are touched).
    for src_inp, dst_inp in zip(src_node.inputs, new_node.inputs):
        if not src_inp.is_linked:
            try:
                dst_inp.default_value = src_inp.default_value
            except (TypeError, AttributeError):
                pass
    return new_node


def _clone_node_chain(src_node, dst_tree, depth: int = 0):
    """Recursively clone `src_node` and the input-link chain reachable
    from it into `dst_tree`. Returns the cloned root, or None on cap.
    Cap = 12 levels (deeper than any reasonable artist material).
    """
    if depth > 12:
        return None
    new_root = _clone_shader_node(src_node, dst_tree)
    if new_root is None:
        return None
    for src_inp, new_inp in zip(src_node.inputs, new_root.inputs):
        if not src_inp.is_linked:
            continue
        link = src_inp.links[0]
        cloned_src = _clone_node_chain(link.from_node, dst_tree, depth + 1)
        if cloned_src is None:
            continue
        out_sock = next(
            (o for o in cloned_src.outputs if o.name == link.from_socket.name),
            None,
        )
        if out_sock is not None:
            dst_tree.links.new(out_sock, new_inp)
    return new_root


def _is_daylight_portal_mix(mix_node) -> tuple | None:
    """Match `MixShader(Transparent, Emission(TexSky chain), fac=Geometry.Backfacing)`
    on the given Mix node and return `(emission_node,)` on hit, else None.
    Both n1=Transparent / n2=Emission and the swap orientation are accepted.
    """
    if mix_node.bl_idname != "ShaderNodeMixShader":
        return None
    in1 = mix_node.inputs[1]
    in2 = mix_node.inputs[2]
    fac = mix_node.inputs[0]
    if not (in1.is_linked and in2.is_linked):
        return None
    n1 = in1.links[0].from_node
    n2 = in2.links[0].from_node
    if n1.bl_idname == "ShaderNodeBsdfTransparent" and n2.bl_idname == "ShaderNodeEmission":
        em_node = n2
    elif n2.bl_idname == "ShaderNodeBsdfTransparent" and n1.bl_idname == "ShaderNodeEmission":
        em_node = n1
    else:
        return None
    # Emission must have a TexSky reachable through its Color chain.
    if not material_export._chain_contains_texsky(em_node.inputs["Color"]):
        return None
    # Factor must look view-dependent (Backfacing is the canonical pattern;
    # other view-dependent fac chains are also acceptable).
    if not fac.is_linked:
        return None
    fac_link = fac.links[0]
    fac_src = fac_link.from_node
    if (fac_src.bl_idname == "ShaderNodeNewGeometry"
            and fac_link.from_socket.name == "Backfacing"):
        return (em_node,)
    return None


def _walk_scene_for_portal_emissions(scene):
    """Collect every distinct (material, emission_node) tuple matching the
    daylight-portal pattern across materials referenced by the scene's
    visible objects. Caps at the first match per material — multiple
    portal nodes inside one material are not supported (artist would have
    to merge them upstream)."""
    seen_mats: set[str] = set()
    found: list[tuple] = []
    for obj in scene.objects:
        if obj.type != "MESH" or not obj.material_slots:
            continue
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or mat.name in seen_mats:
                continue
            seen_mats.add(mat.name)
            if not mat.use_nodes or mat.node_tree is None:
                continue
            for node in mat.node_tree.nodes:
                hit = _is_daylight_portal_mix(node)
                if hit is not None:
                    found.append((mat, hit[0]))
                    break
    return found


def _prebake_portal_emission(scene, mat, emission_node, w: int, h: int, *, context=None) -> None:
    """Bake a daylight-portal Emission node's Color chain to an equirect
    envmap. Used as a fallback world background when the actual `World`
    output is constant-black but the scene's portals are tagged with a
    `TexSky` chain — Cycles' canonical "no World envmap, sky comes from
    the portal material" idiom (classroom is the test case).

    Cached in `context.sky_maps` keyed by `(scene, material, em_node)`
    via `_portal_emission_cache_key`.
    """
    if context is None:
        context = ExportContext()
    key = _portal_emission_cache_key(scene.name, mat.name, emission_node.name)
    if key in context.sky_maps:
        return
    color_sock = emission_node.inputs.get("Color")
    if color_sock is None or not color_sock.is_linked:
        return
    src_chain_root = color_sock.links[0].from_node
    out_socket_name = color_sock.links[0].from_socket.name
    strength_sock = emission_node.inputs.get("Strength")
    strength = (float(strength_sock.default_value)
                if strength_sock is not None and not strength_sock.is_linked
                else 1.0)

    t0 = time.perf_counter()
    with _temporary_world(f"__vibrt_portal_emit_{scene.name}_{mat.name}_{emission_node.name}") as tmp_world:
        tmp_world.use_nodes = True
        nt = tmp_world.node_tree
        nt.nodes.clear()
        out_n = nt.nodes.new("ShaderNodeOutputWorld")
        bg = nt.nodes.new("ShaderNodeBackground")
        bg.inputs["Strength"].default_value = strength
        cloned_root = _clone_node_chain(src_chain_root, nt)
        if cloned_root is None:
            _emit(
                f"[vibrt] warn: portal {mat.name!r}/{emission_node.name!r}: "
                f"failed to clone Emission.Color chain into temp world — "
                f"skipping portal-as-envmap bake"
            )
            return
        out_sock = next(
            (o for o in cloned_root.outputs if o.name == out_socket_name),
            None,
        )
        if out_sock is None:
            return
        nt.links.new(out_sock, bg.inputs["Color"])
        nt.links.new(bg.outputs["Background"], out_n.inputs["Surface"])
        try:
            baked = _bake_sky_world_to_pixels(tmp_world, w=w, h=h)
        except Exception as ex:
            _emit(
                f"[vibrt] warn: portal {mat.name!r}/{emission_node.name!r}: "
                f"bake failed: {ex} — falling back to constant black world"
            )
            return
        if baked is None:
            return
        rgb, bw, bh = baked
        sky_node = next(
            (n for n in nt.nodes if n.bl_idname == "ShaderNodeTexSky"),
            None,
        )
        sun_light = None
        if sky_node is not None and getattr(sky_node, "sun_disc", False):
            sun_light = _extract_sun_from_bake_inplace(
                rgb, bw, bh, sky_node, tmp_world.name
            )
        context.sky_maps[key] = (rgb, bw, bh, sun_light)
        _emit(
            f"[vibrt] portal {mat.name!r}: pre-baked Emission(TexSky) chain to "
            f"{bw}x{bh} envmap in {time.perf_counter() - t0:.2f}s"
            + (" + extracted sun" if sun_light is not None else "")
        )


def _portal_emissions_to_bake(scene):
    """Find portal skies only when the world has no lighting of its own."""
    world = scene.world
    if world is not None and world.use_nodes:
        # World has its own Background-driven envmap (TexSky / TexEnvironment)
        # → existing bake handles it; the portal route would only confuse.
        if _world_sky_node(world) is not None:
            return []
        out = world.node_tree.nodes.get("World Output") if world.node_tree else None
        if out is None and world.node_tree:
            out = next(
                (n for n in world.node_tree.nodes
                 if n.bl_idname == "ShaderNodeOutputWorld"),
                None,
            )
        if out is not None:
            surf = out.inputs.get("Surface")
            if surf is not None and surf.is_linked:
                bg = surf.links[0].from_node
                if bg.bl_idname == "ShaderNodeBackground":
                    color_sock = bg.inputs.get("Color")
                    strength_sock = bg.inputs.get("Strength")
                    has_color_link = color_sock is not None and color_sock.is_linked
                    strength = (float(strength_sock.default_value)
                                if strength_sock is not None
                                and not strength_sock.is_linked else 1.0)
                    # World is "effectively black" when no Color link AND
                    # (default colour is near-zero OR Strength is zero).
                    color_default = (list(color_sock.default_value)[:3]
                                     if color_sock is not None else [0, 0, 0])
                    is_black = (not has_color_link
                                and (max(color_default) < 1e-6 or strength == 0.0))
                    if not is_black:
                        return []
    return _walk_scene_for_portal_emissions(scene)


def prebake_portal_emissions_for_scene(scene, w: int = 1024, h: int = 512, *, context) -> None:
    """Bake a portal sky outside an active render, in the bake worker."""
    portals = _portal_emissions_to_bake(scene)
    if not portals:
        return
    if len(portals) > 1:
        _emit(
            f"[vibrt] warn: scene {scene.name!r}: {len(portals)} daylight "
            f"portals detected; only the first ({portals[0][0].name!r}) "
            f"will drive the world envmap"
        )
    mat, emission_node = portals[0]
    _prebake_portal_emission(scene, mat, emission_node, w=w, h=h, context=context)


def _find_first_sky_node(world):
    """Walk the world's node tree for the first ShaderNodeTexSky regardless
    of where it sits in the graph (direct Background.Color, behind a
    MixShader, inside a NodeGroup). Used to seed sun extraction for the
    full-world-bake path."""
    if world is None or not world.use_nodes or world.node_tree is None:
        return None
    for n in world.node_tree.nodes:
        if n.bl_idname == "ShaderNodeTexSky":
            return n
    return None


def _extract_sun_from_bake_inplace(rgb, w: int, h: int, sky_node, world_name: str):
    """If the bake contains a sun disc (a tight cluster of very-high-
    radiance pixels), clip those pixels down to roughly diffuse-sky levels
    and return a `sun` LightDesc carrying the missing flux as a separate
    delta light.

    Modifies `rgb` in place. Returns None when no sun is present (sky_disc
    off, or scattered radiance not concentrated enough to justify a delta
    light).

    Why bother splitting? Cycles' Sky Texture renders the sun disc *both*
    into the procedural envmap and as a dedicated delta sun light, so its
    importance sampler can find the sun directly. We can't replicate the
    delta path through a baked equirect — the disc ends up as a few
    super-bright pixels that punch through MIS as vertical fireflies. The
    fix mirrors Cycles: strip the disc out of the bake and emit it as a
    separate sun light. The bake retains the diffuse sky only.
    """
    import numpy as np
    import math
    if not getattr(sky_node, "sun_disc", False):
        return None
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    lum_max = float(lum.max())
    # Threshold for "this is the sun disc, not just bright sky".
    # Nishita sun discs punch through diffuse sky by 4-5 orders of
    # magnitude. Preetham / sunset bakes put the disc only ~2-3×
    # brighter than the brightest cloud. We rely on a percentile-
    # relative threshold (the disc is always the brightest pixel
    # cluster) and require the ratio of max to median luminance to
    # be high enough that the bake genuinely has a hot spot — pure
    # overcast skies have a very low max/median ratio (≈ 1.5), suns
    # push it to 3+. Skips both the hand-edited HDRI overcast case
    # and the very-dim-sun edge cases that would otherwise produce a
    # garbage delta light.
    p_med = float(np.percentile(lum, 50.0))
    if p_med <= 0.0 or lum_max / max(p_med, 1e-4) < 3.0:
        return None
    # Pick a threshold that catches only the sun cone, not the bright
    # sky around it. lone_monk debug (2026-05-04) showed the prior
    # `p99 × 1.5` threshold clipped pixels at lum~13, but the actual
    # sun cone sits 4-5 orders of magnitude brighter (p99.999 = 530k,
    # p99.99 = 13.7 — i.e. the bake's bright-sky-near-sun region
    # straddles 8-14, while the sun pixels themselves jump to 5×10⁵+).
    # Clipping at p99×1.5 collapsed ~1% of the bake (the wide bright-
    # sky shoulder) into the dedicated SunLight, so envmap-NEE samples
    # for indirect bounces lost most of their lit-sky contribution
    # (vibrt total linear energy was 32% of Cycles on the all-white
    # diagnostic). Use the much steeper p99.99×10 threshold so only
    # the genuine sun-disc spike crosses it; keep `lum_max ≥ threshold`
    # as the no-disc bail.
    p99 = float(np.percentile(lum, 99.0))
    p99_99 = float(np.percentile(lum, 99.99))
    threshold = max(p99_99 * 10.0, p99 * 1.5)
    if lum_max < threshold:
        return None
    bright_mask = lum > threshold
    n_bright = int(bright_mask.sum())
    if n_bright == 0:
        return None
    ys, xs = np.where(bright_mask)
    # (theta, phi) of bright pixels. Equirect convention: y=0 is +Z (zenith).
    theta = (ys.astype(np.float32) + 0.5) * (math.pi / h)
    phi = (xs.astype(np.float32) + 0.5) * (2.0 * math.pi / w)
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    sin_p = np.sin(phi)
    cos_p = np.cos(phi)
    # Per-pixel solid angle (equirect Jacobian).
    omega = (2.0 * math.pi * math.pi / (w * h)) * sin_t
    weights = lum[ys, xs] * omega
    total_weight = float(weights.sum())
    if total_weight <= 0.0:
        return None
    dx = float((sin_t * cos_p * weights).sum() / total_weight)
    dy = float((sin_t * sin_p * weights).sum() / total_weight)
    dz = float((cos_t * weights).sum() / total_weight)
    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
    if norm < 1e-6:
        return None
    sun_dir = (dx / norm, dy / norm, dz / norm)
    # Flux above the diffuse-sky threshold (per channel, in irradiance
    # units = radiance × sr).
    rgb_bright = rgb[ys, xs, :]
    lum_bright = lum[ys, xs]
    flux_rgb = ((rgb_bright * (lum_bright - threshold)[:, None]
                 / np.maximum(lum_bright[:, None], 1e-6))
                * omega[:, None]).sum(axis=0)
    # Replace bright pixels with the threshold luminance (preserving each
    # pixel's hue) so the bake's residual max equals `threshold`.
    scale = threshold / np.maximum(lum_bright, 1e-6)
    rgb[ys, xs, :] = rgb_bright * scale[:, None]
    sun_size = max(float(sky_node.sun_size), 1e-4)
    flux_max = max(float(flux_rgb[0]), float(flux_rgb[1]),
                   float(flux_rgb[2]), 1e-6)
    color = [float(c) / flux_max for c in flux_rgb]
    # No boost on the bake-extracted sun strength. Earlier hand-tuning
    # (boost=2.0) was empirically picked to minimise lone_monk's |diff|,
    # but a controlled isolation test removed the rationale: rendering a
    # 100 m × 100 m horizontal white plate under lone_monk's world in
    # both engines (no other geometry, no indirect bounces) shows Cycles
    # delivers a horizontal irradiance of ~(126, 107, 90) W/m² and vibrt
    # at boost=1.0 delivers ~(122, 102, 82) — ratio ~0.97×, a clean
    # match. boost=2.0 doubled this on direct illumination (vibrt 1.93×
    # Cycles on the plate), trading a +93 % over-delivery on directly-
    # lit surfaces against the +5–20× under-delivery on shadow / mid
    # areas the indirect-bounce code has, so that the global mean ended
    # up close to Cycles by accident. Both errors are physically wrong;
    # boost=1.0 makes the direct path correct so any remaining gap is
    # attributable to indirect bouncing or sky-residual-clamp artefacts
    # (separate issues), not to the sun-extraction step itself.
    sun_guiding_boost = 1.0
    flux_max_boosted = flux_max * sun_guiding_boost
    _emit(
        f"[vibrt] world {world_name!r}: split {n_bright} sun-disc pixels "
        f"(peak L={lum_max:.0f}, residual sky max={threshold:.0f}) → "
        f"sun light dir={sun_dir} E={flux_max_boosted:.2f} "
        f"(raw={flux_max:.2f} × {sun_guiding_boost} sun_guiding boost) "
        f"angle={math.degrees(sun_size):.2f}°"
    )
    return {
        "type": "sun",
        # Forward / photon-travel direction: opposite of the centroid
        # (which points toward the bright bake pixels = toward the
        # sun). `scene_loader.rs` negates this back to the toward-sun
        # direction the kernel uses as `wi`. Keep the convention in
        # sync with `_export_light` for SUN lamps.
        "direction": [-sun_dir[0], -sun_dir[1], -sun_dir[2]],
        "color": color,
        "strength": flux_max_boosted,
        "angle_rad": 0.5 * sun_size,
    }


def clear_sky_bake_cache(*, context) -> None:
    """Drop all cached envmap pixel buffers. Called between renders so
    edits to the Sky Texture are picked up; the cache is per-process and
    would otherwise stay alive forever."""
    context.sky_maps.clear()


def _bake_sky_world_to_pixels(world, w: int = 1024, h: int = 512):
    """Bake the world's procedural Sky Texture (Nishita / Hosek-Wilkie /
    Preetham) into a numpy `(h, w, 3)` float32 linear-RGB array.

    `ShaderNodeTexSky` has no Python eval entry-point, so we ask Cycles to
    do the work: a temp scene with a PANO/EQUIRECTANGULAR camera at the
    origin renders the world to a 32-bit-float OpenEXR, which we load
    back in and read into numpy. The temp scene contains zero geometry,
    so this is fast (~0.25 s for 1024×512 in a CPU build) and doesn't
    depend on the user's scene contents. Cycles' equirectangular camera
    uses the same spherical convention as ShaderNodeTexEnvironment, so
    the result plugs into the existing envmap branch with
    `rotation_z_rad = 0.0`, matching how an authored env-map .exr would
    behave. (`sun_rotation` and the rest of the Sky Texture's controls
    are already folded into the rendered pixels.)

    Returns `(rgb, w, h)` where `rgb` is contiguous float32 of shape
    `(h, w, 3)` in linear RGB. Returns `None` on any failure path; the
    caller is expected to log a warning and fall back.
    """
    import os
    import tempfile
    import numpy as np

    tmp = bpy.data.scenes.new("__vibrt_sky_bake_scene")
    tmp.world = world
    tmp.render.engine = "CYCLES"
    # Sky Texture is smooth — modest spp + no adaptive sampling so the
    # disc gets sampled enough to land in the centroid we extract; at
    # adaptive Cycles cuts off as soon as the diffuse sky converges,
    # leaving the disc dim.
    try:
        # Sun discs in Sky Texture / HDRI hot spots cover tiny solid angles;
        # 64 spp doesn't hit them often enough for the average pixel to
        # carry the sun's full luminance. 256 spp + denoising disabled is
        # a reasonable trade — adds a few extra seconds to the one-time
        # sky bake. 1024 spp doesn't help meaningfully on tested
        # scenes (pabellon's HDRI is already SDR-clipped and Nishita
        # converges by 256), so the extra cost isn't worth it.
        tmp.cycles.samples = 256
        tmp.cycles.use_denoising = False
        tmp.cycles.use_adaptive_sampling = False
        # No pixel reconstruction filter for the bake. The bake is treated
        # as a direct radiance grid by the importance sampler — Cycles' default
        # Blackman-Harris 1.5px filter would convolve each sample's value
        # into multiple pixels, which is what you want for a viewing image
        # but blurs sharp features (sun discs, HDRI hot spots) for a
        # radiance lookup. BOX width=1.0 makes each sample contribute only
        # to its own pixel. (Empirically didn't move lone_monk's |diff| —
        # the bake at 256 spp was already converged on the sun pixels —
        # but the change keeps the bake conceptually correct as a radiance
        # source.)
        tmp.cycles.pixel_filter_type = 'BOX'
        tmp.cycles.filter_width = 1.0
    except Exception:
        pass
    tmp.render.resolution_x = int(w)
    tmp.render.resolution_y = int(h)
    tmp.render.resolution_percentage = 100
    tmp.render.image_settings.file_format = 'OPEN_EXR'
    tmp.render.image_settings.color_mode = 'RGB'
    tmp.render.image_settings.color_depth = '32'
    # Don't punch through the world background — we want to capture it.
    tmp.render.film_transparent = False
    # Output linear-light pixels straight from the renderer (no display
    # transform / Filmic curve / exposure tweaks). The downstream texture
    # pipeline marks the texture `colorspace="linear"` and the engine
    # samples it as raw radiance.
    try:
        tmp.view_settings.view_transform = 'Raw'
        tmp.view_settings.look = 'None'
        tmp.view_settings.exposure = 0.0
        tmp.view_settings.gamma = 1.0
    except Exception:
        pass

    # PANO/EQUIRECTANGULAR camera at world origin. Cycles uses the
    # "physics" sphere convention: u sweeps phi around the up-axis (Z),
    # v sweeps theta from north (+Z) to south (-Z). Camera default
    # orientation (0,0,0 Euler) has -Z forward / +Y up — exactly the
    # frame ShaderNodeTexEnvironment expects, so no rotation is needed
    # here.
    cam_data = bpy.data.cameras.new("__vibrt_sky_bake_cam")
    cam_data.type = 'PANO'
    # `panorama_type` lives on Camera directly in Blender 4.x+ (it used to be
    # under `cam_data.cycles.panorama_type` in 3.x, but that attribute is gone
    # by 4.x — silently falling back to the default `FISHEYE_EQUISOLID` here
    # would render only the camera's front hemisphere into a circular disc,
    # leaving ~80% of the equirect grid black and dropping the sun disc
    # entirely. So we set it on the top-level Camera and treat any failure as
    # a hard error (the addon's required Blender version is 4.x+).
    cam_data.panorama_type = 'EQUIRECTANGULAR'
    cam = bpy.data.objects.new("__vibrt_sky_bake_cam", cam_data)
    cam.location = (0.0, 0.0, 0.0)
    # Rotate the bake camera so its +Y_local axis (Cycles equirect's
    # latitude axis) points at world -Z. With foreach_get's bottom-up
    # storage that puts buffer y=0 at the world +Z direction (zenith),
    # which is what our kernel's `world_background` reads `theta=0` as.
    # The longitude axis ends up offset / mirrored — we correct that
    # below by rolling and flipping the bake to match the kernel's
    # `phi = atan2(dir.y_world, dir.x_world)` convention.
    import math
    cam.rotation_euler = (-math.pi / 2.0, 0.0, 0.0)
    tmp.collection.objects.link(cam)
    tmp.camera = cam

    # Render to a unique temp .exr; we read the pixels back into numpy
    # and unlink.
    fd, exr_path = tempfile.mkstemp(prefix="vibrt_sky_", suffix=".exr")
    os.close(fd)
    tmp.render.filepath = exr_path
    img_loaded = None
    rgb = None
    try:
        # Pass the scene name explicitly so the operator targets our temp
        # scene instead of bpy.context.scene. This must run outside any
        # active render: nested renders are unsafe even in engine.update().
        # sky_bake.py calls this on a separate Blender process's main thread.
        bpy.ops.render.render(scene=tmp.name, write_still=True)
        img_loaded = bpy.data.images.load(exr_path)
        # Mark linear so colourspace conversion is skipped on read.
        img_loaded.colorspace_settings.name = 'Non-Color'
        iw, ih = int(img_loaded.size[0]), int(img_loaded.size[1])
        if iw == 0 or ih == 0:
            return None
        ch = int(img_loaded.channels) or 4
        # Read RGBA into a flat numpy buffer, then drop the alpha channel
        # — envmaps are always 3-channel radiance for vibrt. We do this
        # while the .exr is still on disk, because Blender's image data
        # is lazily decoded; deleting the file before this read can yield
        # an "image has no data" error on subsequent renders.
        flat = np.empty(iw * ih * ch, dtype=np.float32)
        img_loaded.pixels.foreach_get(flat)
        arr = flat.reshape((ih, iw, ch))
        # Roll the bake +90° in azimuth (no mirror). Empirically validated
        # via `scripts/_test_bake_orientation.py`, which builds a debug
        # world that paints `+X→red, +Y→green, +Z→blue` and confirms
        # cardinal-direction lookups match.
        #
        # Why: the bake camera uses `rotation_euler=(-π/2, 0, 0)` so its
        # latitude axis lines up with the world Z axis (kernel's `theta=0`
        # is +Z, the zenith). That same rotation lands the camera-forward
        # `-Z_local` along world `+Y`, while Cycles' equirect places
        # `phi_local=0` at camera-forward — so `u=0.5` in the bake stores
        # world `+Y`, but the kernel reads `phi = atan2(dir.y, dir.x)`
        # which expects `u=0` at world `+X` (and `u=0.25` at world `+Y`).
        # Rolling the array right by `bw/4` shifts world `+Y` from u=0.5
        # back to u=0.25, restoring the kernel's convention. The earlier
        # `arr[:, ::-1]` mirror lined up Sky Texture's sun_rotation by
        # accident but flipped the y axis (made +Y read as -Y from the
        # kernel) for any general world graph.
        bw = iw
        roll = bw // 4
        rgb = np.ascontiguousarray(np.roll(arr[..., :3], roll, axis=1),
                                   dtype=np.float32)
    finally:
        try:
            if img_loaded is not None:
                bpy.data.images.remove(img_loaded, do_unlink=True)
        except Exception:
            pass
        # Tear down the temp scene and camera.
        try:
            bpy.data.objects.remove(cam, do_unlink=True)
        except Exception:
            pass
        try:
            bpy.data.cameras.remove(cam_data, do_unlink=True)
        except Exception:
            pass
        try:
            bpy.data.scenes.remove(tmp, do_unlink=True)
        except Exception:
            pass
        try:
            os.unlink(exr_path)
        except Exception:
            pass
    if rgb is None:
        return None
    return rgb, int(w), int(h)


def _maybe_export_portal_envmap(scene, writer, textures, lights_json, *, context=None):
    """If a daylight-portal Emission(TexSky) chain was pre-baked for
    this scene, return an `envmap` world descriptor consuming the bake.
    Used as a fallback when the actual World output is constant black.
    Returns None when no portal bake is in cache."""
    if context is None:
        context = ExportContext()
    if scene is None:
        return None
    portals = _walk_scene_for_portal_emissions(scene)
    if not portals:
        return None
    mat, em_node = portals[0]
    key = _portal_emission_cache_key(scene.name, mat.name, em_node.name)
    baked = context.sky_maps.get(key)
    if baked is None:
        return None
    rgb, bw, bh, sun_light = baked
    pb = material_export._PreBakedTexture(
        rgb=rgb, w=bw, h=bh, cache_key=key,
    )
    tex_id = material_export.export_image_texture(
        pb, writer, textures, colorspace="linear"
    )
    if sun_light is not None and lights_json is not None:
        lights_json.append(dict(sun_light))
    return {
        "type": "envmap",
        "texture": tex_id,
        "rotation_z_rad": 0.0,
        "strength": 1.0,
    }


def _export_world(world, writer, textures: list, lights_json: list | None = None,
                   scene=None, *, context=None) -> dict:
    if context is None:
        context = ExportContext()
    if world is None or not world.use_nodes:
        # Constant fall-through. Try the portal-emission envmap first
        # (classroom: the World node is empty/black but portals carry
        # the actual sky shader).
        if scene is not None:
            portal_world = _maybe_export_portal_envmap(scene, writer, textures, lights_json, context=context)
            if portal_world is not None:
                return portal_world
        col = list(world.color)[:3] if world else [0.05, 0.05, 0.05]
        return {"type": "constant", "color": col, "strength": 1.0}

    # A full graph evaluation already includes Background.Strength and color
    # operations. Consume it before the direct Background shortcuts below.
    full_key = _world_generic_cache_key(world)
    full_baked = context.sky_maps.get(full_key)
    if full_baked is not None:
        rgb, bw, bh, sun_light = full_baked
        pb = material_export._PreBakedTexture(
            rgb=rgb, w=bw, h=bh, cache_key=full_key,
        )
        tex_id = material_export.export_image_texture(
            pb, writer, textures, colorspace="linear"
        )
        if sun_light is not None and lights_json is not None:
            lights_json.append(dict(sun_light))
        return {
            "type": "envmap",
            "texture": tex_id,
            "rotation_z_rad": 0.0,
            "strength": 1.0,
        }

    out = world.node_tree.nodes.get("World Output")
    if out is None:
        out = next(
            (n for n in world.node_tree.nodes if n.bl_idname == "ShaderNodeOutputWorld"),
            None,
        )
    if out is None:
        _emit(
            f"[vibrt] warn: world {world.name!r}: no ShaderNodeOutputWorld — "
            f"world treated as black"
        )
        return {"type": "constant", "color": [0, 0, 0], "strength": 0.0}
    if not out.inputs["Surface"].is_linked:
        _emit(
            f"[vibrt] warn: world {world.name!r}: World Output Surface is "
            f"not connected — world treated as black"
        )
        return {"type": "constant", "color": [0, 0, 0], "strength": 0.0}

    src = out.inputs["Surface"].links[0].from_node
    if src.bl_idname == "ShaderNodeBackground":
        strength_sock = src.inputs["Strength"]
        if strength_sock.is_linked:
            _emit(
                f"[vibrt] warn: world {world.name!r}: Background Strength is "
                f"linked — using constant default ({strength_sock.default_value})"
            )
        strength = strength_sock.default_value
        color_sock = src.inputs["Color"]
        col = list(color_sock.default_value)[:3]
        if color_sock.is_linked:
            linked = color_sock.links[0].from_node
            if linked.bl_idname == "ShaderNodeTexEnvironment":
                if linked.image is None:
                    _emit(
                        f"[vibrt] warn: world {world.name!r}: "
                        f"ShaderNodeTexEnvironment has no image assigned — "
                        f"falling back to constant background"
                    )
                else:
                    tex_id = material_export.export_image_texture(
                        linked.image, writer, textures, colorspace="linear"
                    )
                    rotation_z_rad = 0.0
                    return {
                        "type": "envmap",
                        "texture": tex_id,
                        "rotation_z_rad": rotation_z_rad,
                        "strength": float(strength),
                    }
            elif linked.bl_idname == "ShaderNodeTexSky":
                # Procedural sky (Nishita / Hosek-Wilkie / Preetham). The
                # native evaluator (or isolated Cycles fallback) produces an
                # equirectangular image. prepare_world ensures it is ready;
                # nested renders inside the exporter are unsafe. Route it through
                # `_PreBakedTexture` so they land on the world dict as a
                # regular envmap.
                key = _sky_node_cache_key(world, linked)
                baked = context.sky_maps.get(key)
                if baked is None:
                    _emit(
                        f"[vibrt] warn: world {world.name!r}: "
                        f"ShaderNodeTexSky ({linked.sky_type}) was not "
                        f"pre-baked (key={key!r}) — falling back to "
                        f"constant background. Run sky preparation "
                        f"before exporting the world."
                    )
                else:
                    rgb, bw, bh, sun_light = baked
                    pb = material_export._PreBakedTexture(
                        rgb=rgb, w=bw, h=bh, cache_key=key,
                    )
                    tex_id = material_export.export_image_texture(
                        pb, writer, textures, colorspace="linear"
                    )
                    # Sun disc lives as a separate delta light next to the
                    # diffuse-sky envmap (Cycles works the same way).
                    # Strength is scaled by the world's Background.Strength
                    # so dimming the world also dims the sun.
                    if sun_light is not None and lights_json is not None:
                        scaled = dict(sun_light)
                        scaled["strength"] = (
                            scaled["strength"] * float(strength)
                        )
                        lights_json.append(scaled)
                    return {
                        "type": "envmap",
                        "texture": tex_id,
                        "rotation_z_rad": 0.0,
                        "strength": float(strength),
                    }
            elif linked.bl_idname == "ShaderNodeRGB":
                # Constant colour picker — read its Color output.
                col = list(linked.outputs["Color"].default_value)[:3]
            elif linked.bl_idname == "ShaderNodeBlackbody":
                # Deterministic RGB from a constant temperature — fold to
                # the exact linear colour Cycles would produce. We don't
                # accept lossy chains (textures, procedurals): the renderer
                # has no way to carry per-pixel variation into a constant
                # background, and silently averaging would hide the drop.
                temp_sock = linked.inputs.get("Temperature")
                if temp_sock is not None and not temp_sock.is_linked:
                    col = material_export._blackbody_to_linear_rgb(
                        float(temp_sock.default_value)
                    )
                else:
                    _emit(
                        f"[vibrt] warn: world {world.name!r}: Blackbody "
                        f"Temperature is linked — using constant default"
                    )
            else:
                _emit(
                    f"[vibrt] warn: world {world.name!r}: Background Color "
                    f"driven by {linked.bl_idname} (expected "
                    f"ShaderNodeTexEnvironment) — using constant default"
                )
        # Background is "effectively black" (no Color link, near-zero RGB
        # or zero strength) — try the portal-emission envmap as a
        # fallback so artist-tagged portals (classroom's `dayLight_portal`)
        # can drive the world lighting.
        is_black = (max(col) < 1e-6 or float(strength) == 0.0)
        if scene is not None and is_black:
            portal_world = _maybe_export_portal_envmap(
                scene, writer, textures, lights_json,
                context=context,
            )
            if portal_world is not None:
                return portal_world
        return {"type": "constant", "color": col, "strength": float(strength)}

    # Light-Path camera-ray split: emit a Mixed envmap with
    # `split_by_camera_ray=true` so the kernel picks layer b for camera-
    # visible misses and layer a for lighting / NEE / indirect rays.
    # Both layers come from per-branch Cycles bakes populated by
    # `_prebake_world_branch_alone`.
    split_pat = _detect_mix_world_camera_ray_split(world)
    if split_pat is not None:
        split = _try_export_split_world(world, split_pat, writer, textures, context=context)
        if split is not None:
            return split
        # If preparation produced neither branch maps nor a full bake,
        # fall through to the mixed-world conversion and warning below.

    # Option A: detect `MixShader(Background_a, Background_b, fac=const)`
    # and emit `WorldDesc::Mixed` so each layer can be sampled at its
    # native resolution (HDRI direct, Sky Texture per-node bake) instead
        # of a combined world map.
    mix_pat = _detect_mix_world(world)
    if mix_pat is not None:
        mixed = _try_export_mixed_world(world, mix_pat, writer, textures,
                                         lights_json, context=context)
        if mixed is not None:
            return mixed
        # If conversion failed (unsupported source on a layer), fall
        # through to the warning below if preparation produced no full bake.
    _emit(
        f"[vibrt] warn: world {world.name!r}: World Output Surface driven by "
        f"{src.bl_idname} (expected ShaderNodeBackground) and no generic "
        f"bake was cached — world treated as black"
    )
    return {"type": "constant", "color": [0, 0, 0], "strength": 0.0}


def _export_world_volume(world, *, context=None) -> dict | None:
    """Resolve the optional ShaderNodeOutputWorld → Volume socket into a
    VolumeParams dict, or None when the atmosphere is clear (current
    behaviour). Atmospheric haze / fog scenes get one global homogeneous
    volume that fills the entire world; the renderer always treats it as
    sitting at the bottom of the volume stack.
    """
    if context is None:
        context = ExportContext()
    if world is None or not world.use_nodes or world.node_tree is None:
        return None
    out = next(
        (n for n in world.node_tree.nodes
         if n.bl_idname == "ShaderNodeOutputWorld" and n.is_active_output),
        None,
    )
    if out is None:
        out = next(
            (n for n in world.node_tree.nodes
             if n.bl_idname == "ShaderNodeOutputWorld"),
            None,
        )
    if out is None:
        return None
    return material_export._resolve_volume(out.inputs.get("Volume"), context=context)

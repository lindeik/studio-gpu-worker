"""Auto-configure Cycles OptiX/CUDA + GPU denoising & frame/engine overrides on Linux GPU workers."""
import json
import os
import bpy


def configure_cycles_gpu():
    scene = bpy.context.scene
    prefs = bpy.context.preferences.addons["cycles"].preferences
    chosen = None
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                scene.cycles.device = "GPU"
                chosen = (backend, [d.name for d in gpus])
                break
        except Exception as exc:
            print(f"[auto_gpu] backend {backend} unavailable: {exc}", flush=True)
    if chosen:
        print(f"[auto_gpu] Cycles enabled {chosen[0]}: {chosen[1]}", flush=True)
    else:
        print("[auto_gpu] WARNING: No Cycles GPU backend found, staying on CPU", flush=True)

    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = True
    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = True
    return chosen


def apply_overrides():
    raw = os.environ.get("STUDIO_RENDER_OPTS", "")
    if not raw:
        return
    opts = json.loads(raw)
    scene = bpy.context.scene

    engine = opts.get("engine")
    if engine and engine.upper() != "KEEP":
        scene.render.engine = engine

    if opts.get("width"):
        scene.render.resolution_x = int(opts["width"])
    if opts.get("height"):
        scene.render.resolution_y = int(opts["height"])
    if opts.get("max_short_edge") and not opts.get("width") and not opts.get("height"):
        rx = max(2, int(scene.render.resolution_x))
        ry = max(2, int(scene.render.resolution_y))
        short = min(rx, ry)
        scale = float(opts["max_short_edge"]) / float(short)
        scene.render.resolution_x = max(64, int(round((rx * scale) / 2.0)) * 2)
        scene.render.resolution_y = max(64, int(round((ry * scale) / 2.0)) * 2)
        scene.render.resolution_percentage = 100
    if opts.get("percentage"):
        scene.render.resolution_percentage = int(opts["percentage"])

    if opts.get("samples"):
        if scene.render.engine == "CYCLES":
            scene.cycles.samples = int(opts["samples"])
        elif hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = int(opts["samples"])
    else:
        if scene.render.engine == "CYCLES" and opts.get("cycles_samples"):
            scene.cycles.samples = int(opts["cycles_samples"])
        elif scene.render.engine != "CYCLES" and opts.get("eevee_samples"):
            if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = int(opts["eevee_samples"])

    if opts.get("fps"):
        scene.render.fps = int(opts["fps"])
    if opts.get("frame_step") and int(opts["frame_step"]) > 1:
        scene.frame_step = int(opts["frame_step"])
    if opts.get("file_format"):
        scene.render.image_settings.file_format = opts["file_format"]
    if opts.get("fast_preview"):
        if scene.render.image_settings.file_format == "PNG":
            scene.render.image_settings.color_depth = "8"
            scene.render.image_settings.compression = 15
        if scene.render.engine == "CYCLES":
            scene.cycles.use_adaptive_sampling = True
            scene.cycles.adaptive_threshold = float(opts.get("adaptive_threshold") or 0.04)
            scene.cycles.use_denoising = True
            if opts.get("max_bounces"):
                mb = int(opts["max_bounces"])
                scene.cycles.max_bounces = min(scene.cycles.max_bounces, mb)
                scene.cycles.diffuse_bounces = min(scene.cycles.diffuse_bounces, mb)
                scene.cycles.glossy_bounces = min(scene.cycles.glossy_bounces, mb)
        elif hasattr(scene, "eevee"):
            if opts.get("preset") == "draft" and hasattr(scene.eevee, "use_volumetric_shadows"):
                scene.eevee.use_volumetric_shadows = False
    if opts.get("output_pattern"):
        scene.render.filepath = opts["output_pattern"]

    if scene.render.engine == "CYCLES":
        configure_cycles_gpu()


if __name__ == "__main__":
    apply_overrides()

"""Universal stateless GPU media/3D worker for RunPod Serverless.

Supports 4 modes:
  - ping: hardware/Blender/OptiX/NVENC health probe
  - blender_render: Cycles (OptiX/CUDA) or EEVEE headless render + optional NVENC/H.264 encode
  - python_job: run any Python/OpenCV/OpenEXR/Pillow/FFmpeg/Blender script on GPU
  - ffmpeg_job: run FFmpeg encode/concat/filtergraph on GPU/high-CPU worker

Transport:
  - Inputs via presigned/public HTTP(S) URLs OR inline base64 (for small jobs/tests)
  - Outputs uploaded via presigned PUT URLs (e.g. Cloudflare R2 / S3) OR returned inline base64 (< 8 MB)
"""
import base64
import glob
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

import requests
import runpod

MAX_INLINE_BYTES = 8 * 1024 * 1024  # keep below RunPod 10 MB payload cap
BLENDER_BIN = "/opt/blender/blender"


def _run(cmd, cwd=None, env=None, timeout=1700):
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    dt = round(time.monotonic() - t0, 3)
    tail = proc.stdout[-4000:] if proc.stdout else ""
    return proc.returncode, dt, tail


def _download_file(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def _upload_file(src: Path, put_url: str, content_type: str = "application/octet-stream"):
    with open(src, "rb") as f:
        r = requests.put(put_url, data=f, headers={"Content-Type": content_type}, timeout=600)
        r.raise_for_status()


def _extract_tar_bytes(data: bytes, workdir: Path):
    archive = workdir / "_input.tar.gz"
    archive.write_bytes(data)
    with tarfile.open(archive, "r:*") as tf:
        tf.extractall(workdir, filter="data")
    archive.unlink(missing_ok=True)


def _stage_inputs(inp: dict, workdir: Path):
    # 1) Tarball bundle via URL
    if inp.get("bundle_url"):
        bundle = workdir / "_bundle.tar"
        _download_file(inp["bundle_url"], bundle)
        with tarfile.open(bundle, "r:*") as tf:
            tf.extractall(workdir, filter="data")
        bundle.unlink(missing_ok=True)

    # 2) Inline base64 tar.gz bundle (great for quick tests / small scenes)
    if inp.get("bundle_b64"):
        _extract_tar_bytes(base64.b64decode(inp["bundle_b64"]), workdir)

    # 3) Individual file downloads: [{"url": "...", "path": "rel/path"}]
    for item in inp.get("files", []):
        target = workdir / item["path"]
        _download_file(item["url"], target)

    # 4) Inline text files: {"rel/path": "content"}
    for rel, content in (inp.get("inline_files") or {}).items():
        target = workdir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def _pack_or_upload_output(out_file: Path, upload_url: str | None, content_type: str = "application/octet-stream"):
    size = out_file.stat().st_size
    if upload_url:
        _upload_file(out_file, upload_url, content_type=content_type)
        return {"uploaded": True, "size_bytes": size, "filename": out_file.name}
    if size <= MAX_INLINE_BYTES:
        return {
            "uploaded": False,
            "size_bytes": size,
            "filename": out_file.name,
            "data_b64": base64.b64encode(out_file.read_bytes()).decode("ascii"),
        }
    raise RuntimeError(
        f"Output {out_file.name} is {size / (1024*1024):.1f} MB (> 8 MB inline limit); supply output_upload_url"
    )


def handle_ping(_inp: dict):
    _, _, gpu_info = _run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
    )
    _, _, blender_ver = _run([BLENDER_BIN, "--version"])
    probe_py = (
        "import bpy, json, tempfile, os\n"
        "prefs = bpy.context.preferences.addons['cycles'].preferences\n"
        "res = {'devices': {}, 'engines': {}}\n"
        "for b in ('OPTIX', 'CUDA'):\n"
        "    try:\n"
        "        prefs.compute_device_type = b; prefs.get_devices()\n"
        "        res['devices'][b] = [d.name for d in prefs.devices if d.type == b]\n"
        "    except Exception as e:\n"
        "        res['devices'][b] = str(e)\n"
        "s = bpy.context.scene\n"
        "s.render.resolution_x = 64; s.render.resolution_y = 64\n"
        "s.render.image_settings.file_format = 'PNG'\n"
        "td = tempfile.mkdtemp()\n"
        "for eng in ('CYCLES', 'BLENDER_EEVEE'):\n"
        "    try:\n"
        "        s.render.engine = eng\n"
        "        if eng == 'CYCLES':\n"
        "            s.cycles.samples = 4\n"
        "            if res['devices'].get('OPTIX'):\n"
        "                prefs.compute_device_type = 'OPTIX'; prefs.get_devices()\n"
        "                for d in prefs.devices: d.use = (d.type == 'OPTIX')\n"
        "                s.cycles.device = 'GPU'\n"
        "        s.render.filepath = os.path.join(td, eng + '.png')\n"
        "        bpy.ops.render.render(write_still=True)\n"
        "        res['engines'][eng] = 'ok'\n"
        "    except Exception as e:\n"
        "        res['engines'][eng] = f'err: {e}'\n"
        "print('PROBE_JSON:' + json.dumps(res))\n"
    )
    rc, dt, probe_out = _run([BLENDER_BIN, "--factory-startup", "-b", "--python-expr", probe_py])
    probe_data = {}
    for line in probe_out.splitlines():
        if line.startswith("PROBE_JSON:"):
            probe_data = json.loads(line.split("PROBE_JSON:", 1)[1])
    _, _, enc_out = _run(["ffmpeg", "-hide_banner", "-encoders"])
    has_nvenc = "h264_nvenc" in enc_out
    return {
        "ok": rc == 0,
        "gpu": gpu_info.strip(),
        "blender": blender_ver.splitlines()[0] if blender_ver else "",
        "cycles_devices": probe_data.get("devices", {}),
        "engine_smoke": probe_data.get("engines", {}),
        "ffmpeg_h264_nvenc": has_nvenc,
        "probe_seconds": dt,
    }


def handle_blender_render(inp: dict):
    with tempfile.TemporaryDirectory(prefix="blend_") as td:
        workdir = Path(td)
        out_dir = workdir / "_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        _stage_inputs(inp, workdir)

        blend_file = inp.get("blend_file")
        script_file = inp.get("script_file")
        if not blend_file and not script_file:
            return {"ok": False, "error": "Provide blend_file and/or script_file"}

        frame_step = max(1, int(inp.get("frame_step") or 1))
        render_opts = {
            "engine": inp.get("engine", "KEEP"),
            "preset": inp.get("preset"),
            "width": inp.get("width"),
            "height": inp.get("height"),
            "max_short_edge": inp.get("max_short_edge"),
            "percentage": inp.get("percentage"),
            "samples": inp.get("samples"),
            "cycles_samples": inp.get("cycles_samples"),
            "eevee_samples": inp.get("eevee_samples"),
            "adaptive_threshold": inp.get("adaptive_threshold"),
            "max_bounces": inp.get("max_bounces"),
            "fps": inp.get("fps"),
            "frame_step": frame_step,
            "file_format": inp.get("file_format", "PNG"),
            "fast_preview": bool(inp.get("fast_preview", False)),
            "output_pattern": str(out_dir / "frame_####"),
        }
        env = dict(os.environ)
        env["STUDIO_RENDER_OPTS"] = json.dumps(render_opts)
        if inp.get("env"):
            env.update({str(k): str(v) for k, v in inp["env"].items()})

        cmd = [BLENDER_BIN, "--factory-startup", "-b"]
        if blend_file:
            cmd.append(str(workdir / blend_file))

        # Run auto_gpu before user script (or before -a / -f)
        if inp.get("auto_gpu", True):
            cmd += ["-P", "/app/auto_gpu.py"]

        if script_file:
            cmd += ["-P", str(workdir / script_file)]

        # Re-apply GPU/OptiX & CLI overrides after user script (in case script reset factory settings)
        if inp.get("auto_gpu", True) and inp.get("invoke_render", True):
            cmd += ["-P", "/app/auto_gpu.py"]

        cmd += ["--python-exit-code", "1"]

        frame_start = inp.get("frame_start")
        frame_end = inp.get("frame_end")
        single_frame = inp.get("frame")

        if inp.get("invoke_render", True):
            cmd += ["-o", str(out_dir / "frame_####")]
            if single_frame is not None:
                cmd += ["-f", str(int(single_frame))]
            elif frame_start is not None and frame_end is not None:
                cmd += ["-s", str(int(frame_start)), "-e", str(int(frame_end))]
                if frame_step > 1:
                    cmd += ["-j", str(frame_step)]
                cmd += ["-a"]
            elif not script_file:
                if frame_step > 1:
                    cmd += ["-j", str(frame_step)]
                cmd += ["-a"]

        extra_args = inp.get("script_args") or []
        if extra_args:
            cmd += ["--", *[str(a) for a in extra_args]]

        rc, render_s, log_tail = _run(cmd, cwd=str(workdir), env=env)
        if rc != 0:
            return {"ok": False, "exit_code": rc, "render_seconds": render_s, "log_tail": log_tail}

        # Collect outputs (either from _out or custom output_glob)
        custom_glob = inp.get("output_glob")
        if custom_glob:
            files = sorted(Path(p) for p in glob.glob(str(workdir / custom_glob), recursive=True) if Path(p).is_file())
        else:
            files = sorted(p for p in out_dir.iterdir() if p.is_file())

        if not files:
            return {"ok": False, "error": "Render succeeded but produced no output files", "render_seconds": render_s, "log_tail": log_tail}

        result = {
            "ok": True,
            "render_seconds": render_s,
            "frame_count": len(files),
            "log_tail": log_tail[-1500:],
        }

        # Optional encode frames directly to MP4 on the worker (tiny transfer!)
        if inp.get("encode_mp4") and len(files) >= 1 and files[0].suffix.lower() in (".png", ".jpg", ".jpeg"):
            fps = int(inp.get("fps", 24))
            crf = int(inp.get("crf", 18))
            in_fps = max(1.0, float(fps) / float(frame_step))
            in_fps_str = f"{in_fps:.6f}".rstrip("0").rstrip(".")
            out_rate_args = ["-r", str(fps)] if frame_step > 1 else []
            mp4_path = workdir / "chunk.mp4"
            # Stage symlinks 000001.ext.. so ffmpeg outputs the EXACT frame count (zero concat dup frames)
            seq_dir = workdir / "_seq"
            seq_dir.mkdir(exist_ok=True)
            ext = files[0].suffix.lower()
            for i, p in enumerate(files, start=1):
                (seq_dir / f"{i:06d}{ext}").symlink_to(p)
            # Prefer hardware NVENC GPU encode (5-8x faster than CPU libx264) with clean libx264 fallback
            nvenc_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-framerate", in_fps_str, "-i", str(seq_dir / f"%06d{ext}"),
                *out_rate_args,
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr",
                "-cq", str(crf), "-b:v", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(mp4_path),
            ]
            ff_rc, ff_s, ff_log = _run(nvenc_cmd, cwd=str(workdir))
            encoder_used = "h264_nvenc"
            if ff_rc != 0:
                ff_cmd = [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-framerate", in_fps_str, "-i", str(seq_dir / f"%06d{ext}"),
                    *out_rate_args,
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v", "libx264", "-preset", "fast",
                    "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(mp4_path),
                ]
                ff_rc, ff_s, ff_log = _run(ff_cmd, cwd=str(workdir))
                encoder_used = "libx264"
            if ff_rc != 0:
                return {"ok": False, "error": "ffmpeg encode failed", "ffmpeg_log": ff_log, "render_seconds": render_s}
            result["encode_seconds"] = ff_s
            result["encoder"] = encoder_used
            result["output"] = _pack_or_upload_output(mp4_path, inp.get("output_upload_url"), "video/mp4")
            return result

        # Single image fast-path
        if len(files) == 1 and not inp.get("force_tar"):
            result["output"] = _pack_or_upload_output(files[0], inp.get("output_upload_url"))
            return result

        # Multi-file tar.gz archive (e.g. EXR plates or PNG sequence)
        tar_path = workdir / "outputs.tar.gz"
        with tarfile.open(tar_path, "w:gz", compresslevel=3) as tf:
            for p in files:
                tf.add(p, arcname=p.relative_to(workdir) if p.is_relative_to(workdir) else p.name)
        result["output"] = _pack_or_upload_output(tar_path, inp.get("output_upload_url"), "application/gzip")
        return result


def handle_python_job(inp: dict):
    with tempfile.TemporaryDirectory(prefix="pyjob_") as td:
        workdir = Path(td)
        _stage_inputs(inp, workdir)
        cmd = inp.get("command")
        if not cmd or not isinstance(cmd, list):
            return {"ok": False, "error": "command must be a list of strings, e.g. ['python3', 'run.py']"}
        env = dict(os.environ)
        if inp.get("env"):
            env.update({str(k): str(v) for k, v in inp["env"].items()})
        rc, dt, log_tail = _run([str(x) for x in cmd], cwd=str(workdir), env=env)
        if rc != 0:
            return {"ok": False, "exit_code": rc, "seconds": dt, "log_tail": log_tail}

        out_glob = inp.get("output_glob", "out/**/*")
        files = sorted(Path(p) for p in glob.glob(str(workdir / out_glob), recursive=True) if Path(p).is_file())
        if not files:
            return {"ok": True, "seconds": dt, "output": None, "log_tail": log_tail[-1500:]}
        if len(files) == 1 and not inp.get("force_tar"):
            out = _pack_or_upload_output(files[0], inp.get("output_upload_url"))
        else:
            tar_path = workdir / "outputs.tar.gz"
            with tarfile.open(tar_path, "w:gz", compresslevel=3) as tf:
                for p in files:
                    tf.add(p, arcname=p.relative_to(workdir))
            out = _pack_or_upload_output(tar_path, inp.get("output_upload_url"), "application/gzip")
        return {"ok": True, "seconds": dt, "file_count": len(files), "output": out, "log_tail": log_tail[-1500:]}


def handle_ffmpeg_job(inp: dict):
    with tempfile.TemporaryDirectory(prefix="ffjob_") as td:
        workdir = Path(td)
        _stage_inputs(inp, workdir)
        args = inp.get("ffmpeg_args")
        out_name = inp.get("output_file", "out.mp4")
        if not args or not isinstance(args, list):
            return {"ok": False, "error": "ffmpeg_args must be a list of strings"}
        rc, dt, log_tail = _run(["ffmpeg", "-y", "-hide_banner", *[str(a) for a in args]], cwd=str(workdir))
        if rc != 0:
            return {"ok": False, "exit_code": rc, "seconds": dt, "log_tail": log_tail}
        out_path = workdir / out_name
        if not out_path.is_file():
            return {"ok": False, "error": f"Expected output {out_name} not found", "log_tail": log_tail}
        out = _pack_or_upload_output(out_path, inp.get("output_upload_url"), "video/mp4")
        return {"ok": True, "seconds": dt, "output": out}


def handler(job):
    inp = job.get("input") or {}
    mode = inp.get("mode", "ping")
    try:
        if mode == "ping":
            return handle_ping(inp)
        if mode == "blender_render":
            return handle_blender_render(inp)
        if mode == "python_job":
            return handle_python_job(inp)
        if mode == "ffmpeg_job":
            return handle_ffmpeg_job(inp)
        return {"ok": False, "error": f"Unknown mode: {mode}"}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})

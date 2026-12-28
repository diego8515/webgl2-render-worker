import base64
from concurrent.futures import ThreadPoolExecutor
import functools
import glob
import http.server
import io
import json
import os
import shutil
import socketserver
import subprocess
import tarfile
import tempfile
import threading
import time
import runpod
from playwright.sync_api import sync_playwright

FLAG_SETS = {
    "vulkan": [
        "--no-sandbox", "--disable-dev-shm-usage", "--headless=new",
        "--use-gl=angle", "--use-angle=vulkan", "--enable-features=Vulkan",
        "--disable-vulkan-surface", "--ignore-gpu-blocklist",
    ],
    "egl_nvidia": [
        "--no-sandbox", "--disable-dev-shm-usage", "--headless=new",
        "--use-gl=angle", "--use-angle=gl-egl", "--enable-gpu-rasterization",
        "--ignore-gpu-blocklist",
    ],
    "gl_egl_direct": [
        "--no-sandbox", "--disable-dev-shm-usage", "--headless=new",
        "--use-gl=egl", "--ignore-gpu-blocklist",
    ],
    "default_gpu": [
        "--no-sandbox", "--disable-dev-shm-usage", "--headless=new",
        "--enable-webgl", "--ignore-gpu-blocklist",
    ],
}

_BEST_FLAG_CACHE = None


def ensure_nvidia_icd():
    nv_files = subprocess.run(
        ["bash", "-lc", "find /usr /lib -maxdepth 4 -name '*nvidia*.so*' 2>/dev/null | head -n 50"],
        capture_output=True, text=True,
    ).stdout.strip()
    if "libEGL_nvidia.so" in nv_files and not os.path.exists("/usr/share/glvnd/egl_vendor.d/10_nvidia.json"):
        os.makedirs("/usr/share/glvnd/egl_vendor.d", exist_ok=True)
        with open("/usr/share/glvnd/egl_vendor.d/10_nvidia.json", "w") as f:
            json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}, f)
    if "libGLX_nvidia.so" in nv_files and not os.path.exists("/usr/share/vulkan/icd.d/nvidia_icd.json"):
        os.makedirs("/usr/share/vulkan/icd.d", exist_ok=True)
        with open("/usr/share/vulkan/icd.d/nvidia_icd.json", "w") as f:
            json.dump({"file_format_version": "1.0.0", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3.0"}}, f)
    return nv_files


def run_probe():
    nv_files = ensure_nvidia_icd()
    info = {}
    info["nvidia_smi"] = subprocess.run(
        ["bash", "-lc", "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1 || true"],
        capture_output=True, text=True,
    ).stdout.strip()
    info["dev_dri"] = glob.glob("/dev/dri/*")
    info["dev_nvidia"] = glob.glob("/dev/nvidia*")
    info["nv_libs"] = subprocess.run(
        ["bash", "-lc", "ldconfig -p | grep -iE 'libEGL_nvidia|libGLX_nvidia|libnvidia-glcore|libcuda|libnvidia-encode' | head -n 20"],
        capture_output=True, text=True,
    ).stdout.strip()
    info["nv_files_sample"] = nv_files.splitlines()[:15]
    info["vulkan_icd"] = glob.glob("/usr/share/vulkan/icd.d/*") + glob.glob("/etc/vulkan/icd.d/*")
    info["egl_vendor"] = glob.glob("/usr/share/glvnd/egl_vendor.d/*")
    info["vulkaninfo_summary"] = subprocess.run(
        ["bash", "-lc", "vulkaninfo --summary 2>&1 | grep -iE 'deviceName|deviceType|driverName|ERROR' | head -n 12"],
        capture_output=True, text=True,
    ).stdout.strip()
    info["nvenc_check"] = subprocess.run(
        ["bash", "-lc", "ffmpeg -hide_banner -f lavfi -i testsrc=duration=1:size=1080x1920:rate=60 -c:v h264_nvenc -f null - 2>&1 | tail -n 3"],
        capture_output=True, text=True,
    ).stdout.strip()

    results = {}
    with sync_playwright() as p:
        for name, args in FLAG_SETS.items():
            try:
                t0 = time.time()
                b = p.chromium.launch(headless=True, args=args)
                page = b.new_page(viewport={"width": 1080, "height": 1920})
                gl_info = page.evaluate("""() => {
                    const c = document.createElement('canvas');
                    c.width = 1080; c.height = 1920;
                    const gl = c.getContext('webgl2');
                    if (!gl) return { webgl2: false };
                    const ext = gl.getExtension('WEBGL_debug_renderer_info');
                    return {
                        webgl2: true,
                        vendor: ext ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR),
                        renderer: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
                    };
                }""")
                bench = page.evaluate("""() => {
                    const c = document.createElement('canvas');
                    c.width = 1080; c.height = 1920;
                    document.body.style.margin = '0';
                    document.body.appendChild(c);
                    const gl = c.getContext('webgl2', { preserveDrawingBuffer: true });
                    if (!gl) return { ok: false };
                    const vs = gl.createShader(gl.VERTEX_SHADER);
                    gl.shaderSource(vs, `#version 300 es
                      const vec2 p[3] = vec2[3](vec2(-1,-1), vec2(3,-1), vec2(-1,3));
                      void main(){ gl_Position = vec4(p[gl_VertexID], 0.0, 1.0); }`);
                    gl.compileShader(vs);
                    const fs = gl.createShader(gl.FRAGMENT_SHADER);
                    gl.shaderSource(fs, `#version 300 es
                      precision highp float;
                      uniform float u_t;
                      out vec4 o;
                      void main(){
                        vec2 uv = gl_FragCoord.xy / vec2(1080.0, 1920.0);
                        float acc = 0.0;
                        for (int i = 0; i < 64; i++) {
                          float fi = float(i);
                          acc += sin(uv.x * 40.0 + fi + u_t) * cos(uv.y * 40.0 - fi * 0.7);
                        }
                        o = vec4(0.5 + 0.5*sin(acc), 0.4 + 0.4*cos(acc*0.5), 0.3, 1.0);
                      }`);
                    gl.compileShader(fs);
                    const prog = gl.createProgram();
                    gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
                    gl.useProgram(prog);
                    const loc = gl.getUniformLocation(prog, 'u_t');
                    const t0 = performance.now();
                    for (let k = 0; k < 20; k++) {
                      gl.uniform1f(loc, k * 0.1);
                      gl.drawArrays(gl.TRIANGLES, 0, 3);
                      gl.finish();
                    }
                    return { ok: true, ms_20_draws: +(performance.now() - t0).toFixed(1) };
                }""")
                t_ss = time.time()
                for _ in range(10):
                    page.screenshot(type="jpeg", quality=95)
                ss_ms = round((time.time() - t_ss) * 1000 / 10, 1)
                b.close()
                results[name] = {
                    "gl": gl_info,
                    "bench": bench,
                    "ms_per_screenshot": ss_ms,
                    "total_s": round(time.time() - t0, 2),
                }
            except Exception as e:
                results[name] = {"error": str(e)[:260]}
    info["chromium_tests"] = results
    return info


def pick_best_flags():
    global _BEST_FLAG_CACHE
    if _BEST_FLAG_CACHE is not None:
        return _BEST_FLAG_CACHE
    ensure_nvidia_icd()
    gpu_name = subprocess.run(
        ["bash", "-lc", "nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true"],
        capture_output=True, text=True,
    ).stdout.strip()
    with sync_playwright() as p:
        # Prefer egl_nvidia first: benchmarked 36% faster than vulkan on RTX 4090 (65.5ms vs 102.9ms)
        for name in ("egl_nvidia", "vulkan", "gl_egl_direct", "default_gpu"):
            args = FLAG_SETS[name]
            try:
                b = p.chromium.launch(headless=True, args=args)
                page = b.new_page(viewport={"width": 320, "height": 320})
                rend = page.evaluate("""() => {
                    const c = document.createElement('canvas');
                    const gl = c.getContext('webgl2');
                    if (!gl) return '';
                    const ext = gl.getExtension('WEBGL_debug_renderer_info');
                    return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
                }""")
                b.close()
                if rend and ("NVIDIA" in rend.upper() or "RTX" in rend.upper() or "L4" in rend.upper() or "TESLA" in rend.upper()):
                    _BEST_FLAG_CACHE = (name, args, f"{rend} [{gpu_name}]" if gpu_name else rend)
                    return _BEST_FLAG_CACHE
            except Exception:
                continue
    _BEST_FLAG_CACHE = ("default_gpu", FLAG_SETS["default_gpu"], f"fallback [{gpu_name}]")
    return _BEST_FLAG_CACHE


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def start_static_server(directory):
    handler = functools.partial(_QuietHandler, directory=directory)
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def extract_bundle(bundle_b64, tmpdir):
    raw = base64.b64decode(bundle_b64)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        tf.extractall(tmpdir)


def render_chunk(inp):
    t_all = time.time()
    flag_name, launch_args, cached_renderer = pick_best_flags()
    width = int(inp.get("width", 1080))
    height = int(inp.get("height", 1920))
    fps = int(inp.get("fps", 60))
    sub = max(1, int(inp.get("sub", 2)))
    c0 = int(inp["c0"])
    c1 = int(inp["c1"])
    html_file = inp["html_file"]
    query = inp.get("query", "f=v&l=0&canal=reel")
    jpeg_quality = int(inp.get("jpeg_quality", 95))
    codec = inp.get("codec", "libx264")
    preset = inp.get("preset", "slow")
    crf = str(inp.get("crf", 17))
    wait_raf = int(inp.get("wait_raf", 2))

    tmpdir = tempfile.mkdtemp(prefix="wgl2_")
    httpd = None
    try:
        extract_bundle(inp["bundle_b64"], tmpdir)
        httpd, port = start_static_server(tmpdir)
        url = f"http://127.0.0.1:{port}/{html_file}" + (f"?{query}" if query else "")
        out_mp4 = os.path.join(tmpdir, "chunk.mp4")
        console_errors = []

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=launch_args)
            page = browser.new_page(viewport={"width": width, "height": height})
            page.set_default_timeout(300000)
            page.on("console", lambda m: console_errors.append(m.text[:300]) if m.type in ("warning", "error") else None)
            page.on("pageerror", lambda e: console_errors.append(str(e)[:300]))

            page.goto(url, wait_until="networkidle", timeout=300000)
            page.evaluate("() => window.listo")
            duracion = page.evaluate("() => window.DURACION || null")
            tiempos = page.evaluate("() => window.TIEMPOS || null")
            gl_renderer = page.evaluate("""() => {
                const c = document.querySelector('canvas');
                const gl = c ? (c.getContext('webgl2') || c.getContext('webgl')) : null;
                if (!gl) return 'no-canvas';
                const ext = gl.getExtension('WEBGL_debug_renderer_info');
                return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
            }""")

            vf = []
            if sub > 1:
                weights = " ".join(["1"] * sub)
                vf = ["-vf", f"tmix=frames={sub}:weights='{weights}',framestep={sub},setpts=N/({fps}*TB)", "-r", str(fps)]

            if codec == "h264_nvenc":
                enc = ["-c:v", "h264_nvenc", "-rc", "vbr", "-cq", crf, "-preset", "p5", "-pix_fmt", "yuv420p"]
            else:
                enc = ["-c:v", "libx264", "-crf", crf, "-preset", preset, "-pix_fmt", "yuv420p"]

            ff_cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "image2pipe", "-framerate", str(fps * sub), "-i", "-",
                *vf, *enc, "-movflags", "+faststart", out_mp4,
            ]
            ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

            total_sub = (c1 - c0) * sub
            t_render = time.time()
            raf_js = (
                "(t) => { window.render(t); return new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))); }"
                if wait_raf >= 2 else
                "(t) => { window.render(t); return new Promise(r => requestAnimationFrame(r)); }"
            )
            for k in range(total_sub):
                t = c0 / fps + k / (fps * sub)
                page.evaluate(raf_js, t)
                buf = page.screenshot(type="jpeg", quality=jpeg_quality)
                ff.stdin.write(buf)
            ff.stdin.close()
            ff_err = ff.stderr.read().decode("utf-8", errors="replace")
            ff_rc = ff.wait()
            render_s = time.time() - t_render
            browser.close()

        if ff_rc != 0:
            raise RuntimeError(f"ffmpeg failed ({ff_rc}): {ff_err[:400]}")

        nb_frames = subprocess.run(
            ["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", out_mp4],
            capture_output=True, text=True,
        ).stdout.strip()

        with open(out_mp4, "rb") as f:
            mp4_bytes = f.read()

        return {
            "ok": True,
            "c0": c0,
            "c1": c1,
            "frames": int(nb_frames) if nb_frames.isdigit() else -1,
            "expected_frames": c1 - c0,
            "bytes": len(mp4_bytes),
            "mp4_b64": base64.b64encode(mp4_bytes).decode("ascii"),
            "render_s": round(render_s, 2),
            "total_s": round(time.time() - t_all, 2),
            "ms_per_subframe": round((render_s * 1000) / max(1, total_sub), 2),
            "flag_set": flag_name,
            "gl_renderer": gl_renderer,
            "cached_renderer": cached_renderer,
            "duracion": duracion,
            "tiempos": tiempos,
            "console_errors": console_errors[:10],
        }
    finally:
        if httpd:
            httpd.shutdown()
            httpd.server_close()
        shutil.rmtree(tmpdir, ignore_errors=True)


def render_photos(inp):
    flag_name, launch_args, _ = pick_best_flags()
    width = int(inp.get("width", 1080))
    height = int(inp.get("height", 1920))
    html_file = inp["html_file"]
    query = inp.get("query", "f=v&l=0&canal=reel")
    times = inp.get("times", [0])
    tmpdir = tempfile.mkdtemp(prefix="wgl2p_")
    httpd = None
    try:
        extract_bundle(inp["bundle_b64"], tmpdir)
        httpd, port = start_static_server(tmpdir)
        url = f"http://127.0.0.1:{port}/{html_file}" + (f"?{query}" if query else "")
        out = {}
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=launch_args)
            page = browser.new_page(viewport={"width": width, "height": height})
            page.goto(url, wait_until="networkidle", timeout=300000)
            page.evaluate("() => window.listo")
            duracion = page.evaluate("() => window.DURACION || null")
            tiempos = page.evaluate("() => window.TIEMPOS || null")
            for t in times:
                page.evaluate("(t) => window.render(t)", float(t))
                page.wait_for_timeout(250)
                png = page.screenshot(type="png")
                out[str(t)] = base64.b64encode(png).decode("ascii")
            browser.close()
        return {"ok": True, "flag_set": flag_name, "duracion": duracion, "tiempos": tiempos, "photos": out}
    finally:
        if httpd:
            httpd.shutdown()
            httpd.server_close()
        shutil.rmtree(tmpdir, ignore_errors=True)


_PW_POOL = ThreadPoolExecutor(max_workers=1)


def _dispatch(inp):
    mode = inp.get("mode", "probe")
    if mode == "probe":
        return run_probe()
    if mode == "render_chunk":
        return render_chunk(inp)
    if mode == "render_photos":
        return render_photos(inp)
    return {"ok": False, "error": f"Unknown mode: {mode}"}


def handler(event):
    inp = event.get("input", {})
    # Run sync Playwright on a clean worker thread outside RunPod's asyncio event loop
    return _PW_POOL.submit(_dispatch, inp).result()


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})

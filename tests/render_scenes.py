"""Exercise presentation, import and color management through the packaged executable."""
import base64
import collections
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib


def png():
    def chunk(kind, value):
        return (struct.pack(">I", len(value)) + kind + value +
                struct.pack(">I", zlib.crc32(kind + value)))

    # One half is opaque orange, the other has the same RGB and zero alpha.
    row = b"\0" + bytes([192, 64, 32, 255]) * 2 + bytes([192, 64, 32, 0]) * 2
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 6, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(row * 4)) + chunk(b"IEND", b""))


def fixtures(root):
    verts = [(-1,-1,0,0,1), (1,-1,0,1,1), (1,1,0,1,0), (-1,1,0,0,0)]
    image = png()
    geometry = b"".join(struct.pack("<5f", *v) for v in verts) + struct.pack("<6H", 0,1,2,0,2,3)
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"children": [1], "translation": [5,0,0]}, {"mesh": 0, "scale": [-1,1,1]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
        "materials": [{"alphaMode": "MASK", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "textures": [{"source": 0}], "images": [{"uri": "color%20map.png"}],
        "buffers": [{"uri": "mesh.bin", "byteLength": len(geometry)}],
        "bufferViews": [{"buffer": 0, "byteLength": 80, "byteStride": 20},
                        {"buffer": 0, "byteOffset": 80, "byteLength": 12}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
                       "min": [-1,-1,0], "max": [1,1,0]},
                      {"bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 4, "type": "VEC2"},
                      {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"}]
    }
    (root / "mesh.bin").write_bytes(geometry)
    (root / "color map.png").write_bytes(image)
    (root / "external.gltf").write_text(json.dumps(doc))
    doc["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(geometry).decode()
    doc["images"][0]["uri"] = "data:image/png;base64," + base64.b64encode(image).decode()
    (root / "embedded.gltf").write_text(json.dumps(doc))
    blob = geometry + image
    doc["buffers"] = [{"byteLength": len(blob)}]
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(geometry), "byteLength": len(image)})
    doc["images"] = [{"mimeType": "image/png", "bufferView": 2}]
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    blob += bytes(-len(blob) % 4)
    (root / "packed.glb").write_bytes(struct.pack("<4sIIII", b"glTF", 2, 28+len(text)+len(blob), len(text), 0x4E4F534A)
                                     + text + struct.pack("<II", len(blob), 0x004E4942) + blob)


def run_suite(exe, root):
    fixtures(root)
    env = os.environ.copy()
    # Run synchronization validation in addition to the core validation layer.
    env["VK_LAYER_ENABLES"] = "VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"

    def run(*args, error=None):
        cmd = [exe, "--require-validation", "--shadow-size", "512", "--present", "fifo", "--size", "192", "128", *args]
        proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=40)
        log = proc.stdout + proc.stderr
        if ("[ERROR] Vulkan:" in log or (error is None and proc.returncode != 0) or
                (error is not None and (proc.returncode == 0 or error not in log))):
            raise AssertionError(f"{cmd}\n{log}")
        return log

    def capture(*args):
        path = root / "frame.ppm"
        path.unlink(missing_ok=True)
        run("--capture", str(path), *args)
        magic, size, maxval, rgb = path.read_bytes().split(b"\n", 3)
        w, h = map(int, size.split())
        assert (magic, maxval, len(rgb)) == (b"P6", b"255", 3*w*h)
        return w, h, rgb

    w, h, studio = capture("--frames", "8", "--resize-at", "3", "224", "144")
    assert (w,h) == (224,144)
    assert len(set(zip(studio[::3], studio[1::3], studio[2::3]))) > 128
    _, _, lit = capture()
    _, _, dark = capture("--exposure", "-2")
    assert sum(dark) < sum(lit)
    _, _, with_shadow = capture("--view", "shadow")
    _, _, without_shadow = capture("--view", "shadow", "--no-shadows")
    assert sum(without_shadow) > sum(with_shadow)

    expected = None
    for model in ("external.gltf", "embedded.gltf", "packed.glb"):
        w,h,rgb = capture("--model", model, "--view", "albedo", "--frames", "4")
        assert expected is None or expected == rgb, model
        expected = rgb
        colors = collections.Counter(zip(rgb[::3], rgb[1::3], rgb[2::3]))
        orange = sum(n for c,n in colors.items() if max(abs(x-y) for x,y in zip(c,(192,64,32))) <= 2)
        assert 500 < orange < w*h/3, (model, orange)
        def pixel(x,y):
            offset = (w*y+x)*3
            return rgb[offset:offset+3]
        assert pixel(w//2-w//10,h//2) == pixel(0,0), "masked side should show background"
        assert pixel(w//2+w//10,h//2) != pixel(0,0), "mirrored visible side is missing"

    (root/"white.hdr").write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n" + bytes([128,128,128,129])*2)
    _,_,probe = capture("--environment","white.hdr","--env-intensity","0")
    _,_,bright = capture("--environment","white.hdr","--env-intensity","1")
    assert sum(bright) > sum(probe)
    run("--model", "missing.gltf", "--frames", "1", error="missing, empty or oversized")
    doc = json.loads((root/"external.gltf").read_text())
    doc["materials"][0]["alphaMode"] = "BLEND"
    (root/"blend.gltf").write_text(json.dumps(doc))
    bw, bh, brgb = capture("--model", "blend.gltf", "--view", "albedo", "--frames", "2")
    def bpixel(x, y):
        offset = (bw * y + x) * 3
        return brgb[offset:offset + 3]
    assert bpixel(bw // 2 - bw // 10, bh // 2) == bpixel(0, 0), "transparent side should show background"
    assert bpixel(bw // 2 + bw // 10, bh // 2) != bpixel(0, 0), "opaque side of blended mesh is missing"
    doc["materials"][0]["alphaMode"] = "MASK"
    # The first primitive has already allocated textures and geometry when the second fails.
    doc["meshes"][0]["primitives"].append(dict(doc["meshes"][0]["primitives"][0], mode=1))
    (root/"partial.gltf").write_text(json.dumps(doc))
    run("--model", "partial.gltf", "--frames", "1", error="static triangle primitive")
    doc["meshes"][0]["primitives"].pop()
    doc["accessors"][0]["count"] = 40
    (root/"bad-range.gltf").write_text(json.dumps(doc))
    run("--model", "bad-range.gltf", "--frames", "1", error="invalid accessor range")
    doc["buffers"][0]["uri"] = "../outside.bin"
    (root/"escape.gltf").write_text(json.dumps(doc))
    run("--model", "escape.gltf", "--frames", "1", error="leaves asset directory")
    print("Passed display resize, frame capture, exposure, shadow, HDR, alpha-blend and textured asset checks.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        run_suite(str(Path(sys.argv[1]).resolve()), Path(directory))

"""Build (or reuse) the inkling_kv12s SM120 CUDA decode attention extension with torch.utils.cpp_extension.

Sources: csrc/kv12s_decode_ext.cu. Built into <cache>/<tag>/, <cache> = INKLING_KV12S_CACHE
(default ~/.cache/inkling-kv12s, i.e. /root/.cache/inkling-kv12s in the container), <tag> a hash
of the source, flags, and torch/CUDA versions.

    python3 -m inkling_kv12s.build      # build now (no GPU needed); prints the path
"""

import hashlib
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = (os.path.join(HERE, "csrc", "kv12s_decode_ext.cu"),)
NAME = "inkling_kv12s_decode_ext"

_UNDEF = (
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
)


def default_cache_dir():
    return os.path.join(os.path.expanduser("~"), ".cache", "inkling-kv12s")


def cuda_flags(arch="120a"):
    return [
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
        "-O3",
        "-std=c++20",
        "--expt-relaxed-constexpr",
        "-lineinfo",
        *_UNDEF,
    ]


def build_tag(flags, torch_version, cuda_version):
    h = hashlib.sha256()
    for path in SOURCES:
        with open(path, "rb") as f:
            h.update(os.path.basename(path).encode() + b"\0" + f.read() + b"\0")
    h.update("\0".join(flags).encode())
    h.update(f"\0{torch_version}\0{cuda_version}".encode())
    return h.hexdigest()[:16]


_EXT = None
INFO = {}


def load(cache_dir=None, arch="120a", verbose=False):
    """Import the extension, building it first when <cache>/<tag> holds no build of these inputs."""
    global _EXT
    if _EXT is not None:
        return _EXT
    import torch
    from torch.utils import cpp_extension

    flags = cuda_flags(arch)
    if verbose:
        flags = flags + ["-Xptxas=-v"]
    tag = build_tag(flags, torch.__version__, torch.version.cuda)
    build_dir = os.path.join(cache_dir or default_cache_dir(), tag)
    os.makedirs(build_dir, exist_ok=True)
    cached = any(f.endswith(".so") and f.startswith(NAME) for f in os.listdir(build_dir))
    t0 = time.monotonic()
    try:
        ext = cpp_extension.load(
            name=NAME,
            sources=list(SOURCES),
            extra_cuda_cflags=flags,
            extra_include_paths=[os.path.join(HERE, "csrc")],
            build_directory=build_dir,
            verbose=verbose,
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"inkling_kv12s: building the CUDA decode extension in {build_dir} failed: {exc}") from exc
    for attr in ("partials_cuda", "kernel_info"):
        if not callable(getattr(ext, attr, None)):
            raise RuntimeError(f"inkling_kv12s: extension in {build_dir} lacks {attr}()")
    INFO.update(build_dir=build_dir, cached=cached, seconds=time.monotonic() - t0, tag=tag)
    _EXT = ext
    return ext


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cache", default=os.environ.get("INKLING_KV12S_CACHE") or default_cache_dir())
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args(argv)
    load(a.cache, verbose=a.verbose)
    print(
        f"inkling_kv12s CUDA decode extension {'reused' if INFO['cached'] else 'built'} "
        f"in {INFO['seconds']:.1f} s: {INFO['build_dir']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

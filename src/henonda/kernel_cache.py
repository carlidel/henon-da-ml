"""On-disk cache of compiled xobjects CPU kernels.

Every xtrack tracker that contains ``xt.Henonmap`` (not in the prebuilt
kernels) and every ``xtrack.chaos`` state compiles its C kernels on first use,
about 40 s each on the cloud container. A Snakemake run starts many short
processes, so the study caches the compiled modules on disk.

:func:`enable` wraps ``xo.ContextCpu.build_kernels``: it generates the
specialised source exactly as xobjects does, hashes it together with the C
declarations, the compiler/linker flags, the kernel signatures and the content
of every C header shipped with xobjects, xtrack and xpart (``#include`` lines
are expanded by the compiler, not by Python), and compiles under the module
name ``hk_<hash>`` in the cache directory only when no such module exists.
A file lock serialises concurrent compilations of the same key. Results are
bit-identical to an uncached build: the same source is compiled with the same
flags. Set ``HENONDA_KERNEL_CACHE=off`` to disable; any other value is the
cache directory (default ``~/.cache/henonda/kernels``).
"""

from __future__ import annotations

import fcntl
import functools
import hashlib
import os
from pathlib import Path

_ENABLED = False


def cache_dir() -> Path | None:
    val = os.environ.get("HENONDA_KERNEL_CACHE", "")
    if val.lower() in ("off", "0", "false", "no"):
        return None
    return Path(val) if val else Path.home() / ".cache" / "henonda" / "kernels"


@functools.lru_cache(maxsize=1)
def _headers_digest() -> str:
    import xobjects
    import xpart
    import xtrack

    hh = hashlib.sha256()
    for pkg in (xobjects, xtrack, xpart):
        root = Path(pkg.__file__).parent
        for path in sorted(root.rglob("*.h")):
            hh.update(str(path.relative_to(root)).encode())
            hh.update(path.read_bytes())
    return hh.hexdigest()


def _key(cdefs: str, specialized_source: str, kernel_descriptions, flags) -> str:
    hh = hashlib.sha256()
    hh.update(_headers_digest().encode())
    hh.update(cdefs.encode())
    hh.update(specialized_source.encode())
    for name in sorted(kernel_descriptions):
        kk = kernel_descriptions[name]
        hh.update(name.encode())
        hh.update(str(kk.c_name).encode())
        hh.update(repr([(a.name, a.atype.__name__, a.pointer, a.const) for a in kk.args]).encode())
        hh.update(repr(kk.ret.atype.__name__ if kk.ret is not None else None).encode())
    hh.update(repr(flags).encode())
    return hh.hexdigest()[:32]


def enable() -> bool:
    """Install the cache (idempotent). Returns True if active."""
    global _ENABLED
    if _ENABLED:
        return True
    root = cache_dir()
    if root is None:
        return False
    import xobjects as xo
    from xobjects.context import classes_from_kernels, sort_classes

    original = xo.ContextCpu.build_kernels

    @functools.wraps(original)
    def build_kernels(self, kernel_descriptions, module_name=None, containing_dir=".",
                      sources=None, specialize=True, apply_to_source=(), save_source_as=None,
                      extra_compile_args=(), extra_link_args=(), extra_include_dirs=(),
                      extra_libraries=(), extra_library_dirs=(), preload_libraries=(),
                      extra_cdef="", extra_classes=(), extra_headers=(), compile=True,
                      compiler_language="c", extra_source_files=None):
        kwargs = dict(
            sources=sources, specialize=specialize, apply_to_source=apply_to_source,
            save_source_as=save_source_as, extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args, extra_include_dirs=extra_include_dirs,
            extra_libraries=extra_libraries, extra_library_dirs=extra_library_dirs,
            preload_libraries=preload_libraries, extra_cdef=extra_cdef,
            extra_classes=extra_classes, extra_headers=extra_headers, compile=compile,
            compiler_language=compiler_language, extra_source_files=extra_source_files,
        )
        if module_name is not None or not compile or extra_source_files:
            return original(self, kernel_descriptions, module_name=module_name,
                            containing_dir=containing_dir, **kwargs)
        # Same preprocessing as ContextCpu.build_kernels
        classes = list(classes_from_kernels(kernel_descriptions)) + list(extra_classes)
        classes = sort_classes(classes)
        cls_for_name = {cls.__name__: cls for cls in classes}
        for kernel in kernel_descriptions.values():
            for arg in kernel.args:
                arg.atype = cls_for_name.get(arg.atype.__name__, arg.atype)
        source, specialized = self._build_sources(
            sources=sources, classes=classes, extra_headers=extra_headers,
            apply_to_source=apply_to_source, specialize=specialize,
        )
        cdefs = "\n".join(cls._gen_c_decl({}) for cls in classes) + "\n" + extra_cdef
        flags = (tuple(extra_compile_args), tuple(extra_link_args), tuple(extra_include_dirs),
                 tuple(extra_libraries), tuple(extra_library_dirs), compiler_language,
                 self.openmp_enabled, tuple(str(p) for p in preload_libraries))
        name = "hk_" + _key(cdefs, specialized, kernel_descriptions, flags)
        root.mkdir(parents=True, exist_ok=True)
        with open(root / (name + ".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not any(root.glob(name + ".*.so")) and not (root / (name + ".so")).exists():
                return original(self, kernel_descriptions, module_name=name,
                                containing_dir=str(root), **kwargs)
        out = self.kernels_from_file(name, kernel_descriptions, containing_dir=str(root),
                                     preload_libraries=preload_libraries)
        for pyname, kernel in out.items():
            kernel.source = source
            kernel.specialized_source = specialized
            kernel.description.pyname = pyname
        return out

    xo.ContextCpu.build_kernels = build_kernels
    _ENABLED = True
    return True

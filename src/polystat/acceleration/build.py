"""Explicit offline CPU builds. No compiler is invoked on import or during computation."""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
ENGINES = ("c", "cpp", "rust")


def filename(engine):
    """Select the dynamic library suffix for this Python host.

    Parameters
    ----------
    engine : str
        Portable source implementation to compile or load.
    """
    if engine not in ENGINES:
        raise ValueError(f"Unknown native engine {engine!r}.")
    suffix = ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
    return f"polystat_{engine}{suffix}"


def default_directory():
    """Isolate user-built libraries by Python environment and host platform."""
    return Path(sys.prefix) / "polystat-native" / sysconfig.get_platform()


def _msvc(target):
    """Resolve the installed Windows SDK, compiler and standard library through setuptools.

    Parameters
    ----------
    target : str
        Native Windows CPU target for the compiler toolchain.
    """
    try:
        from setuptools._distutils.compilers.C.msvc import _get_vc_env
    except ImportError:
        from setuptools._distutils._msvccompiler import _get_vc_env
    arch = {"x64": "x86_amd64", "x86": "x86", "arm64": "x86_arm64", "arm": "x86_arm"}[target]
    env = os.environ.copy()
    env.update({k.upper(): v for k,v in _get_vc_env(arch).items()})
    return env


def _check_machine(library, target):
    """Reject mislabeled Windows wheels even if an existing SDK selected a different CPU.

    Parameters
    ----------
    library : pathlib.Path
        Compiled Windows binary to inspect without loading it.
    target : str
        Expected machine family for the DLL.
    """
    machines = {"x86":0x14C, "x64":0x8664, "arm":0x1C4, "arm64":0xAA64}
    with library.open("rb") as file:
        file.seek(0x3C)
        file.seek(struct.unpack("<I",file.read(4))[0])
        signature, code = struct.unpack("<4sH",file.read(6))
    if signature != b"PE\0\0" or code != machines[target]:
        raise RuntimeError(f"Native library does not match the requested {target} architecture.")


def compile_engine(engine, output, *, target=None):
    """Build one shared library in isolation and replace the destination only on success.

    Parameters
    ----------
    engine : str
        c, cpp or rust. Rust uses the standard library only and never invokes Cargo.
    output : path-like
        Directory for completed shared objects. Keep cross-builds separate from host binaries.
    target : str, optional
        MSVC target for C/C++ cross compilation. Other systems use the active CC/CXX toolchain.
    """
    destination = Path(output).resolve() / filename(engine)
    host = {"win32":"x86", "win-amd64":"x64", "win-arm64":"arm64", "win-arm32":"arm"}
    if target and (os.name != "nt" or engine == "rust"):
        raise ValueError("An explicit target requires MSVC and a C or C++ source.")
    destination.parent.mkdir(exist_ok=True, parents=True)
    env = os.environ.copy()
    with TemporaryDirectory(dir=destination.parent) as tmp:
        library = Path(tmp)/destination.name
        source = ROOT/"native"/("kernels."+("rs" if engine == "rust" else engine))
        if engine == "rust":
            cmd = ["rustc", "--edition=2021", "--crate-type=cdylib", "-C", "opt-level=3",
                   "-C", "panic=abort", str(source), "-o", str(library)]
        elif os.name == "nt" and (target or not os.environ.get("CXX" if engine=="cpp" else "CC")
                                  or Path(os.environ.get("CXX" if engine=="cpp" else "CC","")).stem.lower()
                                  in ("cl","clang-cl")):
            env = _msvc(target or host[sysconfig.get_platform()])
            compiler = shutil.which("cl.exe", path=env["PATH"])
            if not compiler:
                raise RuntimeError("The MSVC compiler was not found in the selected toolchain.")
            cmd = [compiler, "/nologo", "/O2", "/fp:precise", "/MT", "/LD",
                   "/std:c++17" if engine == "cpp" else "/std:c11", str(source),
                   "/link", "/OUT:"+str(library)]
        else:
            compiler = os.environ.get("CXX","c++") if engine == "cpp" else os.environ.get("CC","cc")
            cmd = shlex.split(compiler) + ["-std=c++17" if engine == "cpp" else "-std=c11",
                  "-O3", "-fno-fast-math", "-ffp-contract=off", "-fPIC",
                  "-dynamiclib" if sys.platform == "darwin" else "-shared",
                  str(source), "-o", str(library), "-lm"]
            if sys.platform == "darwin":
                cmd.extend(shlex.split(os.environ.get("ARCHFLAGS","")))
        subprocess.run(cmd, check=True, cwd=tmp, env=env)
        if os.name == "nt":
            _check_machine(library, target or host[sysconfig.get_platform()])
        os.replace(library, destination)
    return destination


def main():
    """Compile exactly the requested engines, reporting the local installation paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=ENGINES, nargs="+", required=True)
    parser.add_argument("--output", type=Path, help="Override the local installation directory.")
    parser.add_argument("--target", choices=("x86","x64","arm64","arm"), help="MSVC cross-build target.")
    options = parser.parse_args()
    if options.target and not options.output:
        parser.error("--target requires a separate --output directory.")
    for name in dict.fromkeys(options.engine):
        print(compile_engine(name, options.output or default_directory(), target=options.target))


if __name__ == "__main__":
    main()

"""Optional platform wheel hook. Standard builds stay pure Python and require no compiler."""
import os
from pathlib import Path
import runpy
import sysconfig

from setuptools import Distribution, setup

selected = tuple(dict.fromkeys(item.strip() for item in
                os.environ.get("POLYSTAT_BUILD_NATIVE", "").split(",") if item.strip()))
options = {}
if selected:
    from setuptools.command.bdist_wheel import bdist_wheel
    from setuptools.command.build_py import build_py

    build_native = runpy.run_path(str(Path(__file__).parent / "src/polystat/acceleration/build.py"))
    if set(selected).difference(build_native["ENGINES"]):
        raise ValueError("POLYSTAT_BUILD_NATIVE accepts only comma-separated c,cpp,rust.")
    target = os.environ.get("POLYSTAT_MSVC_TARGET")
    windows_tags = {"x86":"win32", "x64":"win_amd64", "arm64":"win_arm64", "arm":"win_arm32"}
    if target and (os.name != "nt" or target not in windows_tags or "rust" in selected):
        raise ValueError("POLYSTAT_MSVC_TARGET requires Windows, C/C++ and x86, x64, arm or arm64.")
    if "rust" in selected and "universal2" in sysconfig.get_platform():
        raise ValueError("Build Rust separately on each macOS architecture.")

    class PlatformDistribution(Distribution):
        """Install the package in platlib when bundling non-Python shared objects."""

        def has_ext_modules(self):
            """Select a platform-dependent build directory."""
            return True

    class NativeBuild(build_py):
        """Compile only in the isolated build tree, never in the Python source package."""

        def run(self):
            """Rebuild the selected libraries, excluding stale engines from previous builds."""
            super().run()
            directory = Path(self.build_lib)/"polystat"/"acceleration"/"_lib"
            for name in build_native["ENGINES"]:
                path = directory/build_native["filename"](name)
                if name in selected:
                    build_native["compile_engine"](name, directory, target=target)
                elif path.is_file():
                    path.unlink()

    class PlatformWheel(bdist_wheel):
        """Keep Python ABI independence but retain the operating system and CPU platform."""

        def get_tag(self):
            """Use the host platform selected by the wheel builder."""
            return "py3", "none", windows_tags[target] if target else super().get_tag()[2]

    options.update(distclass=PlatformDistribution,
                   cmdclass={"build_py": NativeBuild, "bdist_wheel": PlatformWheel})

setup(**options)

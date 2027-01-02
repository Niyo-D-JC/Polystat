"""Inspect portable and native release archives offline, without importing or installing them."""
import argparse
from email import message_from_bytes
import hashlib
import json
from pathlib import Path
import struct
import tarfile
import zipfile

SOURCES = {"kernels.c","kernels.cpp","kernels.h","kernels.rs"}
PREFIX = "polystat/acceleration/"
MACHINES = {
    "win32":"x86","win_amd64":"x86_64","win_arm64":"arm64","win_arm32":"arm",
    "x86_64":"x86_64","arm64":"arm64","aarch64":"arm64","i686":"x86",
    "i386":"x86","armv7l":"arm","armv6l":"arm","ppc64le":"ppc64","s390x":"s390x",
    "riscv64":"riscv64","universal2":"universal2",
}


def require(condition, message):
    """Raise even when Python runs with optimization enabled."""
    if not condition:
        raise ValueError(message)


def machine(data):
    """Identify common PE, ELF and Mach-O CPUs using the binary header alone."""
    if data[:2] == b"MZ":
        pos = struct.unpack_from("<I",data,0x3c)[0]
        signature, code = struct.unpack_from("<4sH",data,pos)
        require(signature == b"PE\0\0","Bad Windows signature")
        return "windows", {0x14c:"x86",0x8664:"x86_64",0x1c4:"arm",0xaa64:"arm64"}[code]
    if data[:4] == b"\x7fELF":
        endian = {1:"<",2:">"}[data[5]]
        code = struct.unpack_from(endian+"H",data,18)[0]
        return "elf", {3:"x86",62:"x86_64",40:"arm",183:"arm64",21:"ppc64",22:"s390x",243:"riscv64"}[code]
    magic = struct.unpack_from(">I",data)[0]
    if magic in (0xCAFEBABE,0xCAFEBABF):
        count = struct.unpack_from(">I",data,4)[0]
        stride = 20 if magic == 0xCAFEBABE else 32
        cpus = {struct.unpack_from(">I",data,8+stride*i)[0] for i in range(count)}
        require({0x01000007,0x0100000C} <= cpus,"Incomplete universal2 binary")
        return "macos", "universal2"
    require(magic in (0xCFFAEDFE,0xCEFAEDFE),"Unknown shared library format")
    code = struct.unpack_from("<I",data,4)[0]
    return "macos",{0x01000007:"x86_64",0x0100000C:"arm64",7:"x86",12:"arm"}[code]


def check_wheel(path):
    """Verify wheel contents, platform tags and actual compiled architectures."""
    platforms = path.stem.rsplit("-",1)[1].split(".")
    with zipfile.ZipFile(path) as wheel:
        require(wheel.testzip() is None,"Damaged zip entry")
        files = set(wheel.namelist())
        require(all(PREFIX+"native/"+s in files for s in SOURCES),"Missing packaged source")
        header, = [s for s in files if s.endswith(".dist-info/WHEEL")]
        metadata = message_from_bytes(wheel.read(header))
        tags = metadata.get_all("Tag",[])
        require(all("py3-none-"+p in tags for p in platforms),"Wheel tag mismatch")
        binaries = sorted(n for n in files if n.endswith((".dll",".so",".pyd",".dylib")))
        if platforms == ["any"]:
            require(not binaries and metadata["Root-Is-Purelib"]=="true","Binary in portable wheel")
        else:
            require(metadata["Root-Is-Purelib"]=="false","Native wheel marked as pure")
            own = [n for n in binaries if n.startswith(PREFIX+"_lib/")]
            require(own,"Missing Polystat libraries")
            for name in own:
                system, arch = machine(wheel.read(name))
                for tag in platforms:
                    family = "windows" if tag.startswith("win") else "macos" if tag.startswith("macosx") else "elf"
                    cpu = next((MACHINES[k] for k in MACHINES if tag == k or tag.endswith("_"+k)),None)
                    require((system,arch)==(family,cpu),f"{name} has {system}/{arch} but tag is {tag}")
        return binaries


def check(path):
    """Inspect one wheel or source distribution and compute a local integrity manifest."""
    if path.suffix==".whl":
        binaries = check_wheel(path)
    else:
        with tarfile.open(path,"r:gz") as archive:
            files = {s.partition("/")[2] for s in archive.getnames()}
            require({"setup.py","README.md","pyproject.toml"}<=files,"Incomplete sdist")
            require(all("src/"+PREFIX+"native/"+s in files for s in SOURCES),"Missing source")
            require(not any(s.endswith((".dll",".so",".dylib",".pyd")) for s in files),
                    "Binary in source distribution")
            binaries = []
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),native=binaries)


def main():
    """Inspect exactly the selected local artifacts and optionally save their hashes."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths",type=Path,nargs="+",help="Archive files or directories of local builds")
    cli.add_argument("--json",type=Path)
    args = cli.parse_args()
    outputs = {}
    for value in args.paths:
        files = ([value] if value.is_file() else
                 sorted([*value.glob("*.whl"),*value.glob("*.tar.gz")]))
        require(files,f"No build archives in {value}")
        for path in files:
            require(path.name not in outputs,"Duplicate artifact name")
            outputs[path.name] = check(path)
            print("OK",path.name)
    if args.json:
        args.json.write_text(json.dumps(outputs,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()

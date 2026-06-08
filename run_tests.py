#!/usr/bin/env python3
"""
ptxas / nvcc architectural-feature test harness.

Compiles a suite of small CUDA kernels (mostly inline PTX) that exercise
architecture-specific features introduced across NVIDIA GPU generations
(Ampere, Hopper, Blackwell, and -- when the toolkit supports it -- Rubin),
then validates the *binaries* with cuobjdump.

The whole suite runs on a machine **without any GPU**: nvcc/ptxas turn the
source into a cubin/fatbin and cuobjdump disassembles it back to PTX and SASS.
No kernel is ever launched, so a driver/device is not required.

For every test we check, in order:

  1. nvcc + ptxas successfully produce a fatbin for the target architecture.
     (This alone proves ptxas can *generate a binary using the feature*.)
  2. `cuobjdump -ptx`  on the fatbin contains the expected PTX instruction(s).
  3. `cuobjdump -sass` on the fatbin contains the expected SASS mnemonic(s),
     when we are confident about the mnemonic for that feature.
  4. The fatbin actually targets the requested SM (architecture sanity check).

Tests whose target architecture is not supported by the installed toolkit are
reported as SKIP rather than FAIL, so an old toolkit still passes its subset.

Test metadata lives inside each .cu file as `//@ key: value` comments -- see
tests/README or any existing test for the format.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TESTS_DIR = ROOT / "tests"
BUILD_DIR = ROOT / "build"

# Family ordering / canonical names (used for grouping + --family filtering).
FAMILY_ORDER = ["Ampere", "Hopper", "Blackwell", "Rubin", "Other"]
DIR_TO_FAMILY = {
    "ampere": "Ampere",
    "hopper": "Hopper",
    "blackwell": "Blackwell",
    "rubin": "Rubin",
}


# --------------------------------------------------------------------------- #
# Pretty printing
# --------------------------------------------------------------------------- #
class C:
    """ANSI colours, auto-disabled when stdout is not a tty or NO_COLOR is set."""

    enabled = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    CYAN = "\033[36m"

    @classmethod
    def wrap(cls, code: str, text: str) -> str:
        if not cls.enabled:
            return text
        return f"{code}{text}{cls.RESET}"


def green(t): return C.wrap(C.GREEN, t)
def red(t): return C.wrap(C.RED, t)
def yellow(t): return C.wrap(C.YELLOW, t)
def cyan(t): return C.wrap(C.CYAN, t)
def bold(t): return C.wrap(C.BOLD, t)
def dim(t): return C.wrap(C.DIM, t)


# --------------------------------------------------------------------------- #
# Toolchain discovery
# --------------------------------------------------------------------------- #
@dataclass
class Toolchain:
    nvcc: str
    cuobjdump: str
    version: str = ""
    nvdisasm: str | None = None   # cuobjdump -sass shells out to this; optional

    @property
    def cuda_version_tuple(self):
        m = re.search(r"release (\d+)\.(\d+)", self.version)
        if m:
            return (int(m.group(1)), int(m.group(2)))
        return (0, 0)


def find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    # Fall back to common CUDA install locations.
    candidates = []
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home:
        candidates.append(Path(cuda_home) / "bin" / name)
    candidates.append(Path("/usr/local/cuda/bin") / name)
    for base in sorted(Path("/usr/local").glob("cuda-*"), reverse=True):
        candidates.append(base / "bin" / name)
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    return None


def discover_toolchain() -> Toolchain | None:
    nvcc = find_tool("nvcc")
    cuobjdump = find_tool("cuobjdump")
    if not nvcc or not cuobjdump:
        return None
    try:
        ver = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout
    except OSError:
        ver = ""
    return Toolchain(nvcc=nvcc, cuobjdump=cuobjdump, version=ver,
                     nvdisasm=find_tool("nvdisasm"))


# --------------------------------------------------------------------------- #
# Architecture helpers
# --------------------------------------------------------------------------- #
def arch_to_virtual_real(arch: str) -> tuple[str, str]:
    """'sm_90a' -> ('compute_90a', 'sm_90a')."""
    suffix = arch.split("_", 1)[1]  # '90a' / '80'
    return f"compute_{suffix}", f"sm_{suffix}"


def gencode_flags(arch: str) -> list[str]:
    """Embed both SASS (sm_) and PTX (compute_) so cuobjdump can dump both."""
    virt, real = arch_to_virtual_real(arch)
    return [
        "-gencode", f"arch={virt},code={real}",
        "-gencode", f"arch={virt},code={virt}",
    ]


# Accelerated/family targets that --list-gpu-code may omit, so we probe them.
ACCEL_PROBE = ["sm_90a", "sm_100a", "sm_101a", "sm_103a", "sm_120a", "sm_121a"]

# Candidate SM codes a future "Rubin"-class target might use. NVIDIA has NOT
# published Rubin's compute capability, so these are best-effort guesses: a test
# using `//@ arch_any:` activates on whichever the installed toolkit actually
# supports, and `--list-arch` reveals the real one once a toolkit ships it.
RUBIN_CANDIDATES = ["sm_110a", "sm_110", "sm_115a", "sm_115", "sm_130a", "sm_130"]

_ARCH_SUPPORT_CACHE: dict[str, bool] = {}


def arch_supported(tc: Toolchain, arch: str) -> bool:
    """Probe whether the installed nvcc/ptxas can target `arch` at all."""
    if arch in _ARCH_SUPPORT_CACHE:
        return _ARCH_SUPPORT_CACHE[arch]
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "probe.cu"
        src.write_text("extern \"C\" __global__ void probe(){}\n")
        out = Path(td) / "probe.fatbin"
        cmd = [tc.nvcc, "-fatbin", str(src), "-o", str(out), *gencode_flags(arch)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        ok = res.returncode == 0 and out.exists()
    _ARCH_SUPPORT_CACHE[arch] = ok
    return ok


def list_supported_arches(tc: Toolchain) -> list[str]:
    """Best-effort: ask nvcc which gpu codes it knows, then probe accelerated ones."""
    arches: list[str] = []
    try:
        res = subprocess.run([tc.nvcc, "--list-gpu-code"], capture_output=True, text=True)
        arches = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("sm_")]
    except OSError:
        pass
    # Accelerated / family-specific targets are not always listed -- probe them,
    # along with the speculative next-gen ("Rubin") candidates so a fresh toolkit
    # reveals the real one here.
    for extra in ACCEL_PROBE + RUBIN_CANDIDATES:
        if extra not in arches and arch_supported(tc, extra):
            arches.append(extra)
    return sorted(set(arches))


# --------------------------------------------------------------------------- #
# Test model
# --------------------------------------------------------------------------- #
@dataclass
class Test:
    path: Path
    name: str
    family: str
    arch: str                       # primary/display target (first candidate)
    arch_candidates: list[str] = field(default_factory=list)
    desc: str = ""
    feature: str = ""
    expect_ptx: list[str] = field(default_factory=list)
    expect_sass: list[str] = field(default_factory=list)
    expect_sass_any: list[str] = field(default_factory=list)


# Metadata must be the first non-space content on the line ("//@ key: value"),
# so that an incidental "//@ ..." inside prose/back-ticks is not parsed.
META_RE = re.compile(r"^\s*//@\s*([a-zA-Z_]+)\s*:\s*(.*?)\s*$")


def parse_test(path: Path) -> Test:
    name = path.stem
    family = DIR_TO_FAMILY.get(path.parent.name.lower(), "Other")
    arch = ""
    arch_any: list[str] = []
    desc = feature = ""
    expect_ptx: list[str] = []
    expect_sass: list[str] = []
    expect_sass_any: list[str] = []
    for line in path.read_text().splitlines():
        m = META_RE.search(line)
        if not m:
            continue
        key, val = m.group(1).lower(), m.group(2)
        if key == "name":
            name = val
        elif key == "family":
            family = val
        elif key == "arch":
            arch = val
        elif key == "arch_any":
            arch_any += [a.strip() for a in val.split(",") if a.strip()]
        elif key in ("desc", "description"):
            desc = val
        elif key == "feature":
            feature = val
        elif key == "expect_ptx":
            expect_ptx.append(val)
        elif key == "expect_sass":
            expect_sass.append(val)
        elif key == "expect_sass_any":
            expect_sass_any.append(val)
    candidates = arch_any or ([arch] if arch else [])
    if not candidates:
        raise ValueError(f"{path}: missing required '//@ arch:' (or '//@ arch_any:') metadata")
    return Test(path, name, family, candidates[0], candidates, desc, feature,
                expect_ptx, expect_sass, expect_sass_any)


def discover_tests() -> list[Test]:
    tests = [parse_test(p) for p in sorted(TESTS_DIR.rglob("*.cu"))]

    def sort_key(t: Test):
        fam = t.family if t.family in FAMILY_ORDER else "Other"
        return (FAMILY_ORDER.index(fam), t.arch, t.name)

    return sorted(tests, key=sort_key)


# --------------------------------------------------------------------------- #
# Running a single test
# --------------------------------------------------------------------------- #
@dataclass
class Result:
    test: Test
    status: str          # PASS / FAIL / SKIP
    reason: str = ""
    details: list[str] = field(default_factory=list)
    arch_used: str = ""  # the candidate actually built (may differ from test.arch)


def _check_patterns(text: str, patterns: list[str], require_all: bool):
    """Return (ok, [(pattern, matched_bool)])."""
    rows = []
    for p in patterns:
        matched = re.search(p, text) is not None
        rows.append((p, matched))
    if not patterns:
        return True, rows
    if require_all:
        return all(m for _, m in rows), rows
    return any(m for _, m in rows), rows


def run_test(tc: Toolchain, t: Test, keep: bool, verbose: bool) -> Result:
    # Pick the first candidate target the installed toolkit can actually build.
    arch = next((a for a in t.arch_candidates if arch_supported(tc, a)), None)
    if arch is None:
        tried = "/".join(t.arch_candidates)
        return Result(t, "SKIP", f"no supported target among {tried}")

    BUILD_DIR.mkdir(exist_ok=True)
    fatbin = BUILD_DIR / f"{t.name}.fatbin"

    # 1. Compile (nvcc front-end + ptxas) ----------------------------------- #
    cmd = [tc.nvcc, "-fatbin", str(t.path), "-o", str(fatbin), *gencode_flags(arch)]
    comp = subprocess.run(cmd, capture_output=True, text=True)
    if comp.returncode != 0 or not fatbin.exists():
        details = ["$ " + " ".join(cmd), comp.stderr.strip() or comp.stdout.strip()]
        return Result(t, "FAIL", "compilation failed (ptxas rejected the feature)",
                      details, arch_used=arch)

    # 2/3. Disassemble the *binary* with cuobjdump -------------------------- #
    ptx = subprocess.run([tc.cuobjdump, "-ptx", str(fatbin)],
                         capture_output=True, text=True).stdout
    # cuobjdump -sass shells out to nvdisasm; only attempt it if we found one.
    sass = ""
    sass_available = tc.nvdisasm is not None
    if sass_available:
        env = dict(os.environ, NVDISASM_PATH=str(Path(tc.nvdisasm).parent))
        sass = subprocess.run([tc.cuobjdump, "-sass", str(fatbin)],
                              capture_output=True, text=True, env=env).stdout

    if keep:
        (BUILD_DIR / f"{t.name}.ptx.txt").write_text(ptx)
        if sass_available:
            (BUILD_DIR / f"{t.name}.sass.txt").write_text(sass)

    details: list[str] = []
    ok = True

    ptx_ok, ptx_rows = _check_patterns(ptx, t.expect_ptx, require_all=True)
    for pat, m in ptx_rows:
        details.append(f"  PTX  /{pat}/ : {'found' if m else 'MISSING'}")
    ok = ok and ptx_ok

    has_sass_expect = bool(t.expect_sass or t.expect_sass_any)
    if has_sass_expect and not sass_available:
        details.append("  SASS checks skipped (nvdisasm not found — see README)")
    elif sass_available:
        sass_ok, sass_rows = _check_patterns(sass, t.expect_sass, require_all=True)
        for pat, m in sass_rows:
            details.append(f"  SASS /{pat}/ : {'found' if m else 'MISSING'}")
        ok = ok and sass_ok

        if t.expect_sass_any:
            any_ok, any_rows = _check_patterns(sass, t.expect_sass_any, require_all=False)
            shown = ", ".join(f"{p}{'+' if m else '-'}" for p, m in any_rows)
            details.append(f"  SASS any-of [{shown}] : {'ok' if any_ok else 'NONE matched'}")
            ok = ok and any_ok

    # 4. Architecture sanity check ----------------------------------------- #
    _, real = arch_to_virtual_real(arch)
    arch_present = (real in ptx) or (real in sass) or (arch in ptx) or (arch in sass)
    details.append(f"  arch {real} present in binary : {'yes' if arch_present else 'NO'}")
    ok = ok and arch_present

    if not keep:
        fatbin.unlink(missing_ok=True)

    if ok:
        return Result(t, "PASS", "", details if verbose else [], arch_used=arch)
    return Result(t, "FAIL", "binary analysis did not find expected feature",
                  details, arch_used=arch)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(
        description="Validate that ptxas/nvcc can emit architecture-specific "
                    "features, checked via cuobjdump binary analysis (no GPU needed).")
    ap.add_argument("-f", "--family", action="append", default=[],
                    help="Only run a family (Ampere/Hopper/Blackwell/Rubin). Repeatable.")
    ap.add_argument("-k", "--filter", default=None,
                    help="Substring/regex filter on test name.")
    ap.add_argument("--arch", action="append", default=[],
                    help="Only run tests for this arch (e.g. sm_90a). Repeatable.")
    ap.add_argument("--list", action="store_true", help="List discovered tests and exit.")
    ap.add_argument("--list-arch", action="store_true",
                    help="List GPU architectures supported by the toolkit and exit.")
    ap.add_argument("--keep", action="store_true",
                    help="Keep build artifacts and per-test .ptx/.sass dumps in build/.")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="Show per-check details even for passing tests.")
    args = ap.parse_args()

    tests = discover_tests()

    # Filtering --------------------------------------------------------------
    if args.family:
        fams = {f.lower() for f in args.family}
        tests = [t for t in tests if t.family.lower() in fams]
    if args.arch:
        want = set(args.arch)
        tests = [t for t in tests if want.intersection(t.arch_candidates)]
    if args.filter:
        rx = re.compile(args.filter, re.IGNORECASE)
        tests = [t for t in tests if rx.search(t.name)]

    if args.list:
        cur = None
        for t in tests:
            if t.family != cur:
                cur = t.family
                print(bold(f"\n{cur}"))
            arch_label = t.arch if len(t.arch_candidates) == 1 else "|".join(t.arch_candidates)
            print(f"  {t.name:32s} {dim(arch_label):10s} {t.desc}")
        print(f"\n{len(tests)} test(s).")
        return 0

    tc = discover_toolchain()
    if tc is None:
        print(red("ERROR: could not find both 'nvcc' and 'cuobjdump'."))
        print("Install the CUDA toolkit (see README.md) and ensure they are on PATH")
        print("or set CUDA_HOME. They are also looked for under /usr/local/cuda*.")
        return 2

    print(bold("CUDA toolkit"))
    first_line = tc.version.strip().splitlines()[-1] if tc.version.strip() else "unknown"
    print(f"  nvcc      : {tc.nvcc}")
    print(f"  cuobjdump : {tc.cuobjdump}")
    print(f"  nvdisasm  : {tc.nvdisasm or yellow('not found — SASS checks will be skipped')}")
    print(f"  version   : {first_line}")

    if tc.nvdisasm is None:
        print(yellow("\nWARNING: 'nvdisasm' was not found. 'cuobjdump -sass' needs it to "
                     "disassemble\n         SASS, so SASS assertions are skipped (PTX + arch "
                     "checks still run).\n         Install it (e.g. apt 'cuda-nvdisasm-*') for "
                     "full binary analysis."))

    if args.list_arch:
        print(bold("\nSupported GPU architectures:"))
        print("  " + ", ".join(list_supported_arches(tc)))
        return 0

    print(bold(f"\nRunning {len(tests)} test(s)\n"))

    results: list[Result] = []
    cur_family = None
    for t in tests:
        if t.family != cur_family:
            cur_family = t.family
            print(cyan(bold(f"── {cur_family} ──")))
        res = run_test(tc, t, keep=args.keep, verbose=args.verbose)
        results.append(res)
        if res.status == "PASS":
            tag = green("PASS")
        elif res.status == "SKIP":
            tag = yellow("SKIP")
        else:
            tag = red("FAIL")
        arch_label = res.arch_used or t.arch
        line = f"  [{tag}] {t.name:30s} {dim(arch_label)}"
        if res.reason and res.status != "PASS":
            line += f"  {dim('— ' + res.reason)}"
        print(line)
        if res.details:
            for d in res.details:
                print(dim(d))

    # Summary ---------------------------------------------------------------
    n_pass = sum(r.status == "PASS" for r in results)
    n_fail = sum(r.status == "FAIL" for r in results)
    n_skip = sum(r.status == "SKIP" for r in results)
    print(bold("\nSummary"))
    print(f"  {green(str(n_pass) + ' passed')}, "
          f"{red(str(n_fail) + ' failed')}, "
          f"{yellow(str(n_skip) + ' skipped')}  (of {len(results)})")

    if n_fail:
        print(red("\nFailures:"))
        for r in results:
            if r.status == "FAIL":
                print(f"  {r.test.name} ({r.arch_used or r.test.arch}): {r.reason}")
                for d in r.details:
                    print(dim(d))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

# ptxas-nvcc-tester

A CUDA compilation playground that checks whether **nvcc/ptxas** can generate
binaries using specific GPU architectural features — **without needing a GPU**.

Instead of running kernels, the suite compiles small CUDA programs (mostly
inline PTX) to cubins/fatbins and then inspects the resulting **binaries** with
`cuobjdump`, confirming the feature is present in both the embedded PTX and the
generated SASS. No CUDA driver or device is required, so it runs anywhere — your
laptop, a CPU-only CI runner, a container.

It covers features introduced across four generations:

| Family    | Target SM | First CUDA | Examples covered |
|-----------|-----------|-----------|------------------|
| **Ampere** (A100)    | `sm_80`   | 11.0 | `cp.async`/LDGSTS, TF32/BF16/INT8/FP64 tensor-core MMA, `mbarrier`, `redux.sync` |
| **Hopper** (H100)    | `sm_90a`  | 12.0 | WGMMA, TMA (`cp.async.bulk.tensor`), thread-block clusters + distributed shared memory, **multi-CTA TMA multicast**, FP8 (E4M3/E5M2), `setmaxnreg`, `elect.sync` |
| **Blackwell** (B200) | `sm_100a` | 12.8 | Tensor Memory (`tcgen05.alloc`/`ld`/`st`), 5th-gen MMA (`tcgen05.mma`), **2-CTA cooperative MMA** (`cta_group::2`), narrow precision FP8/FP6/FP4 (`kind::f8f6f4`) |
| **Rubin** (next-gen) | `sm_110a`*| TBD  | Forward-looking codegen probe (auto-skips until a toolkit supports it) |

\* NVIDIA has not published Rubin's compute capability yet, so the probe uses
`//@ arch_any:` with a list of candidate SMs (`sm_110a`, `sm_110`, `sm_115a`, …)
and builds whichever one the installed toolkit actually supports — otherwise it
SKIPs. **Will a newer toolkit (e.g. CUDA 13.x) make Rubin work?** Only if that
toolkit's `ptxas` ships a Rubin `sm_` target; that is the gating factor and you
can check it directly with `python3 run_tests.py --list-arch`. If the real SM
turns out to differ from every candidate, add it to the `arch_any` line in
`tests/rubin/rubin_probe.cu` and the test goes live — no harness change needed.

Tests whose target architecture isn't supported by your installed toolkit are
reported as **SKIP**, so an older CUDA still passes its relevant subset.

---

## 1. Install dependencies

You need three command-line tools from the CUDA toolkit: **`nvcc`**, **`ptxas`**
(pulled in by nvcc), and **`cuobjdump`**. Plus a host C++ compiler (`gcc`/`g++`)
and Python 3.8+.

### Recommended: NVIDIA's apt repo (latest — needed for Hopper/Blackwell)

The distro-packaged CUDA is often too old to know about `sm_90a`/`sm_100a`. Use
NVIDIA's repo to get a recent toolkit. On **Ubuntu 24.04** (use `ubuntu2204`
for 22.04, `debian12` for Debian 12):

```bash
# Add NVIDIA's CUDA apt repository
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update

# Option A — minimal: just the compiler + binary-analysis tools (what this suite needs)
sudo apt-get install -y --no-install-recommends \
    cuda-nvcc-12-9 cuda-cuobjdump-12-9 build-essential python3

# Option B — the whole toolkit
sudo apt-get install -y cuda-toolkit-12-9 build-essential python3

# Put the tools on PATH (add to ~/.bashrc to make it permanent)
export PATH=/usr/local/cuda-12.9/bin:$PATH
```

> Want Blackwell (`sm_100a`) coverage? Use CUDA **12.8 or newer**. Hopper
> (`sm_90a`) needs **12.0+**; Ampere (`sm_80`) works on **11.0+**. The suite
> auto-skips anything your toolkit can't target.

### Quick alternative: distribution package (Ampere-era only)

Fine if you only care about `sm_80` and don't mind an older compiler:

```bash
sudo apt-get update
sudo apt-get install -y nvidia-cuda-toolkit build-essential python3   # Ubuntu/Debian
```

```bash
sudo dnf install -y cuda-toolkit gcc-c++ python3                      # Fedora/RHEL
```

The harness finds the tools on `PATH`, via `$CUDA_HOME`, or under
`/usr/local/cuda*`. Confirm they're visible:

```bash
nvcc --version && cuobjdump --version
```

---

## 2. Build & run

There is nothing to pre-build — the harness compiles each test on demand.

```bash
# Run the whole suite
python3 run_tests.py
#   …or
make test
```

Check what your toolkit can target (drives which tests run vs. skip):

```bash
python3 run_tests.py --list-arch
```

Example output on a CUDA 12.9 install:

```
CUDA toolkit
  nvcc      : /usr/local/cuda-12.9/bin/nvcc
  cuobjdump : /usr/local/cuda-12.9/bin/cuobjdump
  version   : Cuda compilation tools, release 12.9, V12.9.86

── Ampere ──
  [PASS] ampere_cp_async                sm_80
  [PASS] ampere_mma_tf32                sm_80
  ...
── Hopper ──
  [PASS] hopper_wgmma                   sm_90a
  [PASS] hopper_tma_load                sm_90a
  ...
── Blackwell ──
  [PASS] blackwell_tcgen05_mma          sm_100a
  ...
── Rubin ──
  [SKIP] rubin_codegen_probe            sm_110a  — sm_110a not supported by this toolkit

Summary
  19 passed, 0 failed, 1 skipped  (of 20)
```

The process exits `0` when there are no failures (skips are fine), `1` on a
failure, and `2` if the toolkit can't be found.

---

## 3. Usage

```
python3 run_tests.py [options]

  -f, --family NAME   Only run a family (Ampere/Hopper/Blackwell/Rubin). Repeatable.
      --arch SM       Only run tests for an arch, e.g. --arch sm_90a. Repeatable.
  -k, --filter REGEX  Filter tests by name (substring/regex).
      --list          List discovered tests and exit (no toolkit needed).
      --list-arch     Print the architectures the toolkit supports and exit.
      --keep          Keep build/*.fatbin and per-test .ptx/.sass dumps for inspection.
  -v, --verbose       Show every per-check result, including for passing tests.
```

Examples / `make` shortcuts:

```bash
make hopper                       # only Hopper tests
make blackwell                    # only Blackwell tests
python3 run_tests.py -f Hopper -v
python3 run_tests.py --arch sm_90a
python3 run_tests.py -k wgmma --keep     # then read build/hopper_wgmma.sass.txt
make list                         # list tests (works with no CUDA installed)
```

---

## 4. How a test is validated

For each test, against its target architecture:

1. **Compile** — `nvcc -fatbin` builds a fatbin embedding both SASS (for `sm_XX`)
   and PTX (for `compute_XX`). If ptxas rejects the feature the build fails and
   the test **FAILs** — this step alone proves ptxas can emit a binary using it.
2. **PTX binary analysis** — `cuobjdump -ptx` extracts PTX from the fatbin; the
   test's `expect_ptx` patterns must be present.
3. **SASS binary analysis** — `cuobjdump -sass` disassembles the machine code;
   `expect_sass` patterns (e.g. `LDGSTS`, `HMMA`, `DMMA`, `IMMA`, `GMMA`) must be
   present where the SASS mnemonic is well-known.
4. **Arch sanity** — the fatbin must actually target the requested SM.

Everything operates on the compiled artifact, never on a running kernel — which
is exactly why it works on a machine with no GPU.

---

## 5. Repository layout

```
run_tests.py              # the test harness (stdlib only)
Makefile                  # convenience targets
tests/
  README.md               # test-file format + metadata reference
  ampere/*.cu             # sm_80 features
  hopper/*.cu             # sm_90a features
  blackwell/*.cu          # sm_100a features
  rubin/*.cu              # forward-looking probe
.github/workflows/tests.yml   # runs the suite on a GPU-less CI runner
build/                    # (generated) artifacts when --keep is used
```

## 6. Adding a test

Drop a new `.cu` into the right family directory with a `//@` metadata header —
see [`tests/README.md`](tests/README.md) for the full format. The harness picks
it up automatically; no registration needed.

## 7. Continuous integration

[`.github/workflows/tests.yml`](.github/workflows/tests.yml) installs only
`cuda-nvcc` + `cuda-cuobjdump` (no full toolkit, no driver) on a standard
`ubuntu-24.04` runner and runs the suite — a working example of validating
GPU architectural codegen entirely without a GPU.

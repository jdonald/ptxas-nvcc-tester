# Test format

Each test is a single self-contained `.cu` file under a family directory
(`ampere/`, `hopper/`, `blackwell/`, `rubin/`). The harness (`../run_tests.py`)
discovers every `*.cu` here automatically.

Metadata lives in `//@ key: value` comments that must start the line:

```c
//@ name: hopper_wgmma
//@ family: Hopper
//@ arch: sm_90a
//@ feature: Warpgroup async MMA (wgmma.mma_async, GMMA)
//@ desc: Hopper 4th-gen tensor cores: warpgroup-wide async MMA
//@ expect_ptx: wgmma\.mma_async\.sync\.aligned\.m64n8k16\.f32\.f16\.f16
//@ expect_sass: GMMA
```

| Key                | Meaning                                                                 |
|--------------------|------------------------------------------------------------------------|
| `name`             | Test id (defaults to the file stem).                                    |
| `family`           | Ampere / Hopper / Blackwell / Rubin (defaults to the directory name).   |
| `arch`             | Target SM, e.g. `sm_80`, `sm_90a`, `sm_100a`. Required unless `arch_any`. |
| `arch_any`         | Comma-separated candidate SMs; the harness builds the first one the toolkit supports (else SKIP). Use for forward-looking targets whose SM isn't pinned yet. |
| `feature`          | Human-readable feature label.                                          |
| `desc`             | One-line description shown in `--list`.                                 |
| `expect_ptx`       | Regex that **must** appear in `cuobjdump -ptx` output. Repeatable.      |
| `expect_sass`      | Regex that **must** appear in `cuobjdump -sass` output. Repeatable.     |
| `expect_sass_any`  | Set of regexes where **at least one** must match SASS. Repeatable.      |

## What a test proves

For a target architecture the toolkit supports, the harness:

1. Compiles the `.cu` to a fatbin with `nvcc -fatbin` (so **ptxas** must accept
   and lower the feature — that alone proves codegen works).
2. Runs `cuobjdump -ptx` / `-sass` on the resulting **binary** and matches the
   `expect_*` patterns.
3. Confirms the fatbin actually targets the requested SM.

Tests for an architecture the installed toolkit can't target are reported as
**SKIP**, not FAIL.

## Conventions

- Kernels are `extern "C"` and never launched, so operand values (descriptors,
  tensor-map pointers, Tensor-Memory addresses) are placeholders — we only care
  that ptxas emits a valid binary using the instruction.
- Prefer **inline PTX** for the feature under test: it pins exactly which
  instruction ptxas must handle, instead of hoping the optimizer emits it.
- Use built-in types (`unsigned long long`, etc.) rather than `<cstdint>` so a
  test has zero header dependencies.
- Results are written back through an `out` pointer (or `volatile` asm) to keep
  the optimizer from deleting the instruction under test.

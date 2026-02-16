# CLAUDE.md — AI Assistant Guide for KUDA

## Project Overview

KUDA is a GPU-accelerated data race detector for x86 multithreaded programs. It implements the **Goldilocks race detection algorithm** on NVIDIA CUDA GPUs, using Bloom filter-based lockset tracking and block-oriented event processing. This was an MSc thesis project from Koç University (2012–2013).

The core idea: instrument a multithreaded program to record memory access events, then offload the race-checking analysis to a GPU for parallel processing.

## Repository Structure

```
Kuda/
├── README.md                    # Brief project description
├── CLAUDE.md                    # This file
└── original/
    └── KUDA/
        ├── .project             # Eclipse CDT project file
        ├── .cproject            # Eclipse C/C++ build configuration
        └── src/
            ├── goldilocks.cu        # Main entry point, host code, GPU kernel
            ├── goldilocks_kernel.cuh # Kernel declarations and device macros
            ├── eventlist.h          # Event types, data structures (Block, EventList)
            ├── eventlist_common.h   # Shared definitions, config includes, public API
            ├── bloom.h              # Host-side Bloom filter interface
            ├── bloom_kernel.cuh     # Device-side Bloom filter (GPU implementation)
            ├── synch.h              # Atomic operations, locks, synchronization primitives
            └── config.h             # Compile-time feature toggles and sizing constants
```

Total: ~1,525 lines of CUDA/C source across 8 files.

## Technology Stack

- **Language:** CUDA C/C++ (`.cu`, `.cuh` files)
- **GPU Framework:** NVIDIA CUDA Toolkit 5.0
- **Build System:** Eclipse CDT managed build (NVCC compiler)
- **Target GPU Arch:** SASS Compute Capability 2.0, PTX 2.0
- **Dependencies:** CUDA Runtime API, pthread, standard C libraries
- **Optional:** PAPI (Performance API) for profiling

## Architecture

### Core Algorithm

The project implements **Goldilocks** — a lockset-based race detection algorithm. For each memory access event, it checks whether concurrent accesses to the same memory location are properly synchronized via locks.

### Key Components

1. **Event Recording** (`eventlist_common.h`, `eventlist.h`): Instrumented programs emit events (shared reads/writes, locks/unlocks, fork/join, acquire/release) that are stored in `Block` structures of up to `BLOCK_SIZE` (131,072) events each.

2. **Race Checking Kernel** (`goldilocks.cu`): The `raceCheckerKernelGoldilocks` GPU kernel processes event blocks in shared memory. Each GPU thread checks a subset of events against subsequent events for unsynchronized conflicting accesses.

3. **Bloom Filters** (`bloom.h`, `bloom_kernel.cuh`): Locksets are represented as Bloom filters for space-efficient set membership testing. Host-side (`bloom.h`) and device-side (`bloom_kernel.cuh`) implementations exist.

4. **Synchronization** (`synch.h`): Provides CAS, atomic increment/decrement, reentrant locks, and mutex locks for the host-side event recording infrastructure.

### Memory Models

Configured at compile time via `config.h` / `eventlist_common.h`:

- `SHARED_MEMORY_MODEL` (default) — Events copied to CUDA shared memory; supports multiple streams
- `TEXTURE_MEMORY_MODEL` — Events bound to a CUDA texture; single stream only
- `CONSTANT_MEMORY_MODEL` — Events stored in CUDA constant memory; single stream only

### Data Flow

```
Instrumented Program → RecordEvent_*() → EventList/Block → raceChecker() → GPU Kernel → IndexPairList (race results)
```

## Build Configuration

### Compile-Time Constants (`config.h`)

| Constant | Default | Description |
|---|---|---|
| `INSTR_ENABLED` | 1 | Enable instrumentation |
| `EVENT_ENABLED` | 1 | Enable event recording |
| `CHECK_ENABLED` | 1 | Enable race checking |
| `ATOMICITY_ENABLED` | 0 | Enable atomicity violation checking |
| `CHECK_AT_GPU` | defined | Run checks on GPU (undef for CPU) |
| `NUM_CONCURRENT_KERNELS` | 128 | Number of concurrent kernel blocks |
| `CHECKED_BLOCK_SIZE` | 1024 | Events per checked block |
| `NUM_THREADS` | 400 | GPU threads per block |
| `BLOCK_SIZE` | 131,072 | Total event buffer size (CHECKED_BLOCK_SIZE × NUM_CONCURRENT_KERNELS) |

### Debug/Feature Flags (`eventlist_common.h`)

- `DEBUG` / `DEBUG_HEAD` / `DEBUG_TAIL` / `DEBUG_RACE` — Verbose output for debugging
- `STATISTICS` / `COUNTERS_ENABLED` — Performance statistics collection
- `PAPI` — Hardware performance counter support
- `KUDA_V_3` — Uses the newer implementation (always defined)

### Building

The project was configured for Eclipse CDT with NVIDIA CUDA IDE support. The build uses `nvcc` (NVIDIA CUDA Compiler). There are two configurations:

- **Debug:** Includes `-G` (device debug) and `-g` (host debug)
- **Release:** Maximum optimization

No standalone Makefile or CMake configuration exists — the build is managed by Eclipse CDT. To build outside Eclipse, you would need to write a Makefile that compiles `goldilocks.cu` with `nvcc` and links against CUDA runtime and pthread.

## Testing

There is no automated test suite. The `main()` function in `goldilocks.cu:62` contains a basic smoke test:

- Allocates a 2048-event block
- Populates it with synthetic events from 2 threads (tid 0 and 1)
- Runs race checking 1000 times
- Prints results

## Key Conventions

### Code Style

- C with `extern "C"` blocks for C++ interoperability
- Heavy use of preprocessor macros for conditional compilation (`#ifdef` / `#ifndef`)
- CUDA error checking via `CUDA_CHECK_RETURN` macro
- `ASSERT()` macro wrapping standard `assert()`
- Conditional debug/stats macros: `IF_DEBUG()`, `IF_STATS()`, `IF_COUNT()`

### Event Representation

Events are `int4` (CUDA vector type) with fields accessed via macros:
- `EVENT_TID(e)` — Thread ID (`.x`)
- `EVENT_KIND(e)` — Event type enum (`.y`)
- `EVENT_VALUE(e)` — Memory address or lock ID (`.z` and `.w` combined as 64-bit)

### Naming Conventions

- `h_` prefix: Host memory (e.g., `h_block`, `h_indexPairs`)
- `d_` prefix: Device memory (e.g., `d_block`, `d_indexPairs`)
- `glb` prefix: Global variables (e.g., `glbEventList`, `glbStats`)
- `_kernel` suffix: GPU device functions (e.g., `bloom_kernel_add`)
- `RecordEvent_*`: Public API for event recording

### Important Patterns

- Memory model selection is entirely compile-time via preprocessor conditionals
- Host/device memory is allocated in pairs (`h_*` and `d_*`) with matching lifecycle
- CUDA streams are used for concurrent kernel execution under `SHARED_MEMORY_MODEL`
- Race results are reported via `IndexPairList` with a maximum of 32 races per kernel call and 128 total

## Git History

The repository has minimal history:
- Original kernel implementation (Sep 2012)
- README update (Nov 2018)

## Notes for AI Assistants

- This is a research/thesis codebase from 2012. The CUDA Toolkit 5.0 APIs used are outdated — modern CUDA has deprecated some of these APIs (e.g., `cudaBindTextureToArray`).
- There is no package manager, no CI/CD, and no automated tests.
- All source code lives under `original/KUDA/src/`. There are no other source directories.
- The Eclipse project files (`.project`, `.cproject`) are the only build configuration — there is no Makefile or CMakeLists.txt.
- When modifying code, respect the compile-time configuration pattern. Features are toggled via `#define` / `#undef` in `config.h`, not at runtime.
- Authors listed in source: `elmas`, `cbekar`.

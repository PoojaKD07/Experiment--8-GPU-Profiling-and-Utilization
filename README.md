# GPU Profiling and Utilization Optimization

**Experiment 7 | GPU Performance Analysis using PyTorch and CUDA**

---

## 1. Overview

This project focuses on analyzing and optimizing GPU workload performance using PyTorch and CUDA. It investigates how memory-transfer overhead and sequential execution affect GPU utilization and demonstrates how asynchronous data transfers and concurrent execution can improve performance.

Two implementations of the same GPU workload are evaluated:

- **Baseline:** Uses pageable host memory and sequential execution.
- **Optimized:** Uses pinned host memory, asynchronous transfers, two CUDA streams and double buffering.

PyTorch Profiler and Perfetto are used to analyze GPU kernel execution, memory transfers, execution overlap and idle periods. The implementations are compared using execution time, throughput, GPU activity and computational correctness.

## 2. Objectives

- Analyze GPU execution behavior using profiling tools.
- Identify performance bottlenecks in memory transfers and kernel execution.
- Understand compute-bound and memory-bound operations.
- Investigate pageable and pinned host memory.
- Implement asynchronous memory transfers using CUDA.
- Apply multiple CUDA streams and double buffering.
- Measure the performance improvement achieved through optimization.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.12 |
| GPU | NVIDIA GeForce RTX 5060 Ti |
| Deep Learning Framework | PyTorch |
| GPU Computing | CUDA |
| Profiling | PyTorch Profiler |
| Timeline Visualization | Perfetto |
| GPU Monitoring | NVIDIA-SMI |

## 4. Project Architecture

```text
GPU-Profiling-and-Utilization/
│
├── README.md
├── gpu_workload.py
├── analyze_trace.py
│
├── results/
│   ├── trace_baseline.json
│   ├── trace_optimized.json
│   ├── smi_baseline.csv
│   └── smi_optimized.csv
│
└── screenshots/
    ├── Baseline_Execution.jpeg
    ├── Optimized_Execution.jpeg
    ├── Trace_Analysis_Comparison.jpeg
    ├── Baseline_Perfetto_Timeline.jpeg
    └── Optimized_Perfetto_Timeline.jpeg
```

## 5. Implementation

### 5.1 GPU Workload

The workload processes batches of data using three major categories of GPU operations:

- **Matrix Multiplication (GEMM):** Performs computationally intensive matrix operations.
- **Elementwise Operations:** Executes ReLU, multiplication and addition.
- **Reduction:** Calculates the sum across matrix dimensions.

The workload uses configurable batch sizes, number of batches and computation repetitions.

### 5.2 Baseline Implementation

The baseline implementation uses pageable host memory and sequential execution.

For every batch, the program:

1. Transfers input data from CPU memory to GPU memory.
2. Executes matrix multiplication and elementwise operations.
3. Performs a reduction operation.
4. Transfers the result back to CPU memory.

Each operation waits for the previous operation to finish. This creates execution gaps and limits opportunities for overlapping memory transfers with computation.

### 5.3 Optimized Implementation

The optimized implementation introduces the following techniques:

**Pinned Host Memory**

Page-locked host memory is allocated using `pin_memory()`. This allows asynchronous host-to-device transfers without the additional pageable-memory staging step.

**Asynchronous Memory Transfers**

Non-blocking memory transfers are used to reduce CPU waiting and enable transfer operations to be scheduled independently.

**CUDA Streams**

Two CUDA streams are used:

- Copy stream: Handles host-to-device memory transfers.
- Compute stream: Executes GPU computation.

**Double Buffering**

Two GPU memory buffers allow the next batch to be transferred while the current batch is being processed.

**CUDA Events**

CUDA events coordinate buffer usage and ensure that data is transferred before computation begins and that buffers are not overwritten while still in use.

### 5.4 Profiling and Trace Analysis

The `torch.profiler` module captures CPU and CUDA activities and exports Chrome trace-compatible JSON files.

The custom `analyze_trace.py` script processes these traces to calculate:

- Kernel execution time.
- Memory-copy duration.
- GPU busy time.
- Profiler-derived GPU utilization.
- Copy and computation overlap.
- Idle gaps between GPU kernels.

Perfetto provides a visual representation of the execution timeline.

## 6. Expected Output

The experiment produces two sets of execution and profiling outputs corresponding to the baseline and optimized implementations.

Each execution reports the GPU model, execution mode, batch configuration, total execution time, average batch time, throughput and checksum.

The profiler generates detailed kernel and memory-transfer statistics. The trace analyzer calculates GPU activity within the profiled window and identifies idle periods and overlapping operations.

The expected optimization behavior is:

- Reduced host-to-device transfer overhead.
- Increased overlap between memory transfers and computation.
- Reduced GPU idle periods.
- Improved overall workload throughput.
- Identical computational results between the two implementations.

## 7. Experimental Results and Analysis

The following results were obtained from the RTX 5060 Ti workstation.

### 7.1 Execution Performance

| Metric | Baseline | Optimized |
|---|---:|---:|
| Total execution time | 4.316 s | 1.949 s |
| Average time per batch | 21.58 ms | 9.74 ms |
| Throughput | 46.3 batches/s | 102.6 batches/s |
| Number of batches | 200 | 200 |
| Batch size | 67 MB | 67 MB |
| Checksum | 4.198830 × 10⁹ | 4.198830 × 10⁹ |

**Performance improvement:**

- Speed-up: 2.21×
- Execution-time reduction: 54.8%
- Throughput improvement: approximately 121.6%

The matching checksums indicate that the optimization preserved the computational output for the measured workload.

### 7.2 GPU Profiling Results

| Profiling Metric | Baseline | Optimized |
|---|---:|---:|
| Profiled activity window | 248.14 ms | 108.86 ms |
| Kernel busy time | 113.10 ms | 94.06 ms |
| GPU utilization (busy/span) | 45.6% | 86.4% |
| Memory-copy busy time | 123.77 ms | 49.82 ms |
| Copy-compute overlap | 0.00 ms | 38.58 ms |
| Idle gaps above 50 µs | 116.36 ms | 1.40 ms |
| H2D transfer duration | 123.71 ms | 49.76 ms |

The profiler-derived GPU utilization increased from 45.6% to 86.4%.

Memory-copy duration also decreased significantly, while the optimized implementation achieved 38.58 ms of overlap between memory transfers and kernel execution.

*Note: Profiler-derived utilization is calculated as kernel busy time divided by the profiled activity window. It is distinct from the NVIDIA-SMI utilization measurement and from total workload execution time.*

### 7.3 Kernel Performance Analysis

The workload contains computationally intensive and memory-intensive GPU operations.

| Kernel | Baseline (ms) | Optimized (ms) | Classification |
|---|---:|---:|---|
| GEMM | 62.51 | 61.42 | Compute-bound |
| ReLU | 17.34 | 10.96 | Memory-bound |
| Multiply | 15.88 | 10.41 | Memory-bound |
| Add | 15.38 | 9.90 | Memory-bound |
| Reduction | 1.99 | 1.37 | Memory-bound |

Arithmetic intensity determines whether an operation is compute-bound or memory-bound.

\[
AI = \frac{\text{FLOPs}}{\text{Bytes transferred}}
\]

The workload's approximate arithmetic intensities are:

| Operation | Arithmetic Intensity |
|---|---:|
| GEMM | 249 FLOP/byte |
| ReLU | 0.125 FLOP/byte |
| Multiply | 0.125 FLOP/byte |
| Add | 0.125 FLOP/byte |
| Reduction | 0.25 FLOP/byte |

GEMM has high arithmetic intensity and is classified as compute-bound. The remaining operations have low arithmetic intensity and are classified as memory-bound.

### 7.4 Bottleneck Analysis

Profiling revealed the following performance limitations:

| Identified Bottleneck | Optimization Applied | Observed Improvement |
|---|---|---|
| Pageable host-memory transfers | Pinned host memory | H2D transfer duration reduced from 123.71 ms to 49.76 ms |
| Sequential copy and computation | Two CUDA streams | 38.58 ms copy-compute overlap |
| GPU idle periods | Double buffering and event synchronization | Idle-gap duration reduced from 116.36 ms to 1.40 ms |
| Blocking CPU synchronization | Asynchronous transfers and final synchronization | Improved execution pipelining |

The separate elementwise operations also introduce repeated memory traffic. Kernel fusion using techniques such as `torch.compile` could be explored as a further optimization, but was not implemented in this experiment.

### 7.5 Overall Performance Observation

The optimized implementation demonstrates that reducing memory-transfer overhead alone is not sufficient; efficient scheduling of data movement and computation is also important.

The combination of pinned memory, CUDA streams, double buffering and event synchronization improved workload throughput and reduced idle periods.

The matrix multiplication operation remained the dominant compute-intensive component, while memory-bound operations continued to contribute to overall execution time.

## 8. Troubleshooting

| Problem | Cause | Resolution |
|---|---|---|
| CUDA unavailable | Outdated driver or CPU-only PyTorch installation | Update the NVIDIA driver and install a CUDA-compatible PyTorch build. |
| CUDA out of memory | Batch size exceeds available GPU memory | Reduce the workload using `--rows 8192` or `--rows 4096`. |
| No kernels found in trace | CUPTI initialization or profiler issue | Update the GPU driver and close other profiling applications. |
| Optimized execution is not faster | Pinned transfers are not being used effectively or GPU contention exists | Verify transfer types, close other GPU applications and use high-performance power mode. |
| Copy and computation do not overlap | GPU or driver limitations, including some Windows WDDM configurations | Verify stream and event synchronization and report the observed behavior. |
| NVIDIA-SMI log has insufficient samples | Workload execution is too short | Increase the batch count, for example `--batches 400`. |
| Checksums differ significantly | Incorrect event synchronization or unsafe buffer reuse | Verify the `copied` and `freed` CUDA events in the optimized implementation. |

### Diagnostic Commands

Check CUDA availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Display the GPU model:

```bash
nvidia-smi
```

Check the PyTorch and CUDA versions:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

Run a smaller workload:

```bash
python gpu_workload.py --mode baseline --rows 8192
```

## 9. Execution

Run the baseline implementation:

```bash
python gpu_workload.py --mode baseline --profile
```

Run the optimized implementation:

```bash
python gpu_workload.py --mode optimized --profile
```

Analyze both profiler traces:

```bash
python analyze_trace.py trace_baseline.json trace_optimized.json
```

Monitor GPU utilization during execution:

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100
```

The generated trace files can be opened using [Perfetto](https://ui.perfetto.dev/) to inspect GPU kernel activity, memory transfers and execution overlap.

## 10. Conclusion

This experiment successfully demonstrates GPU profiling and performance optimization using PyTorch and CUDA.

The baseline implementation experienced significant memory-transfer overhead and limited overlap between data movement and computation.

The optimized implementation introduced pinned host memory, asynchronous transfers, CUDA streams, double buffering and CUDA events to improve execution efficiency.

On the NVIDIA GeForce RTX 5060 Ti, the measured execution time decreased from 4.316 seconds to 1.949 seconds, achieving approximately 2.21× speed-up. Profiler-derived GPU utilization increased from 45.6% to 86.4%, and host-to-device transfer duration decreased from 123.71 ms to 49.76 ms.

The experiment demonstrates how profiling-driven optimization, efficient memory management and concurrent GPU execution can improve overall workload performance.

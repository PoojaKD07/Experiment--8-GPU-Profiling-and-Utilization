# GPU Profiling and Utilization Optimization

## Experiment 7

**Domain:** GPU Performance Analysis and Optimization  
**GPU:** NVIDIA GeForce RTX 5060 Ti  
**Framework:** PyTorch with CUDA  
**Profiler:** PyTorch Profiler and Perfetto  
**Monitoring Tool:** NVIDIA-SMI

---

## 1. Abstract

This experiment investigates GPU execution performance, memory-transfer overhead, kernel activity, and GPU utilization using PyTorch and CUDA.

A baseline GPU workload was executed and profiled to understand its execution characteristics. The workload was then optimized using pinned host memory, asynchronous memory transfers, CUDA streams, and double buffering.

The baseline and optimized implementations were compared using execution time, throughput, kernel activity, memory-copy duration, GPU utilization within the profiled activity window, and CPU-to-GPU transfer behavior.

The results demonstrate that the optimized implementation reduces overall execution time and improves GPU activity by allowing memory transfers and kernel execution to overlap.

## 2. Objectives

- Understand GPU execution and utilization using PyTorch and CUDA.
- Profile GPU kernels and memory-transfer operations.
- Identify performance bottlenecks in the baseline implementation.
- Analyze compute-bound and memory-bound GPU operations.
- Optimize host-to-device memory transfers using pinned memory.
- Use CUDA streams and asynchronous execution to improve overlap.
- Compare baseline and optimized workload performance.
- Analyze the effect of optimization using PyTorch Profiler and Perfetto.

## 3. Experimental Environment

| Component | Configuration |
|---|---|
| Operating System | Windows |
| Programming Language | Python 3.12 |
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU Programming Framework | PyTorch |
| GPU Acceleration | CUDA |
| Profiling Tool | PyTorch Profiler |
| Trace Visualization | Perfetto |
| GPU Monitoring | NVIDIA-SMI |
| Workload | GPU matrix and elementwise operations |

## 4. Project Structure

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

## 5. Experimental Methodology

The experiment was performed in two stages.

### 5.1 Baseline Execution

The original GPU workload was executed without memory-transfer and stream optimizations.

The baseline implementation used pageable host memory for host-to-device transfers.

The workload was profiled to identify:

- GPU kernel execution time.
- Host-to-device memory-copy time.
- Device-to-host memory-copy time.
- GPU idle periods.
- GPU activity within the profiled window.

The generated profiler trace was saved as `trace_baseline.json`.

### 5.2 Optimized Execution

The workload was modified to improve memory-transfer efficiency and GPU execution overlap.

The optimization techniques included:

- **Pinned host memory:** Host memory was pinned to support more efficient asynchronous transfers.
- **Asynchronous transfers:** Memory transfers were issued asynchronously where supported.
- **CUDA streams:** Separate CUDA streams were used to coordinate data transfers and computation.
- **Double buffering:** Two device buffers were used to allow data transfer and computation to overlap.
- **CUDA events:** Events were used to coordinate execution and prevent buffer conflicts.

The optimized profiler trace was saved as `trace_optimized.json`.

### 5.3 Profiling and Analysis

Both traces were analyzed using the custom `analyze_trace.py` script.

Perfetto was used to inspect the execution timeline and observe the relationship between memory-copy operations and GPU kernels.

## 6. Experimental Configuration

| Parameter | Value |
|---|---:|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| Batch size | Approximately 67 MB |
| Number of batches | 200 |
| Baseline memory type | Pageable host memory |
| Optimized memory type | Pinned host memory |
| Execution modes | Baseline and Optimized |

## 7. Expected Output

According to the Experiment 7 lab manual, the following outputs are expected from the experiment.

### 7.1 Execution Output

The baseline and optimized programs should display:

- GPU model.
- Execution mode.
- Number of batches.
- Total execution time.
- Average time per batch.
- Throughput in batches per second.
- Checksum of the computed results.

Both implementations should produce matching checksums, allowing small differences in the last digits due to floating-point calculations.

### 7.2 Profiling Output

The profiling analyzer should report:

- Profiled activity window.
- Kernel busy time.
- GPU utilization calculated as kernel busy time divided by the profiled window.
- Memory-copy busy time.
- Copy and kernel overlap duration.
- Number of idle gaps greater than 50 microseconds.
- Total duration of those idle gaps.
- Kernel names, execution counts and execution times.
- Memory-copy operation names and execution times.

### 7.3 Required Result Tables

**Table 1 – GPU Utilization and Runtime Comparison**

| Metric | Baseline | Optimized |
|---|---|---|
| GPU model | | |
| Total execution time (s) | | |
| Time per batch (ms) | | |
| Throughput (batches/s) | | |
| NVIDIA-SMI average utilization (%) | | |
| Kernel busy / window (%) | | |
| Idle gaps (>50 µs) | | |
| Copy overlapped with kernels (ms) | | |
| Checksum | | |

**Table 2 – Kernel Classification**

| Kernel | Calls | Total execution time | Arithmetic intensity | Classification |
|---|---:|---:|---:|---|
| GEMM | | | Approximately 249 FLOP/byte | Compute-bound |
| ReLU | | | 0.125 FLOP/byte | Memory-bound |
| Multiply | | | 0.125 FLOP/byte | Memory-bound |
| Add | | | 0.125 FLOP/byte | Memory-bound |
| Sum reduction | | | 0.25 FLOP/byte | Memory-bound |

### 7.4 Required Screenshots

The following evidence should be included:

1. Baseline execution output.
2. Optimized execution output.
3. Baseline Perfetto timeline showing memory transfers and kernel execution.
4. Optimized Perfetto timeline showing copy-compute overlap.
5. Baseline versus optimized trace-analysis comparison.

### 7.5 Bottlenecks and Optimization Evidence

The experiment should identify the following potential bottlenecks:

| Bottleneck | Optimization |
|---|---|
| Pageable host memory transfers | Use pinned host memory with `pin_memory()` |
| Sequential copy and computation | Use two CUDA streams |
| Repeated waiting between batches | Use double buffering and CUDA events |
| Blocking CPU synchronization | Use asynchronous device-to-host transfers and synchronize at the end |
| Multiple memory-bound elementwise operations | Consider kernel fusion as further optimization |

## 8. Results and Observations

The following values were obtained from the workload execution outputs.

### 8.1 Workload Execution Comparison

| Metric | Baseline | Optimized |
|---|---:|---:|
| Total execution time | 4.316 s | 1.949 s |
| Average time per batch | 21.58 ms | 9.74 ms |
| Throughput | 46.3 batches/s | 102.6 batches/s |
| Batch size | 67 MB | 67 MB |
| Number of batches | 200 | 200 |
| Checksum | 4.198830 × 10⁹ | 4.198830 × 10⁹ |

**Performance improvement:**

- Execution speed-up: approximately **2.21×**.
- Execution-time reduction: approximately **54.8%**.
- Throughput increased from 46.3 to 102.6 batches per second.
- Both implementations produced the same checksum, indicating matching output for the measured workload.

### 8.2 GPU Profiling Observation Table

The following table summarizes the trace-analysis results.

| Profiling Metric | Baseline | Optimized |
|---|---:|---:|
| Profiled activity window | 248.14 ms | 108.86 ms |
| Kernel busy time | 113.10 ms | 94.06 ms |
| GPU utilization (busy/span) | 45.6% | 86.4% |
| Memory-copy busy time | 123.77 ms | 49.82 ms |
| Copy and kernel overlap | 0.00 ms | 38.58 ms |
| Total idle duration for gaps above 50 µs | 116.36 ms | 1.40 ms |
| Host-to-device transfer type | Pageable → Device | Pinned → Device |
| Host-to-device transfer duration | 123.71 ms | 49.76 ms |
| Host-to-device transfer calls | 10 | 10 |

**Note:** GPU utilization in this table is calculated from profiler kernel-busy time divided by the profiled activity-window duration. It is not the same measurement as the utilization percentage reported by NVIDIA-SMI.

The profiled activity window is also different from the total workload execution time.

### 8.3 Kernel-Level Observations

The trace analysis identified matrix multiplication, elementwise operations, and reduction operations.

| Kernel category | Baseline time | Optimized time | Classification |
|---|---:|---:|---|
| Matrix multiplication (GEMM) | 62.51 ms | 61.42 ms | Compute-bound |
| Elementwise operation 1 | 17.34 ms | 10.96 ms | Memory-bound |
| Elementwise operation 2 | 15.88 ms | 10.41 ms | Memory-bound |
| Elementwise operation 3 | 15.38 ms | 9.90 ms | Memory-bound |
| Reduction operation | 1.99 ms | 1.37 ms | Memory-bound |

The GEMM kernel represents the major compute-intensive operation. Its execution time remained relatively similar between the two runs.

The elementwise and reduction kernels were classified as memory-bound.

### 8.4 Arithmetic Intensity Analysis

Arithmetic intensity is the ratio of floating-point operations performed to the number of bytes transferred from GPU memory.

\[
AI = \frac{\text{FLOPs}}{\text{Bytes moved}}
\]

The classification is determined by comparing arithmetic intensity with the GPU's ridge point.

\[
\text{Ridge Point} =
\frac{\text{Peak FP32 FLOP/s}}
{\text{Peak Memory Bandwidth}}
\]

According to the lab manual:

- GEMM: Approximately 249 FLOP/byte – Compute-bound.
- ReLU: 0.125 FLOP/byte – Memory-bound.
- Multiply: 0.125 FLOP/byte – Memory-bound.
- Add: 0.125 FLOP/byte – Memory-bound.
- Sum reduction: 0.25 FLOP/byte – Memory-bound.

The manual's sample ridge point is approximately 35 FLOP/byte. The actual RTX 5060 Ti ridge point should be calculated using its applicable hardware specifications.

### 8.5 Memory Transfer Observations

**Baseline:**

- Host-to-device transfers used pageable memory.
- Ten host-to-device transfer calls took approximately 123.71 ms in total.
- Copy and kernel overlap was approximately zero in the analyzer output.
- Memory transfers contributed significantly to the observed execution overhead.

**Optimized:**

- Host-to-device transfers used pinned memory.
- Ten host-to-device transfer calls took approximately 49.76 ms in total.
- Approximately 38.58 ms of memory-copy activity overlapped with kernel execution.
- The optimized execution showed substantially less idle time in the profiled window.

These observations indicate that pinned memory and asynchronous execution helped reduce transfer overhead and improve GPU activity.

## 9. Bottlenecks Found and Fixes Applied

| No. | Bottleneck found | Fix applied | Observed result |
|---|---|---|---|
| 1 | Pageable host memory transfers | Allocated pinned host memory using `pin_memory()` | H2D transfer time reduced from 123.71 ms to 49.76 ms |
| 2 | Sequential memory copies and kernel execution | Used two CUDA streams and double buffering | 38.58 ms of copy-compute overlap |
| 3 | GPU idle periods between operations | Prefetched the next batch while processing the current batch | Idle-gap duration reduced from 116.36 ms to 1.40 ms |
| 4 | Memory-bound elementwise operations | Identified as candidates for further kernel fusion | Further optimization not implemented in this experiment |

## 10. Perfetto Timeline Analysis

Perfetto was used to visualize the GPU execution timeline and inspect the relationship between memory transfers and kernel execution.

### 10.1 Baseline Timeline

![Baseline Perfetto Timeline](screenshots/Baseline_Perfetto_Timeline.jpeg)

The baseline timeline shows pageable host-to-device memory transfer activity. The execution has less overlap between memory transfers and GPU computation.

### 10.2 Optimized Timeline

![Optimized Perfetto Timeline](screenshots/Optimized_Perfetto_Timeline.jpeg)

The optimized timeline shows pinned-memory transfer activity and the use of CUDA execution streams. The trace analysis reports 38.58 ms of copy and kernel overlap.

### 10.3 Trace Analysis Comparison

![Trace Analysis Comparison](screenshots/Trace_Analysis_Comparison.jpeg)

The comparison shows the reduction in memory-copy duration and idle time, together with the increase in profiler-derived GPU utilization.

## 11. Performance Analysis

The baseline workload required 4.316 seconds to complete, whereas the optimized workload required 1.949 seconds.

The optimized workload achieved approximately 2.21 times the baseline throughput.

The profiling results also show that:

1. Host-to-device transfer duration decreased from 123.71 ms to 49.76 ms.
2. The optimized execution achieved 38.58 ms of copy and kernel overlap.
3. Profiler-derived GPU utilization increased from 45.6% to 86.4%.
4. Total idle duration for gaps above 50 microseconds decreased from 116.36 ms to 1.40 ms.
5. The matrix multiplication kernel remained relatively similar in execution time, while the elementwise and reduction operations showed lower execution times.

The results indicate that improving memory-transfer behavior and overlapping data movement with computation can significantly improve overall GPU workload performance.

## 12. Troubleshooting

The following table covers common problems encountered during GPU profiling and CUDA execution.

| Problem | Possible cause | Solution |
|---|---|---|
| `torch.cuda.is_available()` returns `False` | Outdated GPU driver or CPU-only PyTorch installation | Update the NVIDIA driver and install a CUDA-compatible PyTorch build |
| CUDA out of memory | GPU memory is insufficient for the selected batch size | Reduce batch size using `--rows 8192` or `--rows 4096` |
| No kernels found in trace | Profiler or CUPTI initialization problem | Update the GPU driver, close other profiler sessions and retry |
| CUPTI error | Driver compatibility or profiler conflict | Close other Python/GPU profiling applications and retry |
| Optimized execution is not faster | Pinned transfers are not being used effectively, or another application is using the GPU | Verify pinned-memory transfer names, close other GPU applications and use high-performance power mode |
| Copy and kernels do not overlap | GPU or driver mode limits concurrent execution | Check CUDA stream usage, event synchronization and driver limitations; report the observed result |
| NVIDIA-SMI log contains very few samples | Execution is too short for sufficient monitoring samples | Increase the number of batches, for example using `--batches 400` |
| Checksums differ significantly | Incorrect stream synchronization or buffer reuse | Verify `copied` and `freed` CUDA events and restore the original `run_optimized()` implementation |
| Python cannot import torch | PyTorch is not installed in the active Python environment | Activate the correct environment and install PyTorch |
| Python cannot import required modules | Missing dependencies or incorrect environment | Install the required packages in the active environment |

### 12.1 Useful Diagnostic Commands

Check Python version:

```bash
python --version
```

Check NVIDIA GPU and driver:

```bash
nvidia-smi
```

Check CUDA availability in PyTorch:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

Check PyTorch version:

```bash
python -c "import torch; print(torch.__version__)"
```

Check CUDA version supported by the installed PyTorch build:

```bash
python -c "import torch; print(torch.version.cuda)"
```

Run with a smaller workload if GPU memory is insufficient:

```bash
python gpu_workload.py --mode baseline --rows 8192
```

## 13. Conclusion

The experiment successfully demonstrated GPU profiling and utilization optimization using PyTorch, CUDA, PyTorch Profiler, and Perfetto.

The baseline implementation showed considerable host-to-device transfer overhead and limited overlap between memory copies and kernel execution.

The optimized implementation used pinned host memory, asynchronous transfers, CUDA streams, double buffering, and CUDA events to improve execution efficiency.

The measured workload execution time decreased from 4.316 seconds to 1.949 seconds, achieving approximately 2.21× speed-up. Profiler-derived GPU utilization increased from 45.6% to 86.4%, while the host-to-device transfer duration decreased from 123.71 ms to 49.76 ms.

Therefore, the experiment demonstrates that efficient memory management and overlapping data transfers with GPU computation can improve GPU utilization and overall workload performance.

## 14. Reproducibility

Run the baseline workload:

```bash
python gpu_workload.py --mode baseline --profile
```

Run the optimized workload:

```bash
python gpu_workload.py --mode optimized --profile
```

Analyze both traces:

```bash
python analyze_trace.py trace_baseline.json trace_optimized.json
```

For NVIDIA-SMI monitoring, open another terminal.

Baseline monitoring:

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_baseline.csv
```

Optimized monitoring:

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_optimized.csv
```

Stop monitoring with `Ctrl+C` after the respective workload finishes.

Open the generated JSON trace files in Perfetto to inspect the execution timeline.

## 15. Tools and Technologies

- Python
- PyTorch
- CUDA
- NVIDIA GeForce RTX 5060 Ti
- PyTorch Profiler
- Perfetto
- NVIDIA-SMI

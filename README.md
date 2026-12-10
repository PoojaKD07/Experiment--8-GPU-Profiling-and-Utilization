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

The original GPU workload was executed without the memory-transfer and stream optimizations.

The baseline implementation used pageable host memory for host-to-device transfers. The workload was profiled to identify:

- GPU kernel execution time.
- Host-to-device memory-copy time.
- Device-to-host memory-copy time.
- GPU idle periods.
- GPU activity and utilization within the profiled window.

The generated profiler trace was saved as `trace_baseline.json`.

### 5.2 Optimized Execution

The workload was modified to improve memory-transfer efficiency and GPU execution overlap.

The optimization techniques included:

- **Pinned host memory:** Host memory was pinned to support more efficient asynchronous transfers.
- **Asynchronous transfers:** Memory transfers were issued asynchronously where supported.
- **CUDA streams:** Multiple CUDA streams were used to coordinate GPU operations.
- **Double buffering:** Data buffers were used in a pipeline to reduce unnecessary waiting between data transfer and computation.
- **CUDA events:** Events were used to coordinate execution and synchronization.

The optimized profiler trace was saved as `trace_optimized.json`.

### 5.3 Profiling and Analysis

Both traces were analyzed using the custom `analyze_trace.py` script.

Perfetto was used to inspect the execution timeline and observe the relationship between memory-copy operations and GPU kernels.

## 6. Experimental Configuration

| Parameter | Value |
|---|---:|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| Batch size | 67 MB |
| Number of batches | 200 |
| Baseline memory type | Pageable host memory |
| Optimized memory type | Pinned host memory |
| Execution modes | Baseline and Optimized |

## 7. Results and Observations

### 7.1 Workload Execution Comparison

The following values were obtained from the workload execution outputs.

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

### 7.2 GPU Profiling Observation Table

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

**Note:** GPU utilization in this table is calculated from the profiler's kernel-busy time divided by the profiled activity-window duration. It is not the same measurement as the utilization percentage reported by NVIDIA-SMI.

The profiled activity window is also different from the total workload execution time reported in Section 7.1.

### 7.3 Kernel-Level Observations

The trace analysis identified matrix multiplication, elementwise operations, and reduction operations.

| Kernel category | Baseline time | Optimized time | Classification |
|---|---:|---:|---|
| Matrix multiplication (GEMM) | 62.51 ms | 61.42 ms | Compute-bound |
| Elementwise operation 1 | 17.34 ms | 10.96 ms | Memory-bound |
| Elementwise operation 2 | 15.88 ms | 10.41 ms | Memory-bound |
| Elementwise operation 3 | 15.38 ms | 9.90 ms | Memory-bound |
| Reduction operation | 1.99 ms | 1.37 ms | Memory-bound |

The GEMM kernel represents the major compute-intensive operation. Its execution time remained relatively similar between the two runs.

The elementwise and reduction kernels were classified as memory-bound in the trace-analysis output.

### 7.4 Memory Transfer Observations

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

## 8. Perfetto Timeline Analysis

Perfetto was used to visualize the GPU execution timeline and inspect the relationship between memory transfers and kernel execution.

### 8.1 Baseline Timeline

![Baseline Perfetto Timeline](screenshots/Baseline_Perfetto_Timeline.jpeg)

The baseline timeline shows pageable host-to-device memory transfer activity. The execution has less overlap between memory transfers and GPU computation.

### 8.2 Optimized Timeline

![Optimized Perfetto Timeline](screenshots/Optimized_Perfetto_Timeline.jpeg)

The optimized timeline shows pinned-memory transfer activity and the use of CUDA execution streams. The trace analysis reports 38.58 ms of copy and kernel overlap.

### 8.3 Trace Analysis Comparison

![Trace Analysis Comparison](screenshots/Trace_Analysis_Comparison.jpeg)

The comparison shows the reduction in memory-copy duration and idle time, together with the increase in profiler-derived GPU utilization.

## 9. Performance Analysis

The baseline workload required 4.316 seconds to complete, whereas the optimized workload required 1.949 seconds.

The optimized workload achieved approximately 2.21 times the baseline throughput.

The profiling results also show that:

1. Host-to-device transfer duration decreased from 123.71 ms to 49.76 ms.
2. The optimized execution achieved 38.58 ms of copy and kernel overlap.
3. Profiler-derived GPU utilization increased from 45.6% to 86.4%.
4. Total idle duration for gaps above 50 microseconds decreased from 116.36 ms to 1.40 ms.
5. The matrix multiplication kernel remained relatively similar in execution time, while the elementwise and reduction operations showed lower execution times.

The results indicate that improving memory-transfer behavior and overlapping data movement with computation can significantly improve overall GPU workload performance.

## 10. Conclusion

The experiment successfully demonstrated GPU profiling and utilization optimization using PyTorch, CUDA, PyTorch Profiler, and Perfetto.

The baseline implementation showed considerable host-to-device transfer overhead and limited overlap between memory copies and kernel execution.

The optimized implementation used pinned host memory, asynchronous transfers, CUDA streams, double buffering, and CUDA events to improve execution efficiency.

The measured workload execution time decreased from 4.316 seconds to 1.949 seconds, achieving approximately 2.21× speed-up. Profiler-derived GPU utilization increased from 45.6% to 86.4%, while the host-to-device transfer duration decreased from 123.71 ms to 49.76 ms.

Therefore, the experiment demonstrates that efficient memory management and overlapping data transfers with GPU computation can improve GPU utilization and overall workload performance.

## 11. Reproducibility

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

Open the generated JSON trace files in Perfetto to inspect the execution timeline.

## 12. Tools and Technologies

- Python
- PyTorch
- CUDA
- NVIDIA GeForce RTX 5060 Ti
- PyTorch Profiler
- Perfetto
- NVIDIA-SMI

---

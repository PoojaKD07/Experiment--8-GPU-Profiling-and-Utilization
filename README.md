# GPU Profiling and Utilization Optimization
### Performance Analysis of Baseline and CUDA-Optimized Workloads

**Institution:** KLE Technological University  
**Experiment:** 7 — Profiling and GPU Utilization  
**GPU:** NVIDIA GeForce RTX 5060 Ti  
**Framework:** PyTorch with CUDA  
**Programming Language:** Python  
**Profiler:** PyTorch Profiler  
**Timeline Visualization:** Perfetto

---

## 1. Abstract

This project investigates GPU utilization and performance optimization using PyTorch and CUDA. The experiment profiles a baseline GPU workload to identify performance bottlenecks associated with host-to-device memory transfers, sequential execution, and GPU idle periods.

An optimized implementation is evaluated using pinned host memory, CUDA streams, and double buffering to enable overlap between data transfers and computation.

The two implementations are compared using execution time, throughput, profiler-derived GPU utilization, memory-copy activity, idle-gap duration, and output checksums.

The experimental results show that the optimized implementation reduces execution time from 4.316 seconds to 1.949 seconds, achieving approximately 2.21× speedup while preserving the output checksum.

## 2. Project Objectives

- Profile GPU workloads and inspect their execution timelines.
- Identify data-transfer overhead and GPU idle periods.
- Analyze CUDA kernel execution and memory-copy operations.
- Classify computational kernels using arithmetic intensity.
- Apply pinned host memory to improve data-transfer efficiency.
- Use CUDA streams and double buffering to overlap data transfer with computation.
- Quantitatively compare baseline and optimized implementations.

## 3. Experimental Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| Python | Python 3.12 |
| Deep Learning Framework | PyTorch |
| GPU Computing Platform | CUDA |
| Profiling Tool | PyTorch Profiler |
| Timeline Visualization | Perfetto |
| GPU Monitoring | NVIDIA-SMI |
| Operating System | Windows |

## 4. Repository Structure

```text
GPU-Profiling-and-Utilization/
│
├── gpu_workload.py
├── analyze_trace.py
├── README.md
│
├── results/
│   ├── trace_baseline.json
│   ├── trace_optimized.json
│   ├── smi_baseline.csv
│   └── smi_optimized.csv
│
└── screenshots/
    ├── Before_Optimization.png
    ├── After_Optimization.png
    └── Final_Comparison.png
```

## 5. Methodology

The experiment consists of two execution configurations.

### 5.1 Baseline Implementation

The baseline workload uses pageable host memory and executes data transfers and GPU computations largely sequentially.

The execution workflow consists of:
1. Transferring input data from host memory to GPU memory.
2. Executing GPU computational kernels.
3. Transferring results back to host memory.
4. Repeating the process for subsequent batches.

The baseline implementation is profiled to identify transfer overhead, kernel execution time, and GPU idle periods.

### 5.2 Optimized Implementation

The optimized workload introduces the following techniques:

**Pinned Host Memory**

Pinned memory is allocated using `.pin_memory()`. It allows more efficient asynchronous host-to-device data transfers by avoiding the additional staging step associated with pageable memory.

**CUDA Streams**

Separate CUDA streams are used to schedule data-transfer and computation operations independently.

**Double Buffering**

Two device buffers are used to support the processing of one batch while another batch is being transferred.

**CUDA Events**

CUDA events coordinate operations between streams and prevent buffers from being reused before their associated operations are complete.

These techniques are intended to reduce transfer overhead and improve GPU execution overlap.

## 6. Experimental Configuration

| Parameter | Value |
|---|---:|
| Number of batches | 200 |
| Batch size | Approximately 67 MB |
| Matrix rows | 16,384 |
| Matrix columns | 1,024 |
| Repetitions | 3 |
| Profiled batches | 10 |
| Execution modes | Baseline and Optimized |

## 7. Experimental Results

### 7.1 Workload Execution Results

The following values were recorded from the baseline and optimized workload executions.

| Metric | Baseline | Optimized |
|---|---:|---:|
| GPU | RTX 5060 Ti | RTX 5060 Ti |
| Number of batches | 200 | 200 |
| Total execution time | 4.316 s | 1.949 s |
| Time per batch | 21.58 ms | 9.74 ms |
| Throughput | 46.3 batches/s | 102.6 batches/s |
| Output checksum | 4.198830e+09 | 4.198830e+09 |

### 7.2 Performance Improvement

The speedup is calculated as:

\[
\text{Speedup} =
\frac{\text{Baseline Execution Time}}
{\text{Optimized Execution Time}}
\]

\[
= \frac{4.316}{1.949}
\approx 2.21
\]

The optimized implementation achieves approximately **2.21× speedup**.

The execution-time reduction is:

\[
\frac{4.316-1.949}{4.316}\times100
\approx 54.8\%
\]

Throughput increases from 46.3 to 102.6 batches per second.

Both implementations produce the same reported checksum, indicating that the optimization preserves the output for the measured workload.

### 7.3 Table 1 — GPU Utilization and Runtime Comparison

| Metric | Baseline | Optimized |
|---|---:|---:|
| Total execution time | 4.316 s | 1.949 s |
| Time per batch | 21.58 ms | 9.74 ms |
| Throughput | 46.3 batches/s | 102.6 batches/s |
| NVIDIA-SMI average GPU utilization | Approx. 66.56% | Approx. 90.50% |
| Analyzer GPU utilization | 45.6% | 86.4% |
| Idle gaps greater than 50 μs | 9 | 9 |
| Total idle-gap duration | 116.36 ms | 1.40 ms |
| Copy/kernel overlap | 0.00 ms | 38.58 ms |
| Host-to-device copy type | Pageable | Pinned |
| Output checksum | 4.198830e+09 | 4.198830e+09 |

**Interpretation**

- NVIDIA-SMI utilization increased in the optimized workload.
- Analyzer-derived utilization increased from 45.6% to 86.4%.
- Total idle-gap duration decreased substantially.
- Copy/kernel overlap increased from zero to 38.58 ms.
- The output checksum remained unchanged.

**Measurement clarification:** NVIDIA-SMI utilization values are approximate workload-interval averages calculated from the captured CSV logs. Analyzer utilization is calculated using kernel busy time divided by the profiler window. These measurements use different sampling methods and time windows and should not be interpreted as identical metrics.

### 7.4 Detailed Profiler Measurements

| Profiler Metric | Baseline | Optimized |
|---|---:|---:|
| Profiled window | 248.14 ms | 108.86 ms |
| Kernel busy time | 113.10 ms | 94.06 ms |
| Kernel busy/window | 45.6% | 86.4% |
| Copy busy time | 123.77 ms | 49.82 ms |
| Copy/kernel overlap | 0.00 ms | 38.58 ms |
| Idle gaps greater than 50 μs | 9 | 9 |
| Total idle-gap duration | 116.36 ms | 1.40 ms |
| HtoD copy calls | 10 | 10 |
| HtoD copy duration | 123.71 ms | 49.76 ms |
| DtoH copy calls | 10 | 10 |
| DtoH copy duration | 0.06 ms | 0.06 ms |

The profiler measurements cover the profiled workload window, whereas the execution times in Section 7.1 represent the complete timed workload. These values therefore describe different measurement intervals.

## 8. Kernel Classification and Arithmetic Intensity

Arithmetic intensity is defined as:

\[
AI = \frac{\text{Floating Point Operations}}
{\text{Bytes Transferred}}
\]

The analyzer identifies one GEMM kernel group, three elementwise kernel groups, and one reduction kernel group.

### Table 2 — Kernel Classification

| Kernel Group | Calls | Baseline Total Time | Optimized Total Time | Approx. AI (FLOP/Byte) | Classification |
|---|---:|---:|---:|---:|---|
| CUTLASS SGEMM / GEMM | 30 | 62.51 ms | 61.42 ms | 249 | Compute-bound |
| Elementwise kernel 1 | 30 | 17.34 ms | 10.41 ms | 0.125 | Memory-bound |
| Elementwise kernel 2 | 30 | 15.88 ms | 9.90 ms | 0.125 | Memory-bound |
| Elementwise kernel 3 | 30 | 15.38 ms | 10.96 ms | 0.125 | Memory-bound |
| Reduction kernel | 10 | 1.99 ms | 1.37 ms | 0.25 | Memory-bound |

**Classification basis**

- GEMM has relatively high arithmetic intensity and is classified as compute-bound.
- Elementwise operations perform relatively little arithmetic per byte transferred and are classified as memory-bound.
- The reduction kernel is also classified as memory-bound.

The arithmetic-intensity values are based on the workload operation dimensions and the calculations provided in the experiment manual. They are analytical estimates, not direct measurements from the profiler.

The ridge-point comparison should use the GPU's peak FP32 throughput divided by its memory bandwidth. The sample ridge point in the lab manual is approximately 35 FLOP/byte for its reference GPU; this value is not asserted as the measured ridge point of the RTX 5060 Ti.

## 9. Timeline Analysis Using Perfetto

### 9.1 Baseline Timeline

The baseline trace shows:
- Host-to-device transfers labelled `Memcpy HtoD (Pageable -> Device)`.
- GPU copy and kernel operations occurring largely sequentially.
- No measured copy/kernel overlap.
- Nine idle gaps greater than 50 μs.
- A total idle-gap duration of 116.36 ms.

### 9.2 Optimized Timeline

The optimized trace shows:
- Host-to-device transfers labelled `Memcpy HtoD (Pinned -> Device)`.
- Separate CUDA stream activity for data transfer and computation.
- Copy and kernel operations overlapping in the timeline.
- A measured copy/kernel overlap of 38.58 ms.
- A reduction in total idle-gap duration to 1.40 ms.

### 9.3 Timeline Evidence

**Baseline execution**

![Baseline Perfetto Timeline](screenshots/Before_Optimization.png)

**Optimized execution**

![Optimized Perfetto Timeline](screenshots/After_Optimization.png)

**Profiler comparison**

![Profiler Comparison](screenshots/Final_Comparison.png)

## 10. Bottlenecks Identified and Optimization Applied

| No. | Identified Bottleneck | Evidence | Optimization |
|---:|---|---|---|
| 1 | Pageable host memory transfers | Baseline HtoD transfer is labelled Pageable | Use pinned host memory through `.pin_memory()` |
| 2 | Sequential copy and computation | Baseline copy/kernel overlap is 0.00 ms | Use separate CUDA streams |
| 3 | GPU idle periods | Baseline idle-gap duration is 116.36 ms | Apply asynchronous transfers and double buffering |
| 4 | Repeated memory-bound elementwise operations | Three elementwise kernel groups are classified as memory-bound | Consider kernel fusion or `torch.compile` as future optimization |

The first three bottlenecks were addressed by the optimized implementation. Kernel fusion is identified as a possible future improvement and was not implemented as part of this experiment.

## 11. Discussion

The baseline implementation demonstrates the performance impact of pageable host memory and largely sequential copy/compute execution.

After optimization, pinned host memory reduces the measured HtoD copy duration from 123.71 ms to 49.76 ms within the profiled windows.

The use of separate CUDA streams and double buffering enables copy/kernel overlap, measured at 38.58 ms. The analyzer-derived GPU utilization increases from 45.6% to 86.4%.

The total idle-gap duration decreases from 116.36 ms to 1.40 ms. These observations are consistent with improved scheduling of data transfers and computation.

The GEMM kernel remains the largest individual kernel-time contributor in both traces. Elementwise and reduction kernels have lower arithmetic intensity and are classified as memory-bound.

## 12. Conclusion

This experiment evaluated GPU utilization and performance before and after applying CUDA-based optimization techniques.

The baseline workload exhibited pageable host-to-device transfers, largely sequential copy and computation activity, and measurable GPU idle periods.

The optimized workload introduced pinned host memory, separate CUDA streams, and double buffering to improve data-transfer efficiency and enable copy/compute overlap.

The measured total execution time decreased from 4.316 seconds to 1.949 seconds, achieving approximately 2.21× speedup. Analyzer-derived GPU utilization increased from 45.6% to 86.4%, while copy/kernel overlap increased from 0.00 ms to 38.58 ms.

The total idle-gap duration decreased from 116.36 ms to 1.40 ms. Both implementations produced the same output checksum of 4.198830e+09.

The results demonstrate that efficient host-device memory transfers and overlapping data movement with computation can significantly improve GPU utilization and workload performance.

## 13. Reproducibility

The experiment can be reproduced using the provided Python scripts and the commands below.

**Baseline workload**

```bash
python gpu_workload.py --mode baseline --profile
```

**Optimized workload**

```bash
python gpu_workload.py --mode optimized --profile
```

**Trace analysis and comparison**

```bash
python analyze_trace.py trace_baseline.json trace_optimized.json
```

GPU utilization can be monitored using NVIDIA-SMI during workload execution.

---

**Project:** GPU Profiling and Utilization Optimization  
**Academic Experiment:** Experiment 7  
**Institution:** KLE Technological University

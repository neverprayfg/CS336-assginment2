给一个分析表 ： True
device: NVIDIA GeForce RTX 3080
batch_size: 1
causal: True
warmup: 10
rep: 25

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 16 | bf16 | triton | 0.007 | 0.238 | 0.542 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 16 | bf16 | pytorch | 0.066 | 0.507 | 2.105 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 16 | fp32 | triton | 0.008 | 0.063 | 0.596 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 16 | fp32 | pytorch | 0.056 | 0.315 | 1.203 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 32 | bf16 | triton | 0.008 | 0.065 | 0.333 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 32 | bf16 | pytorch | 0.064 | 0.334 | 1.536 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 32 | fp32 | triton | 0.008 | 0.279 | 0.554 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 32 | fp32 | pytorch | 0.083 | 0.408 | 1.220 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 64 | bf16 | triton | 0.008 | 0.263 | 0.549 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 64 | bf16 | pytorch | 0.065 | 0.334 | 1.410 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 64 | fp32 | triton | 0.009 | 0.090 | 0.381 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 64 | fp32 | pytorch | 0.057 | 0.317 | 1.678 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 128 | bf16 | triton | 0.009 | 0.241 | 0.395 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 128 | bf16 | pytorch | 0.088 | 0.413 | 1.376 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 128 | fp32 | triton | 0.012 | 0.269 | 0.353 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 128 | fp32 | pytorch | 0.112 | 0.400 | 1.448 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 16 | bf16 | triton | 0.009 | 0.144 | 0.355 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 16 | bf16 | pytorch | 0.094 | 0.653 | 1.810 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 16 | fp32 | triton | 0.011 | 0.221 | 0.552 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 16 | fp32 | pytorch | 0.062 | 0.722 | 1.637 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 32 | bf16 | triton | 0.010 | 0.255 | 0.549 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 32 | bf16 | pytorch | 0.137 | 0.601 | 1.713 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 32 | fp32 | triton | 0.011 | 0.267 | 0.550 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 32 | fp32 | pytorch | 0.066 | 0.548 | 1.683 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 64 | bf16 | triton | 0.011 | 0.271 | 0.569 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 64 | bf16 | pytorch | 0.129 | 0.411 | 1.568 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 64 | fp32 | triton | 0.014 | 0.255 | 0.553 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 64 | fp32 | pytorch | 0.062 | 0.606 | 1.714 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 128 | bf16 | triton | 0.013 | 0.261 | 0.513 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 128 | bf16 | pytorch | 0.064 | 0.616 | 1.719 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 128 | fp32 | triton | 0.016 | 0.209 | 0.549 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 128 | fp32 | pytorch | 0.064 | 0.339 | 0.963 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 16 | bf16 | triton | 0.013 | 0.077 | 0.460 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 16 | bf16 | pytorch | 0.066 | 0.543 | 1.739 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 16 | fp32 | triton | 0.018 | 0.257 | 0.425 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 16 | fp32 | pytorch | 0.085 | 0.513 | 1.322 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 32 | bf16 | triton | 0.016 | 0.248 | 0.375 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 32 | bf16 | pytorch | 0.064 | 0.344 | 1.250 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 32 | fp32 | triton | 0.018 | 0.104 | 0.530 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 32 | fp32 | pytorch | 0.069 | 0.337 | 1.271 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 64 | bf16 | triton | 0.017 | 0.080 | 0.383 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 64 | bf16 | pytorch | 0.091 | 0.339 | 1.360 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 64 | fp32 | triton | 0.021 | 0.133 | 0.377 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 64 | fp32 | pytorch | 0.072 | 0.577 | 1.753 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 128 | bf16 | triton | 0.021 | 0.285 | 0.643 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 128 | bf16 | pytorch | 0.175 | 0.570 | 1.503 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 128 | fp32 | triton | 0.027 | 0.207 | 0.544 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 128 | fp32 | pytorch | 0.131 | 0.826 | 1.625 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 16 | bf16 | triton | 0.021 | 0.328 | 0.559 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 16 | bf16 | pytorch | 0.200 | 0.838 | 1.608 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 16 | fp32 | triton | 0.031 | 0.322 | 0.678 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 16 | fp32 | pytorch | 0.144 | 0.593 | 1.690 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 32 | bf16 | triton | 0.026 | 0.268 | 0.666 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 32 | bf16 | pytorch | 0.204 | 0.634 | 1.966 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 32 | fp32 | triton | 0.031 | 0.275 | 0.589 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 32 | fp32 | pytorch | 0.298 | 0.620 | 1.873 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 64 | bf16 | triton | 0.030 | 0.268 | 0.568 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 64 | bf16 | pytorch | 0.171 | 0.535 | 1.791 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 64 | fp32 | triton | 0.037 | 0.323 | 0.583 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 64 | fp32 | pytorch | 0.147 | 0.590 | 1.839 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 128 | bf16 | triton | 0.037 | 0.296 | 0.576 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 128 | bf16 | pytorch | 0.125 | 0.518 | 1.808 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 128 | fp32 | triton | 0.050 | 0.320 | 0.652 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 128 | fp32 | pytorch | 0.163 | 0.466 | 1.742 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 16 | bf16 | triton | 0.047 | 0.260 | 0.563 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 16 | bf16 | pytorch | 0.356 | 0.642 | 1.790 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 16 | fp32 | triton | 0.076 | 0.257 | 0.579 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 16 | fp32 | pytorch | 0.510 | 0.650 | 1.696 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 32 | bf16 | triton | 0.057 | 0.268 | 0.369 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 32 | bf16 | pytorch | 0.361 | 0.518 | 1.695 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 32 | fp32 | triton | 0.068 | 0.329 | 0.395 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 32 | fp32 | pytorch | 0.515 | 0.604 | 1.528 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 64 | bf16 | triton | 0.064 | 0.177 | 0.497 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 64 | bf16 | pytorch | 0.369 | 0.487 | 1.765 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 64 | fp32 | triton | 0.088 | 0.385 | 0.594 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 64 | fp32 | pytorch | 0.538 | 0.670 | 1.755 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 128 | bf16 | triton | 0.086 | 0.264 | 0.411 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 128 | bf16 | pytorch | 0.391 | 0.411 | 1.716 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 128 | fp32 | triton | 0.177 | 0.719 | 0.891 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 2048 | 128 | fp32 | pytorch | 0.601 | 0.813 | 1.738 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 16 | bf16 | triton | 0.130 | 0.497 | 0.625 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 16 | bf16 | pytorch | 1.075 | 1.148 | 2.210 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 16 | fp32 | triton | 0.232 | 0.686 | 0.915 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 16 | fp32 | pytorch | 1.733 | 2.111 | 3.834 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 32 | bf16 | triton | 0.130 | 0.556 | 0.683 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 32 | bf16 | pytorch | 1.035 | 1.135 | 2.180 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 32 | fp32 | triton | 0.174 | 0.942 | 1.113 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 32 | fp32 | pytorch | 1.717 | 2.132 | 3.853 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 64 | bf16 | triton | 0.162 | 0.467 | 0.628 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 64 | bf16 | pytorch | 1.046 | 1.137 | 2.172 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 64 | fp32 | triton | 0.290 | 1.207 | 1.700 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 64 | fp32 | pytorch | 1.820 | 2.308 | 4.108 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 128 | bf16 | triton | 0.309 | 0.873 | 1.190 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 128 | bf16 | pytorch | 1.240 | 1.566 | 2.801 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 128 | fp32 | triton | 0.591 | 2.834 | 3.502 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 128 | fp32 | pytorch | 2.036 | 2.713 | 4.699 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8192 | 16 | bf16 | triton | 0.404 | 1.613 | 2.018 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8192 | 16 | bf16 | pytorch | 3.641 | 4.286 | 7.930 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8192 | 16 | fp32 | triton | 0.784 | 2.182 | 3.026 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8192 | 16 | fp32 | pytorch | 6.525 | 8.086 | 14.600 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8192 | 32 | bf16 | triton | 0.490 | 1.962 | 2.447 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8192 | 32 | bf16 | pytorch | 3.650 | 4.298 | 7.948 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8192 | 32 | fp32 | triton | 0.669 | 3.465 | 4.126 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8192 | 32 | fp32 | pytorch | 6.600 | 8.252 | 14.853 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8192 | 64 | bf16 | triton | 0.612 | 1.824 | 2.437 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8192 | 64 | bf16 | pytorch | 3.680 | 4.337 | 8.014 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8192 | 64 | fp32 | triton | 1.118 | 4.733 | 5.830 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8192 | 64 | fp32 | pytorch | 6.843 | 8.680 | 15.520 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8192 | 128 | bf16 | triton | 1.081 | 3.386 | 4.604 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8192 | 128 | bf16 | pytorch | 3.851 | 4.834 | 8.690 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8192 | 128 | fp32 | triton | 2.317 | 11.309 | 12.261 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8192 | 128 | fp32 | pytorch | 7.520 | 10.506 | 18.031 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 16 | bf16 | triton | 1.541 | 6.292 | 7.972 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 16 | bf16 | pytorch | 14.063 | 16.895 | 30.918 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 16 | fp32 | triton | 3.112 | 8.665 | 11.932 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 16 | fp32 | pytorch | 26.626 | 31.940 | 58.631 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 32 | bf16 | triton | 1.859 | 7.709 | 9.658 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 32 | bf16 | pytorch | 14.074 | 16.949 | 31.044 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 32 | fp32 | triton | 2.591 | 13.646 | 16.380 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 32 | fp32 | pytorch | 27.164 | 32.870 | 60.115 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 64 | bf16 | triton | 2.411 | 7.240 | 10.060 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 64 | bf16 | pytorch | 14.158 | 17.123 | 31.285 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 64 | fp32 | triton | 4.573 | 18.781 | 22.959 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 64 | fp32 | pytorch | 27.654 | 34.233 | 61.807 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 128 | bf16 | triton | 4.451 | 12.866 | 17.299 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 128 | bf16 | pytorch | 14.905 | 19.069 | 33.990 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 128 | fp32 | triton | 9.548 | 39.837 | 49.220 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16384 | 128 | fp32 | pytorch | 30.652 | 41.601 | 72.267 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 16 | bf16 | triton | 6.395 | 24.694 | 31.319 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 16 | bf16 | pytorch | 57.691 | 67.344 | 125.091 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 16 | fp32 | triton | 12.389 | 34.201 | 46.590 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 16 | fp32 | pytorch | 114.769 | OOM | OOM |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 32 | bf16 | triton | 7.390 | 30.424 | 38.295 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 32 | bf16 | pytorch | 58.081 | 67.840 | 126.099 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 32 | fp32 | triton | 10.876 | 54.323 | 66.605 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 32 | fp32 | pytorch | 116.361 | OOM | OOM |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 64 | bf16 | triton | 10.004 | 29.211 | 39.337 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 64 | bf16 | pytorch | 58.563 | 68.537 | 127.294 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 64 | fp32 | triton | 18.686 | 76.889 | 95.325 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 64 | fp32 | pytorch | 119.687 | 138.638 | 258.746 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 128 | bf16 | triton | 17.870 | 51.137 | 69.490 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 128 | bf16 | pytorch | 61.639 | 76.827 | 138.614 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 128 | fp32 | triton | 39.969 | 166.918 | 207.805 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 32768 | 128 | fp32 | pytorch | 131.936 | 168.895 | 300.853 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 16 | bf16 | triton | 25.500 | 99.601 | 127.347 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 16 | bf16 | pytorch | OOM | OOM | OOM |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 16 | fp32 | triton | 49.104 | 136.458 | 186.189 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 16 | fp32 | pytorch | OOM | OOM | OOM |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 32 | bf16 | triton | 29.230 | 122.892 | 152.789 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 32 | bf16 | pytorch | OOM | OOM | OOM |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 32 | fp32 | triton | 42.932 | 218.113 | 259.303 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 32 | fp32 | pytorch | OOM | OOM | OOM |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 64 | bf16 | triton | 38.560 | 116.128 | 155.254 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 64 | bf16 | pytorch | OOM | OOM | OOM |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 64 | fp32 | triton | 73.754 | 302.858 | 377.143 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 64 | fp32 | pytorch | OOM | OOM | OOM |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 128 | bf16 | triton | 73.844 | 204.228 | 274.853 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 128 | bf16 | pytorch | OOM | OOM | OOM |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 128 | fp32 | triton | 165.330 | 652.030 | 817.612 |

| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 128 | fp32 | pytorch | OOM | OOM | OOM |

full results:
| seq_len | dim | dtype | impl | forward ms | backward ms | fwd+bwd ms |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 16 | bf16 | triton | 0.007 | 0.238 | 0.542 |
| 128 | 16 | bf16 | pytorch | 0.066 | 0.507 | 2.105 |
| 128 | 16 | fp32 | triton | 0.008 | 0.063 | 0.596 |
| 128 | 16 | fp32 | pytorch | 0.056 | 0.315 | 1.203 |
| 128 | 32 | bf16 | triton | 0.008 | 0.065 | 0.333 |
| 128 | 32 | bf16 | pytorch | 0.064 | 0.334 | 1.536 |
| 128 | 32 | fp32 | triton | 0.008 | 0.279 | 0.554 |
| 128 | 32 | fp32 | pytorch | 0.083 | 0.408 | 1.220 |
| 128 | 64 | bf16 | triton | 0.008 | 0.263 | 0.549 |
| 128 | 64 | bf16 | pytorch | 0.065 | 0.334 | 1.410 |
| 128 | 64 | fp32 | triton | 0.009 | 0.090 | 0.381 |
| 128 | 64 | fp32 | pytorch | 0.057 | 0.317 | 1.678 |
| 128 | 128 | bf16 | triton | 0.009 | 0.241 | 0.395 |
| 128 | 128 | bf16 | pytorch | 0.088 | 0.413 | 1.376 |
| 128 | 128 | fp32 | triton | 0.012 | 0.269 | 0.353 |
| 128 | 128 | fp32 | pytorch | 0.112 | 0.400 | 1.448 |
| 256 | 16 | bf16 | triton | 0.009 | 0.144 | 0.355 |
| 256 | 16 | bf16 | pytorch | 0.094 | 0.653 | 1.810 |
| 256 | 16 | fp32 | triton | 0.011 | 0.221 | 0.552 |
| 256 | 16 | fp32 | pytorch | 0.062 | 0.722 | 1.637 |
| 256 | 32 | bf16 | triton | 0.010 | 0.255 | 0.549 |
| 256 | 32 | bf16 | pytorch | 0.137 | 0.601 | 1.713 |
| 256 | 32 | fp32 | triton | 0.011 | 0.267 | 0.550 |
| 256 | 32 | fp32 | pytorch | 0.066 | 0.548 | 1.683 |
| 256 | 64 | bf16 | triton | 0.011 | 0.271 | 0.569 |
| 256 | 64 | bf16 | pytorch | 0.129 | 0.411 | 1.568 |
| 256 | 64 | fp32 | triton | 0.014 | 0.255 | 0.553 |
| 256 | 64 | fp32 | pytorch | 0.062 | 0.606 | 1.714 |
| 256 | 128 | bf16 | triton | 0.013 | 0.261 | 0.513 |
| 256 | 128 | bf16 | pytorch | 0.064 | 0.616 | 1.719 |
| 256 | 128 | fp32 | triton | 0.016 | 0.209 | 0.549 |
| 256 | 128 | fp32 | pytorch | 0.064 | 0.339 | 0.963 |
| 512 | 16 | bf16 | triton | 0.013 | 0.077 | 0.460 |
| 512 | 16 | bf16 | pytorch | 0.066 | 0.543 | 1.739 |
| 512 | 16 | fp32 | triton | 0.018 | 0.257 | 0.425 |
| 512 | 16 | fp32 | pytorch | 0.085 | 0.513 | 1.322 |
| 512 | 32 | bf16 | triton | 0.016 | 0.248 | 0.375 |
| 512 | 32 | bf16 | pytorch | 0.064 | 0.344 | 1.250 |
| 512 | 32 | fp32 | triton | 0.018 | 0.104 | 0.530 |
| 512 | 32 | fp32 | pytorch | 0.069 | 0.337 | 1.271 |
| 512 | 64 | bf16 | triton | 0.017 | 0.080 | 0.383 |
| 512 | 64 | bf16 | pytorch | 0.091 | 0.339 | 1.360 |
| 512 | 64 | fp32 | triton | 0.021 | 0.133 | 0.377 |
| 512 | 64 | fp32 | pytorch | 0.072 | 0.577 | 1.753 |
| 512 | 128 | bf16 | triton | 0.021 | 0.285 | 0.643 |
| 512 | 128 | bf16 | pytorch | 0.175 | 0.570 | 1.503 |
| 512 | 128 | fp32 | triton | 0.027 | 0.207 | 0.544 |
| 512 | 128 | fp32 | pytorch | 0.131 | 0.826 | 1.625 |
| 1024 | 16 | bf16 | triton | 0.021 | 0.328 | 0.559 |
| 1024 | 16 | bf16 | pytorch | 0.200 | 0.838 | 1.608 |
| 1024 | 16 | fp32 | triton | 0.031 | 0.322 | 0.678 |
| 1024 | 16 | fp32 | pytorch | 0.144 | 0.593 | 1.690 |
| 1024 | 32 | bf16 | triton | 0.026 | 0.268 | 0.666 |
| 1024 | 32 | bf16 | pytorch | 0.204 | 0.634 | 1.966 |
| 1024 | 32 | fp32 | triton | 0.031 | 0.275 | 0.589 |
| 1024 | 32 | fp32 | pytorch | 0.298 | 0.620 | 1.873 |
| 1024 | 64 | bf16 | triton | 0.030 | 0.268 | 0.568 |
| 1024 | 64 | bf16 | pytorch | 0.171 | 0.535 | 1.791 |
| 1024 | 64 | fp32 | triton | 0.037 | 0.323 | 0.583 |
| 1024 | 64 | fp32 | pytorch | 0.147 | 0.590 | 1.839 |
| 1024 | 128 | bf16 | triton | 0.037 | 0.296 | 0.576 |
| 1024 | 128 | bf16 | pytorch | 0.125 | 0.518 | 1.808 |
| 1024 | 128 | fp32 | triton | 0.050 | 0.320 | 0.652 |
| 1024 | 128 | fp32 | pytorch | 0.163 | 0.466 | 1.742 |
| 2048 | 16 | bf16 | triton | 0.047 | 0.260 | 0.563 |
| 2048 | 16 | bf16 | pytorch | 0.356 | 0.642 | 1.790 |
| 2048 | 16 | fp32 | triton | 0.076 | 0.257 | 0.579 |
| 2048 | 16 | fp32 | pytorch | 0.510 | 0.650 | 1.696 |
| 2048 | 32 | bf16 | triton | 0.057 | 0.268 | 0.369 |
| 2048 | 32 | bf16 | pytorch | 0.361 | 0.518 | 1.695 |
| 2048 | 32 | fp32 | triton | 0.068 | 0.329 | 0.395 |
| 2048 | 32 | fp32 | pytorch | 0.515 | 0.604 | 1.528 |
| 2048 | 64 | bf16 | triton | 0.064 | 0.177 | 0.497 |
| 2048 | 64 | bf16 | pytorch | 0.369 | 0.487 | 1.765 |
| 2048 | 64 | fp32 | triton | 0.088 | 0.385 | 0.594 |
| 2048 | 64 | fp32 | pytorch | 0.538 | 0.670 | 1.755 |
| 2048 | 128 | bf16 | triton | 0.086 | 0.264 | 0.411 |
| 2048 | 128 | bf16 | pytorch | 0.391 | 0.411 | 1.716 |
| 2048 | 128 | fp32 | triton | 0.177 | 0.719 | 0.891 |
| 2048 | 128 | fp32 | pytorch | 0.601 | 0.813 | 1.738 |
| 4096 | 16 | bf16 | triton | 0.130 | 0.497 | 0.625 |
| 4096 | 16 | bf16 | pytorch | 1.075 | 1.148 | 2.210 |
| 4096 | 16 | fp32 | triton | 0.232 | 0.686 | 0.915 |
| 4096 | 16 | fp32 | pytorch | 1.733 | 2.111 | 3.834 |
| 4096 | 32 | bf16 | triton | 0.130 | 0.556 | 0.683 |
| 4096 | 32 | bf16 | pytorch | 1.035 | 1.135 | 2.180 |
| 4096 | 32 | fp32 | triton | 0.174 | 0.942 | 1.113 |
| 4096 | 32 | fp32 | pytorch | 1.717 | 2.132 | 3.853 |
| 4096 | 64 | bf16 | triton | 0.162 | 0.467 | 0.628 |
| 4096 | 64 | bf16 | pytorch | 1.046 | 1.137 | 2.172 |
| 4096 | 64 | fp32 | triton | 0.290 | 1.207 | 1.700 |
| 4096 | 64 | fp32 | pytorch | 1.820 | 2.308 | 4.108 |
| 4096 | 128 | bf16 | triton | 0.309 | 0.873 | 1.190 |
| 4096 | 128 | bf16 | pytorch | 1.240 | 1.566 | 2.801 |
| 4096 | 128 | fp32 | triton | 0.591 | 2.834 | 3.502 |
| 4096 | 128 | fp32 | pytorch | 2.036 | 2.713 | 4.699 |
| 8192 | 16 | bf16 | triton | 0.404 | 1.613 | 2.018 |
| 8192 | 16 | bf16 | pytorch | 3.641 | 4.286 | 7.930 |
| 8192 | 16 | fp32 | triton | 0.784 | 2.182 | 3.026 |
| 8192 | 16 | fp32 | pytorch | 6.525 | 8.086 | 14.600 |
| 8192 | 32 | bf16 | triton | 0.490 | 1.962 | 2.447 |
| 8192 | 32 | bf16 | pytorch | 3.650 | 4.298 | 7.948 |
| 8192 | 32 | fp32 | triton | 0.669 | 3.465 | 4.126 |
| 8192 | 32 | fp32 | pytorch | 6.600 | 8.252 | 14.853 |
| 8192 | 64 | bf16 | triton | 0.612 | 1.824 | 2.437 |
| 8192 | 64 | bf16 | pytorch | 3.680 | 4.337 | 8.014 |
| 8192 | 64 | fp32 | triton | 1.118 | 4.733 | 5.830 |
| 8192 | 64 | fp32 | pytorch | 6.843 | 8.680 | 15.520 |
| 8192 | 128 | bf16 | triton | 1.081 | 3.386 | 4.604 |
| 8192 | 128 | bf16 | pytorch | 3.851 | 4.834 | 8.690 |
| 8192 | 128 | fp32 | triton | 2.317 | 11.309 | 12.261 |
| 8192 | 128 | fp32 | pytorch | 7.520 | 10.506 | 18.031 |
| 16384 | 16 | bf16 | triton | 1.541 | 6.292 | 7.972 |
| 16384 | 16 | bf16 | pytorch | 14.063 | 16.895 | 30.918 |
| 16384 | 16 | fp32 | triton | 3.112 | 8.665 | 11.932 |
| 16384 | 16 | fp32 | pytorch | 26.626 | 31.940 | 58.631 |
| 16384 | 32 | bf16 | triton | 1.859 | 7.709 | 9.658 |
| 16384 | 32 | bf16 | pytorch | 14.074 | 16.949 | 31.044 |
| 16384 | 32 | fp32 | triton | 2.591 | 13.646 | 16.380 |
| 16384 | 32 | fp32 | pytorch | 27.164 | 32.870 | 60.115 |
| 16384 | 64 | bf16 | triton | 2.411 | 7.240 | 10.060 |
| 16384 | 64 | bf16 | pytorch | 14.158 | 17.123 | 31.285 |
| 16384 | 64 | fp32 | triton | 4.573 | 18.781 | 22.959 |
| 16384 | 64 | fp32 | pytorch | 27.654 | 34.233 | 61.807 |
| 16384 | 128 | bf16 | triton | 4.451 | 12.866 | 17.299 |
| 16384 | 128 | bf16 | pytorch | 14.905 | 19.069 | 33.990 |
| 16384 | 128 | fp32 | triton | 9.548 | 39.837 | 49.220 |
| 16384 | 128 | fp32 | pytorch | 30.652 | 41.601 | 72.267 |
| 32768 | 16 | bf16 | triton | 6.395 | 24.694 | 31.319 |
| 32768 | 16 | bf16 | pytorch | 57.691 | 67.344 | 125.091 |
| 32768 | 16 | fp32 | triton | 12.389 | 34.201 | 46.590 |
| 32768 | 16 | fp32 | pytorch | 114.769 | OOM | OOM |
| 32768 | 32 | bf16 | triton | 7.390 | 30.424 | 38.295 |
| 32768 | 32 | bf16 | pytorch | 58.081 | 67.840 | 126.099 |
| 32768 | 32 | fp32 | triton | 10.876 | 54.323 | 66.605 |
| 32768 | 32 | fp32 | pytorch | 116.361 | OOM | OOM |
| 32768 | 64 | bf16 | triton | 10.004 | 29.211 | 39.337 |
| 32768 | 64 | bf16 | pytorch | 58.563 | 68.537 | 127.294 |
| 32768 | 64 | fp32 | triton | 18.686 | 76.889 | 95.325 |
| 32768 | 64 | fp32 | pytorch | 119.687 | 138.638 | 258.746 |
| 32768 | 128 | bf16 | triton | 17.870 | 51.137 | 69.490 |
| 32768 | 128 | bf16 | pytorch | 61.639 | 76.827 | 138.614 |
| 32768 | 128 | fp32 | triton | 39.969 | 166.918 | 207.805 |
| 32768 | 128 | fp32 | pytorch | 131.936 | 168.895 | 300.853 |
| 65536 | 16 | bf16 | triton | 25.500 | 99.601 | 127.347 |
| 65536 | 16 | bf16 | pytorch | OOM | OOM | OOM |
| 65536 | 16 | fp32 | triton | 49.104 | 136.458 | 186.189 |
| 65536 | 16 | fp32 | pytorch | OOM | OOM | OOM |
| 65536 | 32 | bf16 | triton | 29.230 | 122.892 | 152.789 |
| 65536 | 32 | bf16 | pytorch | OOM | OOM | OOM |
| 65536 | 32 | fp32 | triton | 42.932 | 218.113 | 259.303 |
| 65536 | 32 | fp32 | pytorch | OOM | OOM | OOM |
| 65536 | 64 | bf16 | triton | 38.560 | 116.128 | 155.254 |
| 65536 | 64 | bf16 | pytorch | OOM | OOM | OOM |
| 65536 | 64 | fp32 | triton | 73.754 | 302.858 | 377.143 |
| 65536 | 64 | fp32 | pytorch | OOM | OOM | OOM |
| 65536 | 128 | bf16 | triton | 73.844 | 204.228 | 274.853 |
| 65536 | 128 | bf16 | pytorch | OOM | OOM | OOM |
| 65536 | 128 | fp32 | triton | 165.330 | 652.030 | 817.612 |
| 65536 | 128 | fp32 | pytorch | OOM | OOM | OOM |
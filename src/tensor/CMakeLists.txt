# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
# src/tensor/CMakeLists.txt — libqml_tensor (split from src/CMakeLists.txt; the layers: src/CMakeLists.txt)

# The engine's kernel libraries; CUDA runtime only, tested on their own (tests/test_tensor.cpp):
#   qml_tensor    (tensor)    tensor operations of the qml tensor format: quant blocks, norms, RoPE, matmuls, experts
#   qml_attention (attention) causal attention over the KV pool, cuDNN SDPA, encoder attention
#   qml_device    (device)    kernels per GPU generation behind qml_device_ops_t (kinds sm100, sm90)
#   qml_runner    (runner)    decode steps and prefill passes of a model, layer by layer
add_library(qml_tensor_obj OBJECT qml_tensor_gdn.cu qml_tensor_conv.cu qml_tensor_mhc.cu qml_tensor_ple.cu qml_tensor_qkv_post.cu
            qml_tensor_qkv_gemm.cu qml_tensor_gemm.cpp qml_tensor_dequant.cu
            qml_tensor_moe.cu qml_tensor_moe_small.cu qml_tensor_dense.cu
            qml_tensor_matvec.cu qml_tensor_e8fp4.cu qml_tensor_moe_decode.cu qml_tensor_moe_f16.cu
            qml_tensor_moe_mma.cu qml_tensor_repack.cu qml_tensor_rope.cu
            qml_tensor_pass.cu qml_tensor_encoder.cu qml_tensor_sample.cu qml_tensor_wide.cu qml_tensor_idx.cu qml_tensor_ssm.cu
            qml_gpu.cpp qml_gpu_sm89.cpp qml_gpu_sm90.cpp qml_gpu_sm100.cpp)
target_include_directories(qml_tensor_obj PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(qml_tensor_obj PUBLIC qml_common_obj CUDA::cudart CUDA::cublasLt)
set_target_properties(qml_tensor_obj PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
target_compile_options(qml_tensor_obj PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --fmad=true>)
add_library(qml_tensor SHARED)
target_link_libraries(qml_tensor PUBLIC qml_tensor_obj qml_common)

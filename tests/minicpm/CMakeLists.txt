# tests/minicpm: the MiniCPM-V 4.7 text backbone (M1) - prefill plus greedy decode on the GPU against
# tools/ref/minicpm_forward_ref.py, without a drafter. Loads through src/load (the engine's NVFP4 path), drives
# the engine's own products and Gated DeltaNet kernels, with small local kernels for the norms, the dense causal
# attention and the elementwise steps. Run through tools\gpu.ps1. Exit 0 = pass.
add_executable(minicpm_forward_tests minicpm_forward_tests.cpp mc_kernels.cu mc_kernels.h)
target_link_libraries(minicpm_forward_tests PRIVATE fp4_load fp4_kern_prod fp4_kern_gdn fp4_json)
target_compile_options(minicpm_forward_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(minicpm_forward_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

# minicpm_engine_tests: the M2 engine test - ids through fp4::Core compared with the reference expect file
# (top-1 must match, top-10 logprobs within 0.05). Exit 0 = pass. Run directly, not through tools\gpu.ps1.
add_executable(minicpm_engine_tests minicpm_engine_tests.cpp)
target_link_libraries(minicpm_engine_tests PRIVATE fp4_engine)
target_compile_definitions(minicpm_engine_tests PRIVATE FP4_REPO_DIR="${CMAKE_SOURCE_DIR}")

# fp4_engine: the engine - forward pass and decode round for windows of 1..32 rows, one CUDA graph per bucket with PDL
# (core.cpp), the engine's own small kernels incl. the accept (kernels.cu), the host sampler, prompt-lookup drafts
# (lookup.cpp), one request on a slot (generate.cpp), the conversation cache (cache.cpp), several requests at once
# (batch.cpp) and fp4::Engine of src/server/engine_api.h (engine.cpp).
# nibbler-run.exe: the command-line runner.
find_package(CUDAToolkit REQUIRED)
# fp4_engine_mrope: the three-axis positions of images and video and their cache keys (mrope.h), pure host code
add_library(fp4_engine_mrope STATIC mrope.cpp mrope.h)

add_library(fp4_engine STATIC core.cpp kernels.cu score.cu sampler.cpp lookup.cpp policy.cpp generate.cpp cache.cpp batch.cpp engine.cpp
            core.h kernels.h sampler.h cache.h batch.h ngram_ssd.h ngram_ssd.cpp
            lookup.h policy.h generate.h)
target_link_libraries(fp4_engine PUBLIC fp4_engine_mrope fp4_load fp4_kern_prod fp4_kern_hc fp4_kern_gdn fp4_kern_qsa fp4_kern_moe
                      fp4_kern_ple fp4_kern_head fp4_kern_draft fp4_chat)
target_compile_options(fp4_engine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

add_executable(nibbler-run run.cpp)
target_link_libraries(nibbler-run PRIVATE fp4_engine fp4_text)

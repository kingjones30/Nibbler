# The tokenizer component: Qwen4's byte-pair encoding (tiktoken.model ranks, the pre-split pattern, special tokens),
# decoding and a UTF-8 stream for generated tokens. Standard library and Win32 only.
add_library(fp4_text STATIC
    tokenizer.cpp
    bpe.cpp
    utf8.cpp
    tokenizer.h
    split.h
    utf8.h
    hash.h
    unicode_tables.inc
)
target_link_libraries(fp4_text PRIVATE fp4_json)

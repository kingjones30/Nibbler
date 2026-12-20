# The chat component: Qwen4's chat format (a chat request to prompt token ids, segment by segment) and the reader of
# the model's reply (reasoning, answer and tool calls, token by token). Standard library only.
add_library(fp4_chat STATIC
    encoder.cpp
    minicpm.cpp
    parser.cpp
    schema.cpp
    media.cpp
    chat.h
    media.h
    parser.h
    schema.h
    pytext.h
    hash.h
)
target_link_libraries(fp4_chat PUBLIC fp4_json fp4_text)

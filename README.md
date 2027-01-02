# comfyui_davcha_llm
LLM and vision LLM nodes for ComfyUI using llama-cpp-python

Please install llama-cpp-python with cuda enabled.
Can be found here for windows: [https://github.com/JamePeng/llama-cpp-python/releases](https://github.com/JamePeng/llama-cpp-python/releases)

With [comfyui_davcha_text](https://github.com/dchatel/comfyui_davcha_text), Alt+I rewrites the selected text with the GGUF model the workflow used last. This is experimental. It only runs while ComfyUI is idle, and stops when a prompt is queued.

When ComfyUI needs the VRAM, the GGUF model is suspended to pinned RAM (Windows + NVIDIA) and resumed from there with its context intact. This uses as much RAM as the model takes in VRAM. If RAM is short, the model is unloaded and reloaded from disk instead.

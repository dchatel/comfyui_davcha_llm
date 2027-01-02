# comfyui_davcha_llm
LLM and vision LLM nodes for ComfyUI using llama-cpp-python

Please install llama-cpp-python with cuda enabled.
Can be found here for windows: [https://github.com/JamePeng/llama-cpp-python/releases](https://github.com/JamePeng/llama-cpp-python/releases)

When ComfyUI needs the VRAM, the GGUF model is suspended to pinned RAM (Windows + NVIDIA) and resumed from there with its context intact. This uses as much RAM as the model takes in VRAM. If RAM is short, the model is unloaded and reloaded from disk instead.

The LLM nodes take images in `image1`, `image2`, ... and all the images of a batch. To connect a list, use the Spread node of [comfyui_davcha_controlflow](https://github.com/dchatel/comfyui_davcha_controlflow).

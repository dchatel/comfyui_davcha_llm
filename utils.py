import os
import re
import struct
import inspect
import threading
import comfy.model_management
from functools import partial
from rapidfuzz import process, fuzz
from llama_cpp import Llama, llama_chat_format
from llama_cpp.llama_multimodal import GenericMTMDChatHandler
from gguf import GGUFReader

# GGUF value type -> struct format; 8 (string) and 9 (array) are variable length
GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

def gguf_tensor_sizes(path):
    """
    Reads only the GGUF header and returns {tensor_name: n_bytes}.
    Sizes come from the data offsets, so no per-quant-type size table is needed.
    GGUFReader parses every field into numpy arrays, which takes ~15s on a big vocab.
    """
    with open(path, "rb") as f:
        def read(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

        def read_str():
            return f.read(read("Q")).decode("utf-8")

        def skip_value(vtype):
            if vtype == 8:
                f.seek(read("Q"), 1)
            elif vtype == 9:
                item_type, count = read("I"), read("Q")
                if item_type in GGUF_SCALARS:
                    f.seek(struct.calcsize(GGUF_SCALARS[item_type]) * count, 1)
                else:
                    for _ in range(count):
                        skip_value(item_type)
            else:
                f.seek(struct.calcsize(GGUF_SCALARS[vtype]), 1)

        if f.read(4) != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        read("I")  # version
        n_tensors, n_kv = read("Q"), read("Q")

        alignment = 32
        for _ in range(n_kv):
            key = read_str()
            vtype = read("I")
            if key == "general.alignment":
                alignment = read(GGUF_SCALARS[vtype])
            else:
                skip_value(vtype)

        offsets = {}
        for _ in range(n_tensors):
            name = read_str()
            f.seek(8 * read("I") + 4, 1)  # dims + ggml type
            offsets[name] = read("Q")

        data_start = -(-f.tell() // alignment) * alignment
        data_size = os.path.getsize(path) - data_start

    ordered = sorted(offsets.items(), key=lambda x: x[1])
    ends = [o for _, o in ordered[1:]] + [data_size]
    return {name: end - offset for (name, offset), end in zip(ordered, ends)}

def estimate_vram_size(model_file, mmproj_file, n_gpu_layers, n_cpu_moe):
    """
    Bytes of weights llama.cpp puts on the GPU, mirroring its placement rules:
    blocks >= n_layer + 1 - n_gpu_layers are offloaded (the +1 is the output layer),
    token_embd stays on CPU (duplicated on GPU as output when tied),
    and the expert tensors of the first n_cpu_moe blocks stay on CPU.
    KV cache and compute buffers are left to ComfyUI's inference reserve.
    """
    if n_gpu_layers == 0:
        return 0
    sizes = gguf_tensor_sizes(model_file)
    blocks = {name: int(m.group(1)) for name in sizes if (m := re.match(r"blk\.(\d+)\.", name))}
    n_layer = max(blocks.values(), default=-1) + 1
    first_gpu_block = 0 if n_gpu_layers < 0 else n_layer + 1 - n_gpu_layers
    expert_regex = re.compile(r"blk\.\d+" + Llama.LLM_FFN_EXPS_REGEX.decode())

    total = 0
    for name, size in sizes.items():
        if name in blocks:
            on_gpu = blocks[name] >= first_gpu_block and not (blocks[name] < n_cpu_moe and expert_regex.match(name))
        elif name == "token_embd.weight":
            on_gpu = "output.weight" not in sizes
        else:
            on_gpu = True
        if on_gpu:
            total += size

    if mmproj_file:
        total += os.path.getsize(mmproj_file)
    return total

class GGUFChatHandler(GenericMTMDChatHandler):
    """Multimodal handler rendering the chat template stored in the GGUF."""
    DEFAULT_SYSTEM_MESSAGE = None  # added in front of an empty system prompt, which Qwen3.5 templates reject

    def __init__(self, mmproj_path):
        super().__init__(chat_format=None, mmproj_path=mmproj_path, verbose=False)
        always_add_bos(self)

    def _prepare_media_messages(self, messages, *, llama=None):
        messages, media_items = super()._prepare_media_messages(messages, llama=llama)
        # Prompts refer to "Picture N". The add_vision_id option of Qwen templates would also count video frames, and Qwen4 dropped it
        label_images = "<|image_pad|>" in self.chat_format
        # Without labels, Gemma 4 mistakes video frames for the pictures
        label_images = label_images or any(item.get("video_frame") for m in messages if isinstance(m["content"], list) for item in m["content"])
        # Gemma templates only know the "image" type
        rename_images = "image_url" not in self.chat_format
        n_images = 0
        prepared = []
        for message in messages:
            if isinstance(message["content"], list):
                content = []
                for item in message["content"]:
                    if item["type"] == "image_url":
                        if label_images and not item.get("video_frame"):
                            n_images += 1
                            content.append({"type": "text", "text": f"Picture {n_images}: "})
                        if rename_images:
                            item = {"type": "image"}
                    content.append(item)
                message = {**message, "content": content}
            prepared.append(message)
        return prepared, media_items

def get_chat_handler(llm, model_path: str, mmproj_path: str):
    """Uses the chat template of the GGUF, or guesses a llama-cpp-python handler when there is none."""
    if "tokenizer.chat_template" in llm.metadata:
        return GGUFChatHandler(mmproj_path)
    return guess_chat_handler(model_path, mmproj_path)

def guess_chat_handler(model_path: str, mmproj_path: str, threshold: float = 70.0):
        """
        Dynamically extracts multimodal chat handlers and uses RapidFuzz to map 
        the model filename to the handler, respecting **kwargs and inheritance.
        """
        # Extract valid chat handlers based purely on naming convention
        handlers = {}
        for name, cls in inspect.getmembers(llama_chat_format, inspect.isclass):
            if name.endswith("ChatHandler"):
                # Strip "ChatHandler" and lowercase (e.g., "Gemma4ChatHandler" -> "gemma4")
                clean_name = name.replace("ChatHandler", "").lower()
                handlers[clean_name] = cls

        if not handlers:
            raise RuntimeError("No chat handlers found in llama_cpp.llama_chat_format.")

        filename = os.path.basename(model_path).lower()
        
        best_match = None
        
        # Try matching against projector type first
        gguf = GGUFReader(mmproj_path)
        projector_type = gguf.get_field('clip.projector_type')
        if projector_type is not None:
            projector_type = projector_type.contents()
            best_match = process.extractOne(
                query=projector_type,
                choices=list(handlers.keys()),
                scorer=fuzz.partial_ratio
            )
        
        if not best_match or best_match[1] < threshold:
            # Try matching against the filename
            # Normalize the model filename for fuzzy matching
            # E.g., "gemma-4-8b-multimodal-q4_k.gguf" -> "gemma48bmultimodalq4kgguf"
            normalized_filename = re.sub(r'[^a-z0-9]', '', filename)

            # Fuzzy match using RapidFuzz
            best_match = process.extractOne(
                query=normalized_filename,
                choices=list(handlers.keys()),
                scorer=fuzz.partial_ratio
            )

        if not best_match:
            raise ValueError("Could not find any suitable chat handlers.")

        matched_key, score, _ = best_match

        # Enforce confidence threshold
        if score < threshold:
            # Fallback on default Llava
            handler_cls = llama_chat_format.Llava15ChatHandler
        else:
            handler_cls = handlers[matched_key]
            print(f"[Auto-Detect] Filename '{filename}' mapped to '{handler_cls.__name__}' (Fuzzy Score: {score:.1f}%)")
        
        # Safe Instantiation
        # Since classes like Gemma4ChatHandler use **kwargs, we just pass mmproj_path
        # and let Python's native MRO (Method Resolution Order) handle the routing.
        kwargs = {}
        
        # Check if handler_cls supports 'enable_thinking'
        try:
            sig = inspect.signature(handler_cls)
            has_enable_thinking = "enable_thinking" in sig.parameters
        except ValueError:
            # Fallback if signature extraction fails
            has_enable_thinking = False

        if has_enable_thinking:
            kwargs["enable_thinking"] = False

        try:
            handler = handler_cls(mmproj_path=mmproj_path, **kwargs)
        except TypeError as e:
            raise TypeError(
                f"The matched handler '{handler_cls.__name__}' rejected the arguments. "
                f"Is this truly a multimodal model? Details: {e}"
            )
        always_add_bos(handler)
        return handler

def always_add_bos(handler):
    """
    MTMD handlers rebuild the whole prompt from position 0 on every call and compare it to the KV cache,
    but llama_multimodal._mtmd_tokenize only adds BOS when the cache is empty (add_special = llama.n_tokens == 0).
    The second call then starts without BOS, mismatches token 0 and re-evaluates the whole prompt.
    Tokenize as if the cache were empty so BOS is always there.
    """
    original_tokenize = handler._mtmd_tokenize

    def _mtmd_tokenize(llama, *args, **kwargs):
        n_tokens, llama.n_tokens = llama.n_tokens, 0
        try:
            return original_tokenize(llama, *args, **kwargs)
        finally:
            llama.n_tokens = n_tokens

    handler._mtmd_tokenize = _mtmd_tokenize

def strip_via_fuzzy_tags(text: str, llm, threshold: float = 85.0) -> str:
    """
    Finds all native tags and uses RapidFuzz on ALL possible pairs to 
    dynamically locate and strip the reasoning block, regardless of structural tags.
    """
    # 1. Extract all tags
    matches = list(re.finditer(r'<[^>]+>', text))
    verified =[]
    
    # 2. Verify they are single tokens in the model's vocabulary
    for m in matches:
        tag_str = m.group()
        tokens = llm.tokenize(tag_str.encode('utf-8'), special=True)
        if len(tokens) <= 2:
            verified.append(m)
            
    if not verified:
        return text
        
    # 3. Search ALL combinations of tags to find the reasoning pair
    best_score = 0
    best_pair = None
    
    # Compare every tag against every subsequent tag (n^2 complexity, but n is tiny)
    for i in range(len(verified)):
        for j in range(i + 1, len(verified)):
            score = fuzz.ratio(verified[i].group(), verified[j].group())
            if score > best_score:
                best_score = score
                best_pair = (verified[i], verified[j])
                
    # 4. Strip the thought block if a highly similar pair is found
    # 85.0+ safely captures <think>/</think> (93%) while rejecting <|im_start|>/<|im_end|> (77%)
    if best_pair and best_score > threshold:
        open_tag, close_tag = best_pair
        print(f"[Fuzzy Tags] Paired '{open_tag.group()}' and '{close_tag.group()}' (Score: {best_score:.1f}%).")
        
        # Reconstruct the string: Everything BEFORE the open tag + everything AFTER the close tag
        return text[:open_tag.start()] + text[close_tag.end():]

    # 5. Implicit Fallback
    # If the system prompt forced the model into a thought block, it might output
    # text immediately, followed ONLY by the closing tag (e.g. <channel|>).
    first_match = verified[0]
    if len(text[:first_match.start()].strip()) > 0:
        print(f"[Fuzzy Tags] Implicit thought block. Stripping up to '{first_match.group()}'.")
        return text[first_match.end():].strip()

    return text

# Tags closing the reasoning block in the chat templates: Qwen and most others, Gemma 4
REASONING_END_TAGS = ("</think>", "<channel|>", "</thought>")

def set_thinking(llm, enable_thinking):
    """Passes enable_thinking to the chat template. Returns False when the GGUF template is not the one in use."""
    if llm.chat_handler is not None:
        llm.chat_handler.extra_template_arguments["enable_thinking"] = enable_thinking
        return isinstance(llm.chat_handler, GGUFChatHandler)

    if llm.chat_format != "chat_template.default":
        return False
    # create_chat_completion has no way to pass template variables, so register the same formatter with the variable bound
    token_text = lambda token: llm._model.token_get_text(token) if token != -1 else ""
    formatter = llama_chat_format.Jinja2ChatFormatter(
        template=llm.metadata["tokenizer.chat_template"],
        eos_token=token_text(llm.token_eos()),
        bos_token=token_text(llm.token_bos()),
        stop_token_ids=[t for t in (llm.token_eos(), llm._model.token_eot()) if t != -1],
    )
    llm._chat_handlers[llm.chat_format] = llama_chat_format.chat_formatter_to_chat_completion_handler(partial(formatter, enable_thinking=enable_thinking))
    return True

def complete(llm, **kwargs):
    """Returns the text of a chat completion, and stops it when the user cancels the prompt in ComfyUI."""
    # llama-cpp-python only clears these after reading the images, where a leftover abort makes the next request fail
    llm._native_abort_flag.value = False
    llm._abort_event.clear()
    done = threading.Event()

    def watch():
        # Keep aborting until the completion returns: it clears the abort once the images are read
        while not done.wait(0.05):
            if comfy.model_management.processing_interrupted():
                llm.abort()

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        return llm.create_chat_completion(**kwargs)["choices"][0]["message"]["content"]
    finally:
        done.set()
        watcher.join()
        # Replaces the error raised when reading an image is aborted
        comfy.model_management.throw_exception_if_processing_interrupted()

def chat(llm, messages, enable_thinking, response_format=None, **kwargs):
    """Runs a chat completion and returns the answer without its reasoning."""
    # A grammar constrains the output from its first token, which leaves no room for reasoning
    if not set_thinking(llm, enable_thinking and response_format is None):
        return strip_via_fuzzy_tags(complete(llm, messages=messages, response_format=response_format, **kwargs), llm)

    # Qwen4 closes its reasoning with a special token, which llama-cpp-python hides by default
    llm.detokenize = partial(llm.detokenize, special=True)
    try:
        text = complete(llm, messages=messages, response_format=response_format, **kwargs)
    finally:
        del llm.detokenize
    for tag in REASONING_END_TAGS:
        if tag in llm.metadata["tokenizer.chat_template"] and tag in text:
            return text.rpartition(tag)[2].strip()
    return text

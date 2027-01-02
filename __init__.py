from comfy_api.latest import io, ComfyExtension
from .nodes import *
from . import rewrite # adds its route

class DavchaLLMExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            DavchaLLMLoader,
            DavchaLLM,
            DavchaPromptEnricher,
            DavchaTextGeneratePromptEnricher,
        ]
        
async def comfy_entrypoint() -> DavchaLLMExtension:
    return DavchaLLMExtension()
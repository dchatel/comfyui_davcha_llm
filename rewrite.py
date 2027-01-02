"""
Rewrites a part of a text with the LLM the workflow used last, for the editor of comfyui_davcha_text.

It runs on the thread that executes the prompts, when that thread looks for a prompt and finds none. So it never shares
the GPU with a workflow, and it stops as soon as a prompt is queued.
"""
import asyncio
import json
import logging
import random
import threading
from aiohttp import web
import json_repair
from server import PromptServer
from .nodes import LlamaPatcher
from .utils import set_thinking

MAX_COUNT = 10
MAX_TOKENS = 4096

SYSTEM = """You edit prompts written for image and video generation models.
You receive a text in which one part is between <edit> and </edit>, and an instruction for that part.
Answer with a JSON array of {count} replacements for that part, clearly different from each other.
- A replacement takes the place of the part: it must read well with the text before and after it, without repeating them.
- Keep the language of the part and its form: sentences stay sentences, comma-separated tags stay comma-separated tags.
- Keep references such as <Picture 1> or <image1> exactly as they are.
- Keep the facts of the part, such as colors, numbers and who does what, unless the instruction changes them.
- Follow the instruction, and don't contradict the rest of the text."""

class RewriteJob:
    def __init__(self, llm, before, selection, after, instruction, count):
        self.llm = llm
        self.count = max(1, min(count, MAX_COUNT))
        self.messages = [
            {"role": "system", "content": SYSTEM.format(count=self.count)},
            {"role": "user", "content": f"{before}<edit>{selection}</edit>{after}\n\n---\nPart to replace: {selection}\nInstruction: {instruction}"},
        ]
        self.loop = asyncio.get_running_loop()
        self.events = asyncio.Queue()
        self.cancelled = threading.Event()

    def send(self, **event):
        self.loop.call_soon_threadsafe(self.events.put_nowait, event)

    def run(self, prompt_waiting):
        """Sends the texts while they are written, and returns the last event."""
        stopped = lambda: self.cancelled.is_set() or prompt_waiting()
        interrupted = {"error": "Stopped, ComfyUI needs the GPU"}
        if stopped():
            return interrupted
        with self.llm.loaded() as llm:
            # An aborted completion leaves these set
            llm._native_abort_flag.value = False
            llm._abort_event.clear()
            set_thinking(llm, False)
            chunks = llm.create_chat_completion(
                messages=self.messages,
                response_format={"type": "json_object", "schema": {"type": "array", "items": {"type": "string"}, "minItems": self.count, "maxItems": self.count}},
                stream=True,
                seed=random.getrandbits(31),
                max_tokens=MAX_TOKENS,
                temperature=0.9,
                top_p=0.95,
                top_k=40,
                repeat_penalty=1.0,
            )
            answer = ""
            try:
                for chunk in chunks:
                    if stopped():
                        return interrupted
                    content = chunk["choices"][0]["delta"].get("content")
                    if content:
                        answer += content
                        self.send(texts=self.texts(answer), writing=True)
            finally:
                chunks.close()
        try:
            return {"texts": json.loads(answer), "writing": False}
        except json.JSONDecodeError:
            return {"error": "The LLM didn't finish its answer"}

    @staticmethod
    def texts(answer):
        texts = json_repair.loads(answer)
        return [text for text in texts if isinstance(text, str)] if isinstance(texts, list) else []

class Rewriter:
    def __init__(self, queue):
        self.queue = queue
        self.job = None
        self.get_prompt = queue.get
        queue.get = self.get

    def prompt_waiting(self):
        return bool(self.queue.queue or self.queue.flags)

    def submit(self, job):
        """Returns False when ComfyUI is busy."""
        with self.queue.mutex:
            if self.job or self.queue.currently_running or self.prompt_waiting():
                return False
            self.job = job
        self.queue.on_change() # wakes the thread up
        return True

    def get(self, timeout=None):
        """Takes the place of the method the thread calls to get the next prompt."""
        job = self.job
        if job is not None:
            try:
                event = job.run(self.prompt_waiting)
            except Exception as e:
                logging.exception("[DavchaLLM] Rewrite failed")
                event = {"error": str(e)}
            self.job = None
            job.send(**event, done=True)
        return self.get_prompt(timeout)

rewriter = Rewriter(PromptServer.instance.prompt_queue)

@PromptServer.instance.routes.post("/davcha_llm/rewrite")
async def rewrite(request):
    data = await request.json()
    llm = LlamaPatcher.last_used and LlamaPatcher.last_used()
    if llm is None:
        return web.json_response({"error": "Run a workflow with a Davcha LLM first: its model is used"}, status=409)
    job = RewriteJob(llm, data["before"], data["selection"], data["after"], data["instruction"], data["count"])
    if not rewriter.submit(job):
        return web.json_response({"error": "ComfyUI is busy"}, status=409)

    response = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
    try:
        await response.prepare(request)
        event = {}
        while not event.get("done"):
            try:
                event = await asyncio.wait_for(job.events.get(), 0.2)
            except asyncio.TimeoutError:
                # Nothing to write yet, which is what would tell that the page is gone
                if request.transport is None:
                    break
                continue
            await response.write(json.dumps(event).encode() + b"\n")
    except ConnectionResetError:
        pass
    finally:
        job.cancelled.set()
    return response

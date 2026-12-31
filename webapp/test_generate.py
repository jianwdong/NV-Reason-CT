"""An answer that runs out of tokens must say so, and one that ends by itself must not.

Run with:  python -m pytest webapp
"""

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
# Without the main folder: transformers would take its accelerate/ (training settings) for the package.
sys.path[:] = [str(HERE)] + [p for p in sys.path if Path(p or ".").resolve() != HERE.parent]
from transformers import BatchFeature, LlamaConfig, LlamaForCausalLM  # noqa: E402

from server import model_stream  # noqa: E402


class Processor:
    """Just enough of the real processor: a fixed question, and token numbers as text."""

    tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(f"{int(i)} " for i in ids))

    def apply_chat_template(self, messages, **_):
        return "question"

    def __call__(self, **_):
        return BatchFeature({"input_ids": torch.tensor([[1, 5, 9]])})


def tiny_engine():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=50, hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,
        bos_token_id=None, eos_token_id=None, pad_token_id=0,
    )
    return SimpleNamespace(
        processor=Processor(), model=LlamaForCausalLM(config).eval(), device="cpu",
        gpu_lock=threading.Lock(), busy=False,
    )


def ask(engine, limit, stop=None):
    """The written tokens, and why the answer was cut short, if it was."""
    items = list(model_stream(engine, "scan.nii", [], "Findings?", False, limit, stop or threading.Event()))
    reasons = [i["reason"] for i in items if isinstance(i, dict) and i["type"] == "cut_short"]
    assert not engine.gpu_lock.locked() and not engine.busy
    return "".join(i for i in items if isinstance(i, str)).split(), reasons


def test_an_answer_that_runs_out_of_tokens_says_so():
    words, reasons = ask(tiny_engine(), 5)
    assert len(words) == 5
    assert reasons == ["limit"]


def test_an_answer_that_ends_by_itself_does_not():
    engine = tiny_engine()
    first = int(ask(engine, 1)[0][0])
    for ends in (first, [49, first]):  # the model may name one end token or several
        engine.model.generation_config.eos_token_id = ends
        assert ask(engine, 5)[1] == []
        assert ask(engine, 1)[1] == []  # ended exactly on the last token allowed


def test_a_stopped_answer_does_not():
    engine, stop = tiny_engine(), threading.Event()
    events = model_stream(engine, "scan.nii", [], "Findings?", False, 400, stop)
    next(events)
    stop.set()
    assert not [e for e in events if isinstance(e, dict) and e["type"] == "cut_short"]

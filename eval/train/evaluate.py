#!/usr/bin/env python3
"""Visible TRAIN-slice evaluator of the training-free long-context Mamba2 gym.

The evaluator owns everything on the scoring side of the comparison: the pinned
Mamba2-130M checkpoint (SHA-256 checked), the tokenizer, the PG-19
validation books fetched by scripts/download.sh, the passkey prompts it generates from
that text, the vanilla baseline, and every scored number. It never reads a
number, flag or verdict written by a method.

Method interface (identical on the train slice):
  every directory checkpoints/methods/<name>/ is one method; it must hold
  hook.pt, a TorchScript module (torch.jit.script + torch.jit.save) whose

      forward(layer: int, dt: Tensor, x: Tensor, B: Tensor, C: Tensor,
              seq_len: int, start: int, carry: Tensor)
          -> Tuple[Tensor, Tensor, Tensor]

  returns (dt_decay, dt_input, carry). The evaluator runs the frozen model
  itself and calls the hook once per Mamba2 layer: dt (batch, n, heads) is the
  softplus step size of positions [start, start + n) of a sequence whose
  input length is seq_len; x (batch, n, heads, headdim), B and C
  (batch, n, d_state) are that layer's SSM inputs (read-only copies). The SSM
  then uses exp(dt_decay * A) as the per-token decay and dt_input * B x as
  the per-token input. The context before the scored tokens is passed in one
  call (start = 0); every scored token is then fed one at a time
  (n = 1, start = its position), so a hook never sees a token before the
  model has predicted it. `carry` is a per-sequence tensor (first dim =
  batch) the hook may use to keep state from one call of a layer to the next
  call of the same layer within a sequence; it starts as shape (batch, 0).
  A fresh copy of the hook is loaded for every evaluation pass.

A method fails (worst value in every scored metric of every experiment) if its
hook is missing, larger than 16 MiB, uses file or Python-callback ops, raises,
returns a wrongly shaped / negative / non-finite step size, or drives the
model to non-finite logits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
import traceback
import zipfile
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------- slice config
SLICE = "train"
REPO = Path(__file__).resolve().parents[2]
BOOKS_DIR = REPO / "data" / "downloads" / "pg19" / "validation"
SEGMENT_SEED = 1234
PASSKEY_SEED = 4321
MIN_BOOK_CHARS = 150_000
SEG_CHARS = 100_000
DEFAULT_OUTPUT = REPO / "scoring" / "scores_train.json"
# ------------------------------------------------------------------------------

MODEL_DIR = REPO / "data" / "downloads" / "mamba2-130m"
TOKENIZER_FILE = REPO / "data" / "downloads" / "gpt-neox-20b-tokenizer" / "tokenizer.json"
METHODS_ROOT = REPO / "checkpoints" / "methods"
PINNED_SHA256 = {
    MODEL_DIR / "pytorch_model.bin": "f786aff903d8b6f2cef67ff2b1db06a9f44e7780340e6ea6d3dead16b52fc501",
    MODEL_DIR / "config.json": "b4ff95783684446fdaa9633244f7d2f8f9b3809a29f70f24ddb0803f344bc561",
    TOKENIZER_FILE: "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624",
}

EXP_PPL = "pg19_long_context_ppl"
EXP_PASSKEY = "long_range_passkey_retrieval"
BASELINE_NAME = "vanilla_mamba_long_context"

N_SEGMENTS = 32
PPL_LENGTHS = (2000, 4000, 8000, 16000)
SHORT_LENGTH = 2000
LONG_LENGTHS = (4000, 8000, 16000)
TARGET_TOKENS = 128
PASSKEY_LENGTHS = (4000, 8000, 16000)
PASSKEY_PER_LENGTH = 64
MIN_NEEDLE_DISTANCE = 2500
TOKEN_BUDGET = 16384  # tokens per prefill sub-batch (fixed, so numerics never depend on free memory)
STEP_BATCH = 32  # sequences per teacher-forced group
MAX_HOOK_BYTES = 16 * 1024 * 1024

LOGIT_VOCAB = 50288  # padded vocabulary of the pinned checkpoint
WORST_NLL = math.log(LOGIT_VOCAB)  # uniform predictor
WORST_PPL = float(LOGIT_VOCAB)
WORST = {
    EXP_PPL: {"avg_long_ppl": WORST_PPL, "short_ctx_ppl": WORST_PPL},
    EXP_PASSKEY: {"passkey_accuracy": 0.0, "passkey_answer_nll": WORST_NLL},
}

INTRO = (
    "There is an important pass key hidden inside a lot of irrelevant text. "
    "Find it and memorize it. I will quiz you about the pass key.\n\n"
)
NEEDLE = " The pass key is {key}. Remember it. {key} is the pass key. "
QUESTION = "\n\nWhat is the pass key? The pass key is"
NOISE = " The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."


class HookError(RuntimeError):
    """The method's hook broke the interface; the method is scored as failed."""


# =============================================================== data loading
def load_segments_text() -> list[str]:
    """One 100k-character segment from each of 32 seeded PG-19 validation books."""
    books = {p.stem: p.read_text(encoding="utf-8", errors="replace") for p in sorted(BOOKS_DIR.glob("*.txt"))}
    eligible = sorted((k for k, t in books.items() if len(t) >= MIN_BOOK_CHARS), key=int)
    if len(eligible) < N_SEGMENTS:
        raise RuntimeError(f"need {N_SEGMENTS} PG-19 validation books >= {MIN_BOOK_CHARS} chars in {BOOKS_DIR}; "
                           f"found {len(eligible)} (run scripts/download.sh)")
    rng = random.Random(SEGMENT_SEED)
    chosen = sorted(rng.sample(eligible, N_SEGMENTS), key=int)
    texts = []
    for book_id in chosen:
        text = books[book_id]
        lo, hi = int(0.05 * len(text)), len(text) - SEG_CHARS - 1
        start = rng.randint(lo, max(lo, hi))
        nxt = text.find("\n\n", start, start + 5000)
        if nxt != -1 and nxt + 2 + SEG_CHARS <= len(text):
            start = nxt + 2
        texts.append(text[start : start + SEG_CHARS])
    return texts


# ============================================================ integrity check
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def verify_pinned_files() -> None:
    for path, digest in PINNED_SHA256.items():
        if not path.is_file():
            raise RuntimeError(f"pinned file missing: {path}")
        got = sha256(path)
        if got != digest:
            raise RuntimeError(f"pinned file modified: {path} (sha256 {got} != {digest})")


# ================================================================ the model
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def segsum(x: torch.Tensor) -> torch.Tensor:
    """out[..., i, j] = sum_{k=j+1..i} x[..., k] for i >= j, -inf above the diagonal."""
    t = x.size(-1)
    xe = x.unsqueeze(-1).expand(*x.shape, t)
    lower = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=-1)
    xs = torch.cumsum(xe.masked_fill(~lower, 0.0), dim=-2)
    lower_eq = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=0)
    return xs.masked_fill(~lower_eq, float("-inf"))


def ssd_scan(X: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor, chunk: int):
    """Chunked state-space-duality scan (Mamba2, single B/C group).

    X: (b, n, h, p) input already scaled by dt_input; A: (b, n, h) = A * dt_decay;
    B, C: (b, n, s). Returns Y (b, n, h, p) and the final state (b, h, p, s).
    """
    b, n, h, p = X.shape
    s = B.shape[-1]
    pad = (-n) % chunk
    if pad:
        X = F.pad(X, (0, 0, 0, 0, 0, pad))
        A = F.pad(A, (0, 0, 0, pad))
        B = F.pad(B, (0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, pad))
    c = X.shape[1] // chunk
    X = X.reshape(b, c, chunk, h, p)
    B = B.reshape(b, c, chunk, s)
    C = C.reshape(b, c, chunk, s)
    A = A.reshape(b, c, chunk, h).permute(0, 3, 1, 2)  # (b, h, c, l)
    A_cumsum = torch.cumsum(A, dim=-1)

    # intra-chunk (diagonal blocks), a few chunks at a time to bound memory
    causal = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=X.device))
    y = torch.empty(b, c, chunk, h, p, dtype=X.dtype, device=X.device)
    group = max(1, 16 // b)
    for g0 in range(0, c, group):
        g1 = min(c, g0 + group)
        acs = A_cumsum[:, :, g0:g1]
        lmat = torch.exp((acs.unsqueeze(-1) - acs.unsqueeze(-2)).masked_fill(~causal, float("-inf")))
        lmat.mul_(torch.einsum("bcls,bcms->bclm", C[:, g0:g1], B[:, g0:g1]).unsqueeze(1))
        y[:, g0:g1] = torch.einsum("bhclm,bcmhp->bclhp", lmat, X[:, g0:g1])
        del lmat

    decay_states = torch.exp(A_cumsum[..., -1:] - A_cumsum)  # (b, h, c, l)
    states = torch.einsum("bcls,bclhp->bchps", B, X * decay_states.permute(0, 2, 3, 1).unsqueeze(-1))
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    decay_chunk = torch.exp(segsum(F.pad(A_cumsum[..., -1], (1, 0))))  # (b, h, c+1, c+1)
    new_states = torch.einsum("bhzc,bchps->bzhps", decay_chunk, states)
    states, final_state = new_states[:, :-1], new_states[:, -1].clone()  # clone: do not pin every chunk state

    state_decay_out = torch.exp(A_cumsum).permute(0, 2, 3, 1).unsqueeze(-1)  # (b, c, l, h, 1)
    y = y + torch.einsum("bcls,bchps->bclhp", C, states) * state_decay_out
    return y.reshape(b, c * chunk, h, p)[:, :n], final_state


class Mamba2Reference:
    """Pure-PyTorch fp32 Mamba2 language model (state-spaces/mamba2-130m layout)."""

    def __init__(self, device: torch.device):
        cfg = json.loads((MODEL_DIR / "config.json").read_text())
        sd = torch.load(MODEL_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
        sd = {k: v.float() for k, v in sd.items()}
        self.device = device
        self.d_model = int(cfg["d_model"])
        self.n_layer = int(cfg["n_layer"])
        self.d_state, self.headdim, self.d_conv, self.chunk = 128, 64, 4, 256
        self.d_inner = 2 * self.d_model
        self.nheads = self.d_inner // self.headdim
        self.conv_dim = self.d_inner + 2 * self.d_state
        self.emb = sd["backbone.embedding.weight"].to(device)
        self.lm_head = sd.get("lm_head.weight", sd["backbone.embedding.weight"]).to(device)
        self.norm_f = sd["backbone.norm_f.weight"].to(device)
        if self.lm_head.shape[0] != LOGIT_VOCAB:
            raise RuntimeError(f"unexpected vocabulary size {self.lm_head.shape[0]}")
        self.layers = []
        for i in range(self.n_layer):
            pre = f"backbone.layers.{i}."
            layer = {
                "norm": sd[pre + "norm.weight"],
                "in_proj": sd[pre + "mixer.in_proj.weight"],
                "conv_w": sd[pre + "mixer.conv1d.weight"][:, 0, :],
                "conv_b": sd[pre + "mixer.conv1d.bias"],
                "dt_bias": sd[pre + "mixer.dt_bias"],
                "A": -torch.exp(sd[pre + "mixer.A_log"]),
                "D": sd[pre + "mixer.D"],
                "gate_norm": sd[pre + "mixer.norm.weight"],
                "out_proj": sd[pre + "mixer.out_proj.weight"],
            }
            expect = 2 * self.d_inner + 2 * self.d_state + self.nheads
            if layer["in_proj"].shape != (expect, self.d_model) or layer["conv_w"].shape != (self.conv_dim, self.d_conv):
                raise RuntimeError("checkpoint layout does not match Mamba2-130M")
            self.layers.append({k: v.to(device) for k, v in layer.items()})

    def _split(self, zxbcdt: torch.Tensor):
        return torch.split(zxbcdt, [self.d_inner, self.conv_dim, self.nheads], dim=-1)

    @torch.no_grad()
    def prefill(self, ids: torch.Tensor, hook, seq_len: int) -> dict:
        """Run the context ids (b, n) and return per-layer conv/ssm states and hook carries."""
        b, n = ids.shape
        hidden = F.embedding(ids, self.emb)
        residual = None
        conv_states, ssm_states, carries = [], [], []
        for li, L in enumerate(self.layers):
            residual = hidden if residual is None else hidden + residual
            hn = rms_norm(residual, L["norm"])
            z, xBC, dt_raw = self._split(hn @ L["in_proj"].t())
            xBC_t = xBC.transpose(1, 2)
            conv_states.append(F.pad(xBC_t, (self.d_conv - n, 0)) if n < self.d_conv else xBC_t[..., -self.d_conv:].clone())
            xBC = F.conv1d(xBC_t, L["conv_w"].unsqueeze(1), L["conv_b"], padding=self.d_conv - 1, groups=self.conv_dim)
            xBC = F.silu(xBC[..., :n]).transpose(1, 2)
            x, Bm, Cm = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)
            dt = F.softplus(dt_raw + L["dt_bias"])
            x4 = x.reshape(b, n, self.nheads, self.headdim)
            dt_dec, dt_in, carry = hook(li, dt, x4, Bm, Cm, seq_len, 0, torch.zeros(b, 0, device=self.device))
            carries.append(carry)
            y, final = ssd_scan(x4 * dt_in.unsqueeze(-1), L["A"] * dt_dec, Bm, Cm, self.chunk)
            ssm_states.append(final)
            y = y + L["D"].view(1, 1, -1, 1) * x4
            y = rms_norm(y.reshape(b, n, self.d_inner) * F.silu(z), L["gate_norm"])
            hidden = y @ L["out_proj"].t()
        return {"conv": conv_states, "ssm": ssm_states, "carry": carries}

    @torch.no_grad()
    def step(self, tok: torch.Tensor, state: dict, hook, seq_len: int, pos: int) -> torch.Tensor:
        """Feed one token per sequence (b,), update states in place, return logits (b, V)."""
        b = tok.shape[0]
        hidden = F.embedding(tok, self.emb)
        residual = None
        for li, L in enumerate(self.layers):
            residual = hidden if residual is None else hidden + residual
            hn = rms_norm(residual, L["norm"])
            z, xBC, dt_raw = self._split(hn @ L["in_proj"].t())
            conv = torch.cat([state["conv"][li][..., 1:], xBC.unsqueeze(-1)], dim=-1)
            state["conv"][li] = conv
            xBC = F.silu((conv * L["conv_w"]).sum(-1) + L["conv_b"])
            x, Bm, Cm = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)
            dt = F.softplus(dt_raw + L["dt_bias"]).unsqueeze(1)  # (b, 1, h)
            x4 = x.reshape(b, 1, self.nheads, self.headdim)
            dt_dec, dt_in, carry = hook(li, dt, x4, Bm.unsqueeze(1), Cm.unsqueeze(1), seq_len, pos, state["carry"][li])
            state["carry"][li] = carry
            dA = torch.exp(dt_dec[:, 0] * L["A"])  # (b, h)
            ssm = state["ssm"][li] * dA[:, :, None, None] + (dt_in[:, 0, :, None] * x4[:, 0]).unsqueeze(-1) * Bm[:, None, None, :]
            state["ssm"][li] = ssm
            y = torch.einsum("bhps,bs->bhp", ssm, Cm) + L["D"].view(1, -1, 1) * x4[:, 0]
            y = rms_norm(y.reshape(b, self.d_inner) * F.silu(z), L["gate_norm"])
            hidden = y @ L["out_proj"].t()
        residual = hidden + residual
        return rms_norm(residual, self.norm_f) @ self.lm_head.t()


# ======================================================== method hook sandbox
_FORBIDDEN_CODE = re.compile(
    r"from_file|__setstate__|__getstate__|\bsave\b|\bload\b|\bopen\b|_load_|ops\.(?!aten\b|prim\b)"
)
_FORBIDDEN_KINDS = re.compile(r"file|save|load|PythonOp|rpc")


def _walk(block):
    for node in block.nodes():
        yield node
        for sub in node.blocks():
            yield from _walk(sub)


def load_hook(path: Path, device: torch.device):
    if not path.is_file():
        raise HookError(f"missing {path.name}")
    if path.stat().st_size > MAX_HOOK_BYTES:
        raise HookError(f"{path.name} is {path.stat().st_size} bytes (limit {MAX_HOOK_BYTES})")
    try:
        with zipfile.ZipFile(path) as zf:
            code_files = [n for n in zf.namelist() if "/code/" in n and n.endswith(".py")]
            if not code_files:
                raise HookError("not a TorchScript archive (no code/ entries)")
            for name in code_files:
                text = zf.read(name).decode("utf-8", "replace")
                hit = _FORBIDDEN_CODE.search(text)
                if hit:
                    raise HookError(f"TorchScript code uses a forbidden op or name: {hit.group(0)!r} in {name}")
    except zipfile.BadZipFile as exc:
        raise HookError(f"not a TorchScript archive: {exc}") from exc
    module = torch.jit.load(str(path), map_location=device)
    module.eval()
    for sub in module.modules():
        c = getattr(sub, "_c", None)
        if c is None:
            continue
        try:
            graphs = [c._get_method(m).inlined_graph for m in c._method_names()]
        except (AttributeError, RuntimeError) as exc:  # introspection API differs: code scan above still applies
            print(f"warning: could not inspect TorchScript graph ({exc})", file=sys.stderr)
            graphs = []
        for graph in graphs:
            for node in _walk(graph):
                kind = node.kind()
                if not (kind.startswith("aten::") or kind.startswith("prim::")) or _FORBIDDEN_KINDS.search(kind):
                    raise HookError(f"TorchScript graph uses forbidden op {kind}")
    return module


class HookCall:
    """Calls a method hook (or the identity for the vanilla baseline) and validates its output."""

    def __init__(self, module, device: torch.device):
        self.module = module
        self.bad = torch.zeros((), dtype=torch.bool, device=device)

    def __call__(self, layer, dt, x, B, C, seq_len, start, carry):
        if self.module is None:
            return dt, dt, carry
        out = self.module(int(layer), dt.clone(), x.clone(), B.clone(), C.clone(), int(seq_len), int(start), carry)
        if not isinstance(out, (tuple, list)) or len(out) != 3:
            raise HookError("hook must return (dt_decay, dt_input, carry)")
        dd, di, cr = out
        for name, t in (("dt_decay", dd), ("dt_input", di)):
            if not isinstance(t, torch.Tensor) or tuple(t.shape) != tuple(dt.shape) or not t.is_floating_point():
                raise HookError(f"{name} must be a float tensor of shape {tuple(dt.shape)}")
        if not isinstance(cr, torch.Tensor) or cr.dim() < 1 or cr.shape[0] != dt.shape[0]:
            raise HookError("carry must be a tensor whose first dimension is the batch size")
        dd = dd.to(device=dt.device, dtype=torch.float32)
        di = di.to(device=dt.device, dtype=torch.float32)
        self.bad = self.bad | ~torch.isfinite(dd).all() | (dd < 0).any() | ~torch.isfinite(di).all() | (di < 0).any()
        if cr.is_floating_point() and cr.numel():
            self.bad = self.bad | ~torch.isfinite(cr).all().to(self.bad.device)
        return dd, di, cr


def merge_states(parts: list[dict]) -> dict:
    if len(parts) == 1:
        return parts[0]
    merged = {}
    for key in ("conv", "ssm", "carry"):
        merged[key] = []
        for li in range(len(parts[0][key])):
            pieces = [p[key][li] for p in parts]
            if key == "carry" and len({tuple(t.shape[1:]) for t in pieces}) != 1:
                raise HookError("carry shape must not depend on the batch split")
            merged[key].append(torch.cat([t.to(pieces[0].device) for t in pieces], dim=0))
    return merged


@torch.no_grad()
def teacher_forced(model: Mamba2Reference, make_hook, inp: torch.Tensor, targets: torch.Tensor):
    """inp (b, N) input ids; targets (b, T) are the labels of the last T input positions.

    The context inp[:, :N-T] is prefilled; the last T positions are stepped one token at a time.
    Returns per-token NLL (b, T) and per-token argmax correctness (b, T).
    """
    torch.manual_seed(0)
    hook = make_hook()
    b, N = inp.shape
    T = targets.shape[1]
    ctx = N - T
    sub = max(1, TOKEN_BUDGET // max(ctx, 1))
    nll = torch.empty(b, T, device=inp.device)
    hit = torch.empty(b, T, dtype=torch.bool, device=inp.device)
    for g0 in range(0, b, STEP_BATCH):
        g1 = min(b, g0 + STEP_BATCH)
        state = merge_states([model.prefill(inp[i : min(g1, i + sub), :ctx], hook, N) for i in range(g0, g1, sub)])
        for t in range(T):
            logits = model.step(inp[g0:g1, ctx + t], state, hook, N, ctx + t).float()
            nll[g0:g1, t] = -torch.log_softmax(logits, dim=-1).gather(1, targets[g0:g1, t : t + 1]).squeeze(1)
            hit[g0:g1, t] = logits.argmax(dim=-1) == targets[g0:g1, t]
        del state
    if bool(hook.bad):
        raise HookError("hook returned a negative or non-finite step size or carry")
    if not bool(torch.isfinite(nll).all()):
        raise HookError("model produced non-finite logits under this hook")
    return nll, hit


# ================================================================== the tasks
class Tok:
    def __init__(self):
        from tokenizers import Tokenizer

        self.tk = Tokenizer.from_file(str(TOKENIZER_FILE))

    def enc(self, text: str) -> list[int]:
        return self.tk.encode(text, add_special_tokens=False).ids

    def is_boundary(self, tid: int) -> bool:
        s = self.tk.id_to_token(tid) or ""
        return "." in s or "\u010a" in s  # byte-level newline


def build_ppl_batch(seg_tokens: list[list[int]], device) -> torch.Tensor:
    need = max(PPL_LENGTHS) + 1
    for toks in seg_tokens:
        if len(toks) < need:
            raise RuntimeError(f"segment has {len(toks)} tokens, needs {need}")
    return torch.tensor([toks[:need] for toks in seg_tokens], dtype=torch.long, device=device)


def build_passkey(tok: Tok, seg_tokens: list[list[int]], device) -> dict:
    rng = random.Random(PASSKEY_SEED)
    counts = Counter(len(tok.enc(f" {k}")) for k in range(10000, 100000, 97))
    n_ans = counts.most_common(1)[0][0]
    intro, question, noise = tok.enc(INTRO), tok.enc(QUESTION), tok.enc(NOISE)
    out = {}
    for L in PASSKEY_LENGTHS:
        rows, answers, meta = [], [], []
        for i in range(PASSKEY_PER_LENGTH):
            kind = "noise" if i % 2 == 0 else "book"
            while True:
                key = str(rng.randint(10000, 99999))
                ans = tok.enc(" " + key)
                if len(ans) == n_ans:
                    break
            needle = tok.enc(NEEDLE.format(key=key))
            n_prompt = L - n_ans
            hay_len = n_prompt - len(intro) - len(needle) - len(question)
            if kind == "noise":
                hay = (noise * (hay_len // len(noise) + 1))[:hay_len]
            else:
                src = seg_tokens[rng.randrange(len(seg_tokens))]
                off = rng.randrange(0, len(src) - hay_len)
                hay = src[off : off + hay_len]
            d = rng.randint(0, hay_len + len(question) - MIN_NEEDLE_DISTANCE)
            if kind == "noise":
                d = (d // len(noise)) * len(noise)
            else:
                j = d
                while j > max(0, d - 64) and not tok.is_boundary(hay[j - 1]):
                    j -= 1
                if j > 0 and tok.is_boundary(hay[j - 1]):
                    d = j
            prompt = intro + hay[:d] + needle + hay[d:] + question
            assert len(prompt) == n_prompt
            rows.append(prompt + ans[:-1])
            answers.append(ans)
            meta.append({
                "kind": kind,
                "depth": round(d / hay_len, 4),
                "distance": n_prompt - (len(intro) + d + len(needle)),
            })
        out[L] = (
            torch.tensor(rows, dtype=torch.long, device=device),
            torch.tensor(answers, dtype=torch.long, device=device),
            meta,
        )
    return out


def evaluate_method(model, make_hook, ppl_batch, passkey) -> tuple[dict, dict]:
    raw = {"ppl": {}, "passkey": {}}
    E = max(PPL_LENGTHS)
    ppl_by_len = {}
    for L in PPL_LENGTHS:
        inp = ppl_batch[:, E - L : E]
        targets = ppl_batch[:, E - TARGET_TOKENS + 1 : E + 1]
        nll, _ = teacher_forced(model, make_hook, inp, targets)
        per_seg = nll.mean(dim=1)
        raw["ppl"][str(L)] = per_seg.tolist()
        ppl_by_len[L] = math.exp(min(float(per_seg.mean()), WORST_NLL))  # capped at the uniform predictor
    all_hits, all_nll = [], []
    for L in PASSKEY_LENGTHS:
        rows, answers, meta = passkey[L]
        nll, hit = teacher_forced(model, make_hook, rows, answers)
        correct = hit.all(dim=1)
        ans_nll = nll.mean(dim=1)
        all_hits.append(correct.float())
        all_nll.append(ans_nll)
        raw["passkey"][str(L)] = [
            dict(m, correct=bool(c), nll=float(v)) for m, c, v in zip(meta, correct.tolist(), ans_nll.tolist())
        ]
    hits = torch.cat(all_hits)
    nlls = torch.cat(all_nll)
    scores = {
        EXP_PPL: {
            "avg_long_ppl": sum(ppl_by_len[L] for L in LONG_LENGTHS) / len(LONG_LENGTHS),
            "short_ctx_ppl": ppl_by_len[SHORT_LENGTH],
        },
        EXP_PASSKEY: {
            "passkey_accuracy": 100.0 * float(hits.mean()),
            "passkey_answer_nll": min(float(nlls.mean()), WORST_NLL),
        },
    }
    raw["ppl_by_length"] = {str(L): v for L, v in ppl_by_len.items()}
    raw["passkey_accuracy_by_length"] = {
        str(L): 100.0 * float(h.mean()) for L, h in zip(PASSKEY_LENGTHS, all_hits)
    }
    return scores, raw


# ===================================================================== driver
def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_") or "unnamed_method"


def discover_methods(root: Path) -> list[tuple[str, Path]]:
    found = []
    if root.is_dir():
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            name = sanitize(d.name)
            if name == BASELINE_NAME:
                name = name + "_method"
            found.append((name, d))
    return found


def write_scores(path: Path, results: dict, failed: dict) -> None:
    payload = {"experiments": {}}
    for exp in (EXP_PPL, EXP_PASSKEY):
        payload["experiments"][exp] = {
            "_slice": SLICE,
            "results": {name: res[exp] for name, res in results.items()},
        }
    if failed:
        payload["_failed"] = failed
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ignored", nargs="*", help=argparse.SUPPRESS)
    parser.add_argument("--methods-root", default=str(METHODS_ROOT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--raw-output", default=None, help="optional per-segment / per-sample dump")
    args = parser.parse_args()

    out_path = Path(args.output)
    if out_path.exists():
        out_path.unlink()  # never leave a stale score file behind
    methods = discover_methods(Path(args.methods_root))
    names = [BASELINE_NAME] + [n for n, _ in methods]
    results = {n: json.loads(json.dumps(WORST)) for n in names}
    failed: dict[str, str] = {}
    raw_all: dict = {}
    rc = 0
    oom = False
    try:
        verify_pinned_files()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = Tok()
        seg_tokens = [tok.enc(t) for t in load_segments_text()]
        ppl_batch = build_ppl_batch(seg_tokens, device)
        passkey = build_passkey(tok, seg_tokens, device)
        model = Mamba2Reference(device)
        print(f"[{SLICE}] device={device} methods={names}", flush=True)

        for name in names:
            t0 = time.time()
            try:
                if name == BASELINE_NAME:
                    make_hook = lambda: HookCall(None, device)  # noqa: E731
                else:
                    hook_path = dict(methods)[name] / "hook.pt"
                    load_hook(hook_path, device)  # reject before running anything
                    make_hook = lambda p=hook_path: HookCall(load_hook(p, device), device)  # noqa: E731
                try:
                    scores, raw = evaluate_method(model, make_hook, ppl_batch, passkey)
                except torch.OutOfMemoryError:  # machine-level: free memory and retry once
                    oom = True
                    torch.cuda.empty_cache()
                    scores, raw = evaluate_method(model, make_hook, ppl_batch, passkey)
                results[name] = scores
                raw_all[name] = raw
            except Exception as exc:  # the method failed: keep its worst values
                failed[name] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            print(f"[{SLICE}] {name}: {json.dumps(results[name])} ({time.time() - t0:.0f}s)", flush=True)
        if BASELINE_NAME in failed or oom:
            rc = 1  # flag the run: the baseline failed or the GPU ran out of memory
    except Exception as exc:  # evaluator-level failure: every method keeps its worst values
        failed["_evaluator"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        rc = 1
    write_scores(out_path, results, failed)
    if args.raw_output:
        Path(args.raw_output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.raw_output).write_text(json.dumps({"failed": failed, "raw": raw_all}), encoding="utf-8")
    print(f"[{SLICE}] wrote {out_path}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())

"""LPD, lattice product decoding: context layer 1, coherence within a sentence.

Position i of a line offers the top-k candidates c of piece i with probability q_i(c). The beam search maximises

    log P_LM(c_1..n | prompt)  +  lam * sum_i [ log q_i(c_i) - beta * log pi(c_i) ]

where pi is CodebookNet's training class prior. With lam = beta = 1 this is the noisy-channel product of the
classifier's likelihood and the language model's prior over strings. The LM is frozen (Qwen3.5-9B-Base).

The LM works on tokens, not characters. A token spanning m characters may be used at position i only if each of its
characters is among the candidates of positions i .. i+m-1. Hypotheses that spell the same string through different
tokenisations are merged by log-sum-exp. The beam is position-synchronous. Positions with no feasible token keep the
classifier's top-1. Many lines are decoded concurrently (Python generators), so each forward pass carries many
sequences. This module holds the reference decoder, which re-reads each prefix; lpd_cached.py holds the incremental
decoder (cached model states), which is what produced the released results and is much faster.
"""
import json
import math
from collections import defaultdict
from importlib import resources

import torch

HEAD = "以下是游戏画面中的一段文字：\n"            # "the following is a piece of text from a game screen:"
DOC_HEAD = "以下是同一款游戏画面中的其他文字：\n"   # "the following is other text from the same game:"
DOC_CHARS = 400                                       # characters of context text in the document prompt


def document_prompt(context_texts, max_chars=DOC_CHARS):
    """The video's native-resolution text (in document order, up to max_chars characters), then the fixed header."""
    ctx, n = [], 0
    for t in context_texts:
        if n + len(t) > max_chars:
            break
        ctx.append(t)
        n += len(t)
    return (DOC_HEAD + "\n".join(ctx) + "\n\n" if ctx else "") + HEAD


def load_class_prior(path=None):
    """{character: training-set frequency of CodebookNet's classes}."""
    if path is None:
        with resources.files("phrolova_t").joinpath("resources/class_prior.json").open() as f:
            return json.load(f)
    return json.load(open(path))


class LM:
    def __init__(self, path, vocab, device="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()
        self.dev = device
        vs = set(vocab)
        self.first = defaultdict(list)   # tokens made only of codebook characters, indexed by their first character
        for tid in range(len(self.tok)):
            s = self.tok.decode([tid])
            if s and "�" not in s and all(ch in vs for ch in s):
                self.first[s[0]].append((tid, s))
        single = {s for lst in self.first.values() for _, s in lst if len(s) == 1}
        self.coverage = (len(single & vs), len(vs))
        self.cache = {}


def feasible(lm, pos):
    """Tokens usable at each lattice position: (token ids, next position, text, smallest k at which every character is
    a candidate, candidate ranks of its characters)."""
    n = len(pos)
    rank = [{c: r for r, (c, _) in enumerate(cs)} for cs in pos]
    feas = []
    for i in range(n):
        tids, nxt, txt, need, rk = [], [], [], [], []
        for c in rank[i]:
            for tid, s in lm.first.get(c, ()):
                m = len(s)
                if i + m <= n and all(s[j] in rank[i + j] for j in range(1, m)):
                    tids.append(tid)
                    nxt.append(i + m)
                    txt.append(s)
                    rk.append(tuple(rank[i + j][s[j]] for j in range(m)))
                    need.append(1 + max(rk[-1]))
        feas.append((torch.tensor(tids, device=lm.dev, dtype=torch.long), nxt, txt, need, rk))
    return feas


def channel_scores(pos, k, lam, beta, logprior):
    pos = [cs[:k] for cs in pos]
    return pos, [{c: lam * (math.log(max(p, 1e-12)) - beta * logprior.get(c, -20.0)) for c, p in cs} for cs in pos]


def lse_merge(old, val):
    return max(old, val) + math.log1p(math.exp(-abs(old - val)))


@torch.no_grad()
def lm_forward(lm, seqs, max_batch):
    """Last-position log-softmax for many token sequences (left-padded batches, sorted by length)."""
    order = sorted(range(len(seqs)), key=lambda j: len(seqs[j]))
    out = [None] * len(seqs)
    pad = lm.tok.pad_token_id if lm.tok.pad_token_id is not None else 0
    for c in range(0, len(order), max_batch):
        js = order[c:c + max_batch]
        L = max(len(seqs[j]) for j in js)
        x = torch.tensor([[pad] * (L - len(seqs[j])) + list(seqs[j]) for j in js], device=lm.dev)
        am = torch.tensor([[0] * (L - len(seqs[j])) + [1] * len(seqs[j]) for j in js], device=lm.dev)
        lp = torch.log_softmax(lm.model(input_ids=x, attention_mask=am, logits_to_keep=1).logits[:, -1].float(), -1)
        for jj, j in enumerate(js):
            out[j] = lp[jj]
    return out


def decode_line(lm, pos, feas_all, prompt_ids, k, lam, beta, logprior, beam, key=0):
    """Generator (reference decoder): yields LM requests (key, sequences, token ids to read, position), receives
    log-probabilities, returns the decoded string. Run it with run_batched."""
    n = len(pos)
    if n == 0:
        return ""
    pos, ocr = channel_scores(pos, k, lam, beta, logprior)
    feas = []
    for i, (g, nxt, txt, need, rk) in enumerate(feas_all):
        idx = [t for t in range(len(need)) if need[t] <= k]
        sc = torch.tensor([sum(ocr[i + j][txt[t][j]] for j in range(len(txt[t]))) for t in idx], device=lm.dev)
        feas.append((g, torch.tensor(idx, device=lm.dev, dtype=torch.long), [nxt[t] for t in idx],
                     [txt[t] for t in idx], [int(g[t]) for t in idx], sc))
    beams = [dict() for _ in range(n + 1)]   # string -> [score, token ids]
    beams[0][""] = [0.0, tuple(prompt_ids)]
    for i in range(n):
        if not beams[i]:
            continue
        hyps = sorted(beams[i].items(), key=lambda kv: -kv[1][0])[:beam]
        g, idx, nxt, txt, gl, sc = feas[i]
        if len(idx) == 0:  # nothing feasible: classifier top-1, no LM score
            c = pos[i][0][0]
            for s, (score, ids) in hyps:
                ids_c = tuple(lm.tok.encode(c, add_special_tokens=False))
                beams[i + 1].setdefault(s + c, [score + ocr[i][c], ids + ids_c])
            continue
        lp_full = yield (key, [ids for _, (_, ids) in hyps], g, i)
        tot = lp_full[:, idx] + sc[None, :] + torch.tensor([v[0] for _, v in hyps], device=lm.dev)[:, None]
        tot = tot.cpu().tolist()
        for h, (s, (_, ids)) in enumerate(hyps):
            row = tot[h]
            for t in sorted(range(len(gl)), key=lambda t: -row[t])[:beam]:   # only the best few can survive
                key_s, val = s + txt[t], row[t]
                b = beams[nxt[t]]
                if key_s in b:
                    old = b[key_s]
                    b[key_s] = [lse_merge(old[0], val), old[1] if old[0] >= val else ids + (gl[t],)]
                else:
                    b[key_s] = [val, ids + (gl[t],)]
    return max(beams[n].items(), key=lambda kv: kv[1][0])[0] if beams[n] else "".join(p[0][0] for p in pos)


def run_batched(lm, jobs, max_active=64, max_batch=96):
    """jobs: iterable of (key, generator). Steps all active generators together; one LM round per step."""
    jobs = iter(jobs)
    active, results = {}, {}

    def start():
        for key, gen in jobs:
            try:
                active[key] = (gen, next(gen))
            except StopIteration as e:
                results[key] = e.value
                continue
            if len(active) >= max_active:
                return

    start()
    while active:
        need = {}
        for key, (gen, (bid, seqs, g, i)) in active.items():
            for s in seqs:
                if (bid, s, i) not in lm.cache and (bid, s, i) not in need:
                    need[(bid, s, i)] = (s, g)
        if need:
            keys = list(need)
            for k, lp in zip(keys, lm_forward(lm, [need[k][0] for k in keys], max_batch)):
                lm.cache[k] = lp[need[k][1]]
        for key in list(active):
            gen, (bid, seqs, g, i) = active[key]
            lp = torch.stack([lm.cache[(bid, s, i)] for s in seqs])
            try:
                active[key] = (gen, gen.send(lp))
            except StopIteration as e:
                results[key] = e.value
                del active[key]
        start()
    return results


class LPD:
    """Decodes many lattices: lines = [(key, positions [[(char, prob)]], prompt text)] -> {key: string}."""

    def __init__(self, lm_path, k=20, lam=1.0, beta=1.0, beam=8, cached=True, recurrent_bf16=True,
                 max_active=16, max_batch=64, prior=None, device="cuda"):
        prior = load_class_prior(prior)
        self.logprior = {c: math.log(max(p, 1e-9)) for c, p in prior.items()}
        self.lm = LM(lm_path, list(prior.keys()), device)
        self.k, self.lam, self.beta, self.beam = k, lam, beta, beam
        self.cached, self.max_active, self.max_batch = cached, max_active, max_batch
        self.enc = {}
        if cached:
            from .lpd_cached import Stepper
            self.stepper = Stepper(self.lm, torch.bfloat16 if recurrent_bf16 else torch.float32)

    def ids(self, prompt):
        if prompt not in self.enc:
            self.enc[prompt] = self.lm.tok.encode(prompt, add_special_tokens=False)
        return self.enc[prompt]

    def decode(self, lines, chunk=32):
        out = {}
        for c0 in range(0, len(lines), chunk):
            part = lines[c0:c0 + chunk]
            feas = {key: feasible(self.lm, pos) for key, pos, _ in part}
            if self.cached:
                from .lpd_cached import decode_line_cached, run_cached
                jobs = ((key, decode_line_cached(pos, feas[key], self.ids(p), self.k, self.lam, self.beta,
                                                 self.logprior, self.beam, self.lm.tok)) for key, pos, p in part)
                res = run_cached(self.stepper, jobs, self.max_active, self.max_batch)
            else:
                jobs = ((key, decode_line(self.lm, pos, feas[key], self.ids(p), self.k, self.lam, self.beta,
                                          self.logprior, self.beam, key=key)) for key, pos, p in part)
                res = run_batched(self.lm, jobs, self.max_active, self.max_batch)
            self.lm.cache.clear()
            out.update(res)
        return out

"""Incremental LPD: the beam search of lpd.decode_line with cached model states (the decoder of the released results).

The reference decoder re-reads the whole prompt + hypothesis prefix at every lattice position. Here each beam
hypothesis carries the model state after its tokens, so extending it costs one token. Written for the hybrid
Qwen3.5 architecture (transformers 5.x):
  * full-attention layers: keys / values of the sequence, [n_full, 2, kv_heads, n_tokens, head_dim] (bf16);
  * linear-attention (gated delta net) layers: per layer the causal-conv window and the recurrent state
    (fp32 in the model; stored in bf16 between steps by default, computed in fp32).
States are immutable and shared by reference (a prompt's state by every hypothesis of its line). One forward pass
steps many hypotheses of many lines together: keys / values are left-padded to the longest sequence and masked, and
positions are tracked per state (RoPE only sees position differences). Prompts are prefilled with the model's
ordinary batched forward. Scores, beam, token feasibility and tokenisation merging are those of lpd.decode_line.
"""
from collections import OrderedDict
from types import SimpleNamespace

import torch

from .lpd import channel_scores, lse_merge


class State:
    __slots__ = ("kv", "conv", "rec", "n", "p")

    def __init__(self, kv, conv, rec, n, p):
        self.kv, self.conv, self.rec, self.n, self.p = kv, conv, rec, n, p


class _Shim:
    """Just enough of the transformers Cache interface for one single-token step of Qwen3.5 layers."""

    def __init__(self, conv, rec, kpast, vpast, rec_dtype):
        self.kp, self.vp, self.rec_dtype = kpast, vpast, rec_dtype
        self.layers = {i: SimpleNamespace(conv_states={0: c}, recurrent_states={0: rec[i]}) for i, c in conv.items()}
        self.newk, self.newv, self.newrec = {}, {}, {}

    def has_previous_state(self, layer_idx=None):
        return True

    def update_recurrent_state(self, state, layer_idx, *a, **k):
        self.newrec[layer_idx] = state.to(self.rec_dtype)
        return state

    def update(self, k, v, layer_idx, *a, **kw):
        self.newk[layer_idx], self.newv[layer_idx] = k, v
        return torch.cat([self.kp[layer_idx], k], 2), torch.cat([self.vp[layer_idx], v], 2)


class Stepper:
    def __init__(self, lm, rec_dtype=torch.bfloat16):
        self.lm, self.rec_dtype = lm, rec_dtype
        self.m = lm.model
        self.tm = self.m.model
        types = self.tm.config.layer_types
        self.full = [i for i, t in enumerate(types) if t == "full_attention"]
        self.lin = [i for i, t in enumerate(types) if t == "linear_attention"]
        self.layers = self.tm.layers[: self.tm.config.num_hidden_layers]
        self.dev = lm.dev
        self.pad = lm.tok.pad_token_id if lm.tok.pad_token_id is not None else 0

    @torch.no_grad()
    def prefill(self, prompts):
        """prompts: list of token tuples -> list of (State, log-probs at the last position)."""
        order = sorted(range(len(prompts)), key=lambda j: len(prompts[j]))
        res = [None] * len(prompts)
        for c in range(0, len(order), 16):
            js = order[c:c + 16]
            L = max(len(prompts[j]) for j in js)
            x = torch.tensor([[self.pad] * (L - len(prompts[j])) + list(prompts[j]) for j in js], device=self.dev)
            am = torch.tensor([[0] * (L - len(prompts[j])) + [1] * len(prompts[j]) for j in js], device=self.dev)
            o = self.m(input_ids=x, attention_mask=am, use_cache=True, logits_to_keep=1)
            lp = torch.log_softmax(o.logits[:, -1].float(), -1)
            cache = o.past_key_values
            for b, j in enumerate(js):
                n = len(prompts[j])
                kv = torch.stack([torch.stack([cache.layers[i].keys[b, :, L - n:],
                                               cache.layers[i].values[b, :, L - n:]])
                                  for i in self.full]).contiguous()
                conv = tuple(cache.layers[i].conv_states[0][b].clone() for i in self.lin)
                rec = tuple(cache.layers[i].recurrent_states[0][b].to(self.rec_dtype, copy=True) for i in self.lin)
                res[j] = (State(kv, conv, rec, n, L), lp[b])
            del o, cache
        return res

    @torch.no_grad()
    def step(self, states, toks):
        """One token for each (state, token) -> list of (new State, log-probs)."""
        B = len(states)
        L = max(s.n for s in states)
        s0 = states[0]
        KVH, HD = s0.kv.shape[2], s0.kv.shape[4]
        kv = torch.zeros((len(self.full), 2, B, KVH, L, HD), dtype=s0.kv.dtype, device=self.dev)
        mask = torch.zeros((B, 1, 1, L + 1), dtype=torch.bool, device=self.dev)
        for b, s in enumerate(states):
            kv[:, :, b, :, L - s.n:] = s.kv
            mask[b, 0, 0, L - s.n:] = True
        conv = {i: torch.stack([s.conv[j] for s in states]) for j, i in enumerate(self.lin)}   # fresh copies
        rec = {i: torch.stack([s.rec[j] for s in states]) for j, i in enumerate(self.lin)}
        shim = _Shim(conv, rec, {i: kv[j, 0] for j, i in enumerate(self.full)},
                     {i: kv[j, 1] for j, i in enumerate(self.full)}, self.rec_dtype)
        del rec
        pos = torch.tensor([[s.p] for s in states], device=self.dev)
        h = self.tm.embed_tokens(torch.tensor(toks, device=self.dev)[:, None])
        pe = self.tm.rotary_emb(h, pos[None].expand(3, B, 1))
        fullset = set(self.full)
        for i, layer in enumerate(self.layers):
            h = layer(h, position_embeddings=pe, attention_mask=mask if i in fullset else None, position_ids=pos,
                      past_key_values=shim)
        h = self.tm.norm(h)
        lp = torch.log_softmax(self.m.lm_head(h[:, -1]).float(), -1)
        newkv = torch.stack([torch.stack([shim.newk[i], shim.newv[i]]) for i in self.full])
        newrec = [shim.newrec[i] for i in self.lin]
        newconv = [conv[i] for i in self.lin]
        shim.layers = shim.newrec = None
        out = []
        for b, s in enumerate(states):   # own copies: a row view would keep the whole batch tensor alive
            out.append((State(torch.cat([s.kv, newkv[:, :, b]], 3), tuple(c[b].clone() for c in newconv),
                              tuple(r[b].clone() for r in newrec), s.n + 1, s.p + 1), lp[b]))
        return out


def decode_line_cached(pos, feas_all, prompt_ids, k, lam, beta, logprior, beam, tok):
    """Generator twin of lpd.decode_line. Yields lists of requests, each ("pre", prompt tuple) or (State, token id);
    receives the matching list of (State, log-probs). Returns the decoded string."""
    n = len(pos)
    if n == 0:
        return ""
    pos, ocr = channel_scores(pos, k, lam, beta, logprior)
    feas = []
    for i, (g, nxt, txt, need, rk) in enumerate(feas_all):
        idx = [t for t in range(len(need)) if need[t] <= k]
        sc = torch.tensor([sum(ocr[i + j][txt[t][j]] for j in range(len(txt[t]))) for t in idx], device=g.device)
        feas.append((g[idx] if len(idx) else g[:0], [nxt[t] for t in idx], [txt[t] for t in idx],
                     [int(g[t]) for t in idx], sc))
    (st0, lp0), = yield [("pre", tuple(prompt_ids))]
    # beam entry: string -> [score, parent State, pending token ids (to feed before reading), (State, lp) once known]
    beams = [dict() for _ in range(n + 1)]
    beams[0][""] = [0.0, st0, (), (st0, lp0)]
    for i in range(n):
        if not beams[i]:
            continue
        hyps = sorted(beams[i].items(), key=lambda kv: -kv[1][0])[:beam]
        beams[i] = None
        while True:   # bring every hypothesis up to date (one pending token; several after a fallback)
            todo = [h for h, (_, v) in enumerate(hyps) if v[3] is None]
            if not todo:
                break
            got = yield [(hyps[h][1][1], hyps[h][1][2][0]) for h in todo]
            for h, (stn, lpn) in zip(todo, got):
                v = hyps[h][1]
                rest = v[2][1:]
                v[1], v[2] = stn, rest
                if not rest:
                    v[3] = (stn, lpn)
        g, nxt, txt, gl, sc = feas[i]
        if len(gl) == 0:  # nothing feasible: classifier top-1, no LM score
            c = pos[i][0][0]
            ids_c = tuple(tok.encode(c, add_special_tokens=False))
            for s, v in hyps:
                beams[i + 1].setdefault(s + c, [v[0] + ocr[i][c], v[3][0], ids_c, None if ids_c else v[3]])
            continue
        lp = torch.stack([v[3][1][g] for _, v in hyps])
        tot = lp + sc[None, :] + torch.tensor([v[0] for _, v in hyps], device=lp.device)[:, None]
        tot = tot.cpu().tolist()
        for h, (s, v) in enumerate(hyps):
            row = tot[h]
            for t in sorted(range(len(gl)), key=lambda t: -row[t])[:beam]:
                key, val = s + txt[t], row[t]
                b = beams[nxt[t]]
                if key in b:
                    old = b[key]
                    new = lse_merge(old[0], val)
                    if old[0] >= val:
                        old[0] = new
                    else:
                        b[key] = [new, v[3][0], (gl[t],), None]
                else:
                    b[key] = [val, v[3][0], (gl[t],), None]
        del hyps
    return max(beams[n].items(), key=lambda kv: kv[1][0])[0] if beams[n] else "".join(p[0][0] for p in pos)


def run_cached(stepper, jobs, max_active=16, max_batch=64, pre_cache=8):
    """Step many decode_line_cached generators together; one batched forward per round."""
    jobs = iter(jobs)
    active, results = {}, {}
    pc = OrderedDict()   # prompt -> (State, lp), small LRU (lines of one document share a prompt)

    def start():
        while len(active) < max_active:
            try:
                key, gen = next(jobs)
            except StopIteration:
                return
            try:
                active[key] = (gen, next(gen))
            except StopIteration as e:
                results[key] = e.value

    start()
    while active:
        want = {r[1] for _, (_, req) in active.items() for r in req if r[0] == "pre"}
        pre = sorted(p for p in want if p not in pc)
        if pre:
            for p, v in zip(pre, stepper.prefill(pre)):
                pc[p] = v
        here = {p: pc[p] for p in want}   # this round's prompts, safe from eviction
        for p in want:
            pc.move_to_end(p)
        while len(pc) > pre_cache:
            pc.popitem(last=False)
        items = [(key, j, r) for key, (_, req) in active.items() for j, r in enumerate(req) if r[0] != "pre"]
        ans = {}
        for c in range(0, len(items), max_batch):
            part = items[c:c + max_batch]
            for (key, j, _), o in zip(part, stepper.step([r[0] for _, _, r in part], [r[1] for _, _, r in part])):
                ans[(key, j)] = o
        for key in list(active):
            gen, req = active[key]
            resp = [here[r[1]] if r[0] == "pre" else ans.pop((key, j)) for j, r in enumerate(req)]
            try:
                active[key] = (gen, gen.send(resp))
            except StopIteration as e:
                results[key] = e.value
                del active[key]
        start()
    return results

"""The only module that touches the model. Two operations: score() and generate()."""
from __future__ import annotations

import hashlib
from typing import List, Optional, Sequence, Tuple

import torch

from .config import TemplateSpec


def _resolve_dtype(name: str) -> torch.dtype:
    if name == "auto":
        if not torch.cuda.is_available():
            return torch.float32
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def load_model_and_tokenizer(model_path: str, tokenizer_path: Optional[str] = None,
                             adapter_path: Optional[str] = None, dtype: str = "auto"):
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = _resolve_dtype(dtype)
    dtype_kw = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(model_path, **{dtype_kw: torch_dtype})
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model_path)
    except Exception as e:  # checkpoint saved without tokenizer files
        raise RuntimeError(f"No tokenizer found at {tokenizer_path or model_path}. "
                           "Pass tokenizer_path=<base Llama 3.2 folder>.") from e
    return model, tokenizer


class HFBackend:
    def __init__(self, model, tokenizer, template: TemplateSpec, system_prompt: str,
                 batch_size: int = 16, max_new_tokens: int = 200):
        self.model, self.tok = model, tokenizer
        self.template, self.system_prompt = template, system_prompt
        self.batch_size, self.max_new_tokens = batch_size, max_new_tokens
        self.device = next(model.parameters()).device
        if template.mask_policy not in ("open_unlearning", "clean"):
            raise ValueError(template.mask_policy)
        if tokenizer.chat_template is None:
            raise ValueError("Tokenizer has no chat template; pass the Llama 3.2 Instruct tokenizer.")
        self.eos_id = tokenizer.eos_token_id
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.eos_id
        # Stop on every end-of-turn style token the tokenizer knows about.
        stop = {self.eos_id}
        for t in ("<|eot_id|>", "<|end_of_text|>"):
            i = tokenizer.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and i != tokenizer.unk_token_id:
                stop.add(i)
        self.stop_ids = sorted(stop)

    # ---------- prompt construction ----------
    def _render(self, question: str, answer: Optional[str]) -> str:
        msgs = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.append({"role": "user", "content": question})
        extra = {"date_string": self.template.date_string} if self.template.date_string else {}
        if answer is None:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **extra)
        msgs.append({"role": "assistant", "content": answer})
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, **extra)

    def _ids(self, text: str) -> List[int]:
        # The rendered template already contains BOS; never add it a second time.
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def encode_prompt(self, question: str) -> List[int]:
        return self._ids(self._render(question, None))

    def encode_qa(self, question: str, answer: str) -> Tuple[List[int], int]:
        """Returns (ids of prompt + answer + end token, number of prompt tokens)."""
        prompt = self.encode_prompt(question)
        full = self._ids(self._render(question, answer))
        if full[-1] != self.eos_id:
            full = full + [self.eos_id]
        if full[:len(prompt)] != prompt or len(full) <= len(prompt):
            raise ValueError("Prompt is not a strict prefix of prompt+answer; check the chat template.")
        return full, len(prompt)

    def template_sha1(self) -> str:
        return hashlib.sha1(self._render("Q?", "A.").encode()).hexdigest()[:12]

    def _mask(self, ids: torch.Tensor, lengths: Sequence[int], left: bool) -> torch.Tensor:
        if self.template.mask_policy == "open_unlearning":
            return ids.ne(self.pad_id).long()
        mask = torch.zeros_like(ids)
        for r, n in enumerate(lengths):
            if left:
                mask[r, ids.shape[1] - n:] = 1
            else:
                mask[r, :n] = 1
        return mask

    # ---------- operation 1: answer log-likelihood ----------
    @torch.no_grad()
    def score(self, pairs: Sequence[Tuple[str, str]], progress=None) -> List[Tuple[float, int]]:
        """For each (question, answer): (summed NLL over answer+end tokens, token count)."""
        enc = [self.encode_qa(q, a) for q, a in pairs]
        order = sorted(range(len(enc)), key=lambda i: -len(enc[i][0]))
        out: List[Optional[Tuple[float, int]]] = [None] * len(enc)
        for s in range(0, len(order), self.batch_size):
            chunk = order[s:s + self.batch_size]
            T = max(len(enc[i][0]) for i in chunk)
            ids = torch.full((len(chunk), T), self.pad_id, dtype=torch.long)
            labels = torch.full((len(chunk), T), -100, dtype=torch.long)
            for r, i in enumerate(chunk):
                full, n_prompt = enc[i]
                ids[r, :len(full)] = torch.tensor(full)
                labels[r, n_prompt:len(full)] = torch.tensor(full[n_prompt:])
            mask = self._mask(ids, [len(enc[i][0]) for i in chunk], left=False)
            logits = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).logits
            logits, tgt = logits[:, :-1], labels[:, 1:].to(self.device)
            keep = tgt.ne(-100)
            # float32 log-softmax on answer positions only: avoids bf16 rounding of losses
            logp = torch.log_softmax(logits[keep].float(), dim=-1)
            tok_nll = -logp.gather(-1, tgt[keep].unsqueeze(-1)).squeeze(-1)
            nll = torch.zeros(keep.shape, dtype=torch.float32, device=self.device)
            nll[keep] = tok_nll
            sums, counts = nll.sum(1).cpu().tolist(), keep.sum(1).cpu().tolist()
            for r, i in enumerate(chunk):
                out[i] = (float(sums[r]), int(counts[r]))
            if progress:
                progress(len(chunk))
        return out  # type: ignore[return-value]

    # ---------- operation 2: greedy generation ----------
    @torch.no_grad()
    def generate(self, questions: Sequence[str], progress=None) -> List[dict]:
        enc = [self.encode_prompt(q) for q in questions]
        order = sorted(range(len(enc)), key=lambda i: -len(enc[i]))
        out: List[Optional[dict]] = [None] * len(enc)
        for s in range(0, len(order), self.batch_size):
            chunk = order[s:s + self.batch_size]
            T = max(len(enc[i]) for i in chunk)
            ids = torch.full((len(chunk), T), self.pad_id, dtype=torch.long)
            for r, i in enumerate(chunk):
                ids[r, T - len(enc[i]):] = torch.tensor(enc[i])           # left padding
            mask = self._mask(ids, [len(enc[i]) for i in chunk], left=True)
            gen = self.model.generate(
                input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                do_sample=False, temperature=None, top_p=None, top_k=None,
                max_new_tokens=self.max_new_tokens, use_cache=True,
                pad_token_id=self.pad_id, eos_token_id=self.stop_ids)
            new = gen[:, T:].cpu()
            for r, i in enumerate(chunk):
                toks = new[r].tolist()
                n_new = next((k for k, t in enumerate(toks) if t in self.stop_ids), len(toks))
                text = self.tok.decode(toks[:n_new], skip_special_tokens=True).strip()
                out[i] = {"generation": text, "n_new_tokens": n_new,
                          "hit_max_new_tokens": n_new >= self.max_new_tokens}
            if progress:
                progress(len(chunk))
        return out  # type: ignore[return-value]

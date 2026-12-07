"""Optional LLM verifier for the ablation table (Prompt 16): zero-shot, no fine-tuning.

The model reads the evidence and the claim and is asked for one letter: A = supported, B = refuted,
C = not enough information. Instead of generating text, we read the model's scores for the three letters
as the next token. Their softmax is a probability over (SUPPORTS, REFUTES, NEI), so the same aggregation
thresholds, calibration and ECE apply as for the NLI models.

The scorer has the same interface as NLIScorer (.name, .logits(premises, hypotheses)), so NLICache stores
its outputs too. Default model: Qwen/Qwen2.5-1.5B-Instruct (Apache-2.0, runs in fp16 on a T4).
"""
from __future__ import annotations

import numpy as np

PROMPT = ("Evidence:\n{evidence}\n\nClaim: {claim}\n\n"
          "Based only on the evidence, is the claim supported, refuted, or is there not enough information?\n"
          "Answer with one letter: A = supported, B = refuted, C = not enough information.")


class LLMScorer:
    def __init__(self, name: str, fp16: bool = True, max_length: int = 1024, batch_size: int = 8, log=None):
        self.name, self.fp16, self.max_length, self.batch_size, self.log = name, fp16, max_length, batch_size, log
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.tok.padding_side = "left"  # the last position of every row is then the next-token position
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.float16 if self.fp16 and self.device == "cuda" else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(self.name, torch_dtype=dtype).to(self.device).eval()
        # A letter can be tokenised with or without a leading space; we combine both forms.
        self.letter_ids = [sorted({self.tok.encode(v, add_special_tokens=False)[0] for v in (L, " " + L)}) for L in "ABC"]
        if self.log:
            self.log.info(f"LLM verifier {self.name} on {self.device}; letter token ids {self.letter_ids}")

    def _text(self, evidence: str, claim: str) -> str:
        content = PROMPT.format(evidence=evidence, claim=claim)
        if getattr(self.tok, "chat_template", None):
            return self.tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        return content + "\nAnswer:"

    def logits(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        """Letter scores (n, 3) in E, C, N order = A, B, C (log-sum-exp over each letter's token forms)."""
        import torch

        self._load()
        out = np.zeros((len(premises), 3), np.float32)
        order = np.argsort([len(p) for p in premises], kind="stable")
        for i in range(0, len(order), self.batch_size):
            idx = order[i : i + self.batch_size]
            texts = [self._text(premises[j], hypotheses[j]) for j in idx]
            enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_length).to(self.device)
            with torch.no_grad():
                last = self._model(**enc).logits[:, -1, :].float()
            scores = torch.stack([torch.logsumexp(last[:, ids], dim=1) for ids in self.letter_ids], dim=1)
            out[idx] = scores.cpu().numpy()
        return out

    def sanity_check(self) -> None:
        pred = self.logits(["Paris is the capital of France."], ["Paris is the capital of France."]).argmax(1).tolist()
        if self.log:
            self.log.info(f"{self.name}: sanity pair predicted {'ABC'[pred[0]]} (expected A)")

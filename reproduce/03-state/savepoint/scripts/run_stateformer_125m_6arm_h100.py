"""Evaluation dependencies from f7d0872. Training entry points and unrelated tests omitted."""
from __future__ import annotations

import argparse

import collections

import gc

import hashlib

import inspect

import json

import math

import os

import random

import re

import struct

import subprocess

import sys

import tempfile

import time

from pathlib import Path

from typing import Any, Callable, Iterator, Sequence

import torch

import torch.nn as nn

import torch.nn.functional as F

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _FLA_CHUNK_GDN
except Exception:
    _FLA_CHUNK_GDN = None

try:
    from fla.ops.path_attn import parallel_path_attn as _FLA_PATH_ATTN
except Exception:
    _FLA_PATH_ATTN = None

try:
    from scripts.triton_savepoint_scan import (
        FusedKolmogorov4TScanFn as _FUSED_KOLMO_SCAN_FN,
        FusedSavepointDirectScanFn as _FUSED_DIRECT_SCAN_FN,
        FusedSavepointScanFn as _FUSED_SCAN_FN,
        _HAS_TRITON as _HAS_TRITON_SCAN,
        fused_savepoint_scan as _FUSED_SP_SCAN,
        fused_savepoint_step_t1 as _FUSED_STEP_T1,
    )
except Exception:
    try:
        from triton_savepoint_scan import (
            FusedKolmogorov4TScanFn as _FUSED_KOLMO_SCAN_FN,
            FusedSavepointDirectScanFn as _FUSED_DIRECT_SCAN_FN,
            FusedSavepointScanFn as _FUSED_SCAN_FN,
            _HAS_TRITON as _HAS_TRITON_SCAN,
            fused_savepoint_scan as _FUSED_SP_SCAN,
            fused_savepoint_step_t1 as _FUSED_STEP_T1,
        )
    except Exception:
        _HAS_TRITON_SCAN = False
        _FUSED_SP_SCAN = None
        _FUSED_KOLMO_SCAN_FN = None
        _FUSED_DIRECT_SCAN_FN = None
        _FUSED_SCAN_FN = None
        _FUSED_STEP_T1 = None

_ORIG_FUSED_SCAN_FN = _FUSED_SCAN_FN

try:
    from scripts.triton_deltanet_interchunk import _HAS_TRITON as _HAS_TRITON_DN, fused_deltanet_interchunk as _FUSED_DN_INTERCHUNK
except Exception:
    try:
        from triton_deltanet_interchunk import _HAS_TRITON as _HAS_TRITON_DN, fused_deltanet_interchunk as _FUSED_DN_INTERCHUNK
    except Exception:
        _HAS_TRITON_DN = False
        _FUSED_DN_INTERCHUNK = None

try:
    from scripts.triton_hash_kolmo_scan import (
        FusedHashKolmo4TScanFn as _FUSED_HASH_KOLMO_SCAN_FN,
        fused_hash_kolmo4t_scan as _FUSED_HASH_KOLMO_SCAN,
        fused_hash_kolmo_decode_step1 as _FUSED_HASH_DECODE_STEP1,
        fused_hash_tag_hits as _FUSED_HASH_TAG_HITS,
    )
except Exception:
    try:
        from triton_hash_kolmo_scan import (
            FusedHashKolmo4TScanFn as _FUSED_HASH_KOLMO_SCAN_FN,
            fused_hash_kolmo4t_scan as _FUSED_HASH_KOLMO_SCAN,
            fused_hash_kolmo_decode_step1 as _FUSED_HASH_DECODE_STEP1,
            fused_hash_tag_hits as _FUSED_HASH_TAG_HITS,
        )
    except Exception:
        _FUSED_HASH_KOLMO_SCAN_FN = None
        _FUSED_HASH_KOLMO_SCAN = None
        _FUSED_HASH_DECODE_STEP1 = None
        _FUSED_HASH_TAG_HITS = None

try:
    from scripts.triton_delta_hash_4t import (
        fused_delta_hash_decode_step1 as _FUSED_DELTA_HASH_DECODE_STEP1,
        fused_delta_hash_decode_step1_lazy as _FUSED_DELTA_HASH_DECODE_STEP1_LAZY,
        fused_delta_hash_kolmo4t_scan as _FUSED_DELTA_HASH_SCAN,
        fused_hash_rademacher_basis as _FUSED_HASH_RADEMACHER_BASIS,
        init_lazy_decode_buffers as _INIT_LAZY_DECODE_BUFFERS,
    )
except Exception:
    try:
        from triton_delta_hash_4t import (
            fused_delta_hash_decode_step1 as _FUSED_DELTA_HASH_DECODE_STEP1,
            fused_delta_hash_decode_step1_lazy as _FUSED_DELTA_HASH_DECODE_STEP1_LAZY,
            fused_delta_hash_kolmo4t_scan as _FUSED_DELTA_HASH_SCAN,
            fused_hash_rademacher_basis as _FUSED_HASH_RADEMACHER_BASIS,
            init_lazy_decode_buffers as _INIT_LAZY_DECODE_BUFFERS,
        )
    except Exception:
        _FUSED_DELTA_HASH_SCAN = None
        _FUSED_DELTA_HASH_DECODE_STEP1 = None
        _FUSED_DELTA_HASH_DECODE_STEP1_LAZY = None
        _FUSED_HASH_RADEMACHER_BASIS = None
        _INIT_LAZY_DECODE_BUFFERS = None

ALL_ARMS: tuple[str, ...] = (
    "RoPE-FullFormer",
    "DeltaNet-0Global",
    "DeltaProduct-2-0Global",
    "DeltaNet-ContMem",
    "DeltaNet-FlatRAM",
    "DeltaNet-Savepoint",
)

OPTIONAL_ARMS: tuple[str, ...] = (
    "DeltaNet-Reduced",
    "DeltaNet-HeadReduced",
    "DeltaNet-Savepoint-Sub",
    "DeltaNet-Savepoint-HeadSub",
    "PaTH-FullFormer",
    "SWA-Baseline",
    "SWA-Savepoint",
    "DeltaStack",
)

VALID_ARMS: tuple[str, ...] = ALL_ARMS + OPTIONAL_ARMS

SEEN_WORD_CANDIDATES: tuple[str, ...] = (
    "alpha", "beta", "stone", "river", "forest", "castle", "bridge", "planet",
    "rocket", "engine", "hammer", "shield", "window", "button", "ticket", "wallet",
    "silver", "winter", "spring", "shadow", "spirit", "secret", "market", "stream",
    "storms", "iron", "steel", "glass", "apple", "bread", "cream", "water",
)

UNSEEN_WORD_CANDIDATES: tuple[str, ...] = (
    "horse", "mouse", "north", "south", "east", "west", "front", "right",
    "upper", "lower", "inner", "outer", "first", "third", "clock", "watch",
    "chain", "wheel", "blade", "arrow", "sword", "staff", "tower", "forge",
    "ridge", "amber", "flame", "orbit", "budget", "buffer", "pocket", "dragon",
)

class OfflineSmokeBPETokenizer:
    def __init__(self) -> None:
        self.name = "offline_smoke_bpe_1024"
        self.vocab_size = 1024
        self.eos_token_id = 0
        self.pad_token_id = 0
        self._tok2id: dict[str, int] = {"<eos>": 0, "\n": 1, " ": 2, "=": 3, "+": 4, "-": 5, "#": 6, " =": 7, " +": 8, " -": 9}
        nxt = 10
        for sw in ("set", "save", "point", "roll", "back", "re", "lease"):
            if sw not in self._tok2id:
                self._tok2id[sw] = nxt
                nxt += 1
        for d in range(20):
            for pref in (" ", ""):
                s = f"{pref}{d}"
                if s not in self._tok2id:
                    self._tok2id[s] = nxt
                    nxt += 1
        for w in list(dict.fromkeys((*SEEN_WORD_CANDIDATES, *UNSEEN_WORD_CANDIDATES))):
            for pref in ("", " "):
                s = f"{pref}{w}"
                if s not in self._tok2id:
                    self._tok2id[s] = nxt
                    nxt += 1
        for ch_i in range(32, 127):
            ch = chr(ch_i)
            if ch not in self._tok2id and nxt < self.vocab_size:
                self._tok2id[ch] = nxt
                nxt += 1
        for i_ov in range(260):
            w_ov = "v" + chr(ord("a") + (i_ov // 26)) + chr(ord("a") + (i_ov % 26)) + "x"
            for pref in ("", " "):
                s_ov = f"{pref}{w_ov}"
                if s_ov not in self._tok2id and nxt < self.vocab_size:
                    self._tok2id[s_ov] = nxt
                    nxt += 1
        self._id2tok: dict[int, str] = {v: k for k, v in self._tok2id.items()}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._tok2id)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        out: list[int] = []
        sub_splits = {"savepoint": ("save", "point"), "rollback": ("roll", "back"), "release": ("re", "lease")}
        i = 0
        n = len(text)
        while i < n:
            if text[i] == "\n":
                out.append(self._tok2id["\n"])
                i += 1
                continue
            matched = False
            for kw, parts in sub_splits.items():
                if text.startswith(kw, i):
                    for p in parts:
                        out.append(self._tok2id[p])
                    i += len(kw)
                    matched = True
                    break
            if matched:
                continue
            for tok_len in (12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2):
                seg = text[i : i + tok_len]
                tid = self._tok2id.get(seg)
                if tid is not None:
                    out.append(tid)
                    i += tok_len
                    matched = True
                    break
            if matched:
                continue
            ch = text[i]
            tid = self._tok2id.get(ch)
            out.append(tid if tid is not None else 128 + (ord(ch) % (self.vocab_size - 128)))
            i += 1
        return out

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        parts: list[str] = []
        for tid in ids:
            t = int(tid)
            if skip_special_tokens and t == self.eos_token_id:
                continue
            parts.append(self._id2tok.get(t, ""))
        return "".join(parts)

class TiktokenBPEWrapper:
    def __init__(self, enc: Any, name: str = "gpt2") -> None:
        self._enc = enc
        self.name = f"tiktoken:{name}"
        self.vocab_size = int(enc.n_vocab)
        self.eos_token_id = int(enc.eot_token)
        self.pad_token_id = self.eos_token_id

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [int(t) for t in self._enc.encode(text)]

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        arr = [int(t) for t in ids if (not skip_special_tokens) or int(t) != self.eos_token_id]
        return str(self._enc.decode(arr))

    def get_vocab(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for tid in range(self.vocab_size):
            try:
                s = self._enc.decode_single_token_bytes(tid).decode("utf-8")
            except Exception:
                continue
            if s not in out:
                out[s] = tid
        return out

def load_bpe_tokenizer(tokenizer_name: str = "gpt2", *, allow_smoke_fallback: bool = False) -> Any:
    try:
        import transformers

        tok = transformers.AutoTokenizer.from_pretrained(tokenizer_name)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        tok.name = f"transformers:{tokenizer_name}"
        return tok
    except Exception:
        pass
    try:
        import tiktoken

        return TiktokenBPEWrapper(tiktoken.get_encoding(tokenizer_name), name=tokenizer_name)
    except Exception as exc:
        if allow_smoke_fallback:
            return OfflineSmokeBPETokenizer()
        raise RuntimeError(f"Failed to load real BPE tokenizer {tokenizer_name!r} via transformers or tiktoken") from exc

def select_disjoint_single_token_words(tok: Any, n_each: int = 16) -> tuple[list[str], list[str]]:
    seen: list[str] = []
    used: set[str] = set()
    used_ids: set[int] = set()

    def _ok_word(w: str) -> bool:
        if w in used:
            return False
        ids_bare = tok.encode(w, add_special_tokens=False)
        ids_sp = tok.encode(f" {w}", add_special_tokens=False)
        if len(ids_bare) != 1 or len(ids_sp) != 1:
            return False
        return (int(ids_bare[0]) not in used_ids) and (int(ids_sp[0]) not in used_ids)

    for w in SEEN_WORD_CANDIDATES:
        if _ok_word(w):
            seen.append(w)
            used.add(w)
            used_ids.add(int(tok.encode(w, add_special_tokens=False)[0]))
            used_ids.add(int(tok.encode(f" {w}", add_special_tokens=False)[0]))
            if len(seen) >= n_each:
                break

    unseen: list[str] = []
    for w in UNSEEN_WORD_CANDIDATES:
        if _ok_word(w):
            unseen.append(w)
            used.add(w)
            used_ids.add(int(tok.encode(w, add_special_tokens=False)[0]))
            used_ids.add(int(tok.encode(f" {w}", add_special_tokens=False)[0]))
            if len(unseen) >= n_each:
                break

    assert len(seen) == n_each and len(unseen) == n_each and set(seen).isdisjoint(set(unseen))
    return seen, unseen

def _token_ids_sha256(ids: Sequence[int]) -> str:
    if not ids:
        return hashlib.sha256(b"").hexdigest()
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *(int(x) for x in ids))).hexdigest()

class TokenStream:
    def __init__(
        self,
        source_name: str,
        *,
        tokens: Sequence[int] | None = None,
        doc_iter: Iterator[str] | None = None,
        doc_iter_factory: Callable[[], Iterator[str]] | None = None,
        tok: Any = None,
        skip_nonempty_docs: int = 0,
        forbidden_16grams: frozenset[tuple[int, ...]] | None = None,
    ) -> None:
        self.source_name = source_name
        self._tokens = list(tokens) if tokens is not None else None
        self._doc_iter_factory = doc_iter_factory
        self._doc_iter = doc_iter_factory() if doc_iter_factory is not None else doc_iter
        self._tok = tok
        self._skip_nonempty_docs = max(0, int(skip_nonempty_docs))
        self._forbidden_16grams = forbidden_16grams
        self._skipped_initial = False
        self._tail15: list[int] = []
        self._buf: collections.deque[int] = collections.deque()
        self.tokens_consumed = 0
        self.docs_consumed = 0

    def _ensure_initial_skip(self) -> None:
        if self._skipped_initial or self._tokens is not None:
            return
        self._skipped_initial = True
        if self._skip_nonempty_docs <= 0:
            return
        assert self._doc_iter is not None
        skipped = 0
        while skipped < self._skip_nonempty_docs:
            txt = next(self._doc_iter)
            if txt and txt.strip():
                skipped += 1

    def _next_accepted_doc_ids(self) -> list[int]:
        self._ensure_initial_skip()
        assert self._doc_iter is not None and self._tok is not None
        eos_id = int(self._tok.eos_token_id)
        forb = self._forbidden_16grams
        while True:
            txt = next(self._doc_iter)
            if not txt or not txt.strip():
                continue
            ids = [int(t) for t in self._tok.encode(txt, add_special_tokens=False)]
            if not ids:
                continue
            if forb:
                seq_chk = self._tail15 + ids + [eos_id]
                if len(seq_chk) >= 16 and any(tuple(seq_chk[i : i + 16]) in forb for i in range(len(seq_chk) - 15)):
                    continue
            comb = self._tail15 + ids + [eos_id]
            self._tail15 = comb[-15:] if len(comb) > 15 else comb
            return ids

    def reset_to_origin(self) -> None:
        self._buf.clear()
        self._tail15 = []
        self._skipped_initial = False
        self.tokens_consumed = 0
        self.docs_consumed = 0
        if self._tokens is None:
            if self._doc_iter_factory is None:
                raise RuntimeError(f"TokenStream {self.source_name!r} has no doc_iter_factory to reset to origin")
            self._doc_iter = self._doc_iter_factory()

    def clone_at_origin(self) -> TokenStream:
        if self._tokens is not None:
            return TokenStream(self.source_name, tokens=self._tokens, tok=self._tok)
        if self._doc_iter_factory is None:
            raise RuntimeError(f"TokenStream {self.source_name!r} has no doc_iter_factory to clone at origin")
        return TokenStream(
            self.source_name,
            doc_iter_factory=self._doc_iter_factory,
            tok=self._tok,
            skip_nonempty_docs=self._skip_nonempty_docs,
            forbidden_16grams=self._forbidden_16grams,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "tokens_consumed": int(self.tokens_consumed),
            "docs_consumed": int(self.docs_consumed),
            "buf": list(self._buf),
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        target_docs = int(sd.get("docs_consumed", 0))
        if self._tokens is None:
            if self.docs_consumed > target_docs or self._doc_iter is None:
                self.reset_to_origin()
            assert self._doc_iter is not None
            while self.docs_consumed < target_docs:
                self._next_accepted_doc_ids()
                self.docs_consumed += 1
        self._buf = collections.deque(int(x) for x in sd.get("buf", ()))
        self.tokens_consumed = int(sd.get("tokens_consumed", 0))
        self.docs_consumed = target_docs

    def next_chunk(self, length: int, rng: random.Random) -> list[int]:
        if length <= 0:
            return []
        if self._tokens is not None:
            n = len(self._tokens)
            assert n > 1
            if length >= n:
                out: list[int] = []
                while len(out) < length:
                    out.extend(self._tokens)
                self.tokens_consumed += length
                return out[:length]
            s0 = rng.randrange(0, n - length)
            self.tokens_consumed += length
            return list(self._tokens[s0 : s0 + length])
        assert self._doc_iter is not None and self._tok is not None
        eos_id = int(self._tok.eos_token_id)
        while len(self._buf) < length:
            ids = self._next_accepted_doc_ids()
            self._buf.extend(ids)
            self._buf.append(eos_id)
            self.docs_consumed += 1
        out = [self._buf.popleft() for _ in range(length)]
        self.tokens_consumed += length
        return out

def _open_streaming_docs(
    candidates: Sequence[tuple[str, str | None, str | None, tuple[str, ...]]],
) -> tuple[str, Callable[[], Iterator[str]]]:
    global _STREAMING_DATASETS_OPENED
    from datasets import load_dataset

    last_err: Exception | None = None
    for ds_name, cfg_name, data_dir, text_cols in candidates:
        try:
            kwargs: dict[str, Any] = {"split": "train", "streaming": True}
            if data_dir is not None:
                kwargs["data_dir"] = data_dir
            _STREAMING_DATASETS_OPENED = True
            ds = load_dataset(ds_name, cfg_name, **kwargs) if cfg_name is not None else load_dataset(ds_name, **kwargs)
            first = next(iter(ds))
            col = next((c for c in text_cols if c in first and isinstance(first[c], str)), None)
            if col is None:
                continue

            def _make_factory(ds_obj: Any, c_name: str) -> Callable[[], Iterator[str]]:
                def _factory() -> Iterator[str]:
                    for row in iter(ds_obj):
                        yield str(row.get(c_name, ""))

                return _factory

            tag = f"{ds_name}:{cfg_name or data_dir or 'default'}[streaming]"
            return tag, _make_factory(ds, col)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to open streaming corpus from candidates: {[c[0] for c in candidates]}") from last_err

def load_corpora(tok: Any, *, smoke: bool = False, train_corpus: str = "fineweb_code") -> dict[str, Any]:
    import ast, collections as _c, csv, dataclasses, difflib, functools, heapq, html, json as _j, pathlib as _p, pprint, statistics, textwrap, urllib.parse

    py_tr_mods = (ast, _c, dataclasses, difflib, functools, _j, _p, textwrap)
    py_te_mods = (csv, heapq, html, pprint, statistics, urllib.parse)
    py_tr_txt = "\n\n".join(inspect.getsource(m) for m in py_tr_mods)
    py_te_txt = "\n\n".join(inspect.getsource(m) for m in py_te_mods)
    py_tr_ids = [int(t) for t in tok.encode(py_tr_txt, add_special_tokens=False)]
    py_te_ids = [int(t) for t in tok.encode(py_te_txt, add_special_tokens=False)]

    if smoke:
        wt_te_ids = py_te_ids[:16384]
        return {
            "train_corpus": "smoke_local",
            "held_out_eval_only": True,
            "train_prose_source": "smoke_stdlib_train",
            "train_code_source": "smoke_stdlib_train",
            "wt_eval_source": "smoke_stdlib_test_held_out",
            "py_eval_source": "smoke_stdlib_test_held_out",
            "wt_test_sha256": _token_ids_sha256(wt_te_ids),
            "py_test_sha256": _token_ids_sha256(py_te_ids),
            "train_prose": TokenStream("smoke_stdlib_train", tokens=py_tr_ids[:32768]),
            "train_code": TokenStream("smoke_stdlib_train", tokens=py_tr_ids),
            "wt_test": wt_te_ids,
            "py_test": py_te_ids,
        }

    from datasets import load_dataset

    ds_te = None
    wt_eval_source = ""
    for ds_name in ("Salesforce/wikitext", "wikitext"):
        try:
            ds_te = load_dataset(ds_name, "wikitext-103-raw-v1", split="test")
            wt_eval_source = f"{ds_name}:wikitext-103-raw-v1:test[held_out_eval_only]"
            break
        except Exception:
            ds_te = None
    assert ds_te is not None, "WikiText-103 held-out test split failed to load"
    te_buf: list[str] = []
    te_chars = 0
    for row in ds_te:
        t = str(row.get("text", ""))
        if t.strip():
            te_buf.append(t)
            te_chars += len(t)
            if te_chars >= 600_000:
                break
    wt_te_ids = [int(t) for t in tok.encode("\n".join(te_buf), add_special_tokens=False)]

    if train_corpus == "fineweb_code":
        prose_src, prose_it = _open_streaming_docs((
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", None, ("text",)),
            ("HuggingFaceFW/fineweb", "sample-10BT", None, ("text",)),
        ))
        code_src, code_it = _open_streaming_docs((
            ("bigcode/the-stack-smol", None, "data/python", ("content", "code", "text")),
            ("codeparrot/github-code-clean", "Python-all", None, ("code", "content", "text")),
            ("bigcode/starcoderdata", None, "python", ("content", "code", "text")),
            ("Nan-Do/code-search-net-python", None, None, ("code", "original_string", "text")),
            ("iamtarun/python_code_instructions_18k_alpaca", None, None, ("output", "prompt", "text")),
        ))
        n_py_eval_docs = 256
        eos_id = int(tok.eos_token_id)
        py_eval_ids: list[int] = []
        eval_docs_seen = 0
        for txt_e in code_it():
            if not txt_e or not txt_e.strip():
                continue
            eval_docs_seen += 1
            d_ids = [int(t) for t in tok.encode(txt_e, add_special_tokens=False)]
            if d_ids:
                py_eval_ids.extend(d_ids)
                py_eval_ids.append(eos_id)
            if eval_docs_seen >= n_py_eval_docs:
                break
        assert len(py_eval_ids) >= 8192, len(py_eval_ids)
        py_eval_16g = frozenset(tuple(py_eval_ids[i : i + 16]) for i in range(max(0, len(py_eval_ids) - 15)))
        py_eval_src = f"{code_src}:first_{n_py_eval_docs}_docs[held_out_eval_only]"
        return {
            "train_corpus": "fineweb_code",
            "held_out_eval_only": True,
            "train_prose_source": prose_src,
            "train_code_source": f"{code_src}:post_{n_py_eval_docs}_dedup16g",
            "wt_eval_source": wt_eval_source,
            "py_eval_source": py_eval_src,
            "wt_test_sha256": _token_ids_sha256(wt_te_ids),
            "py_test_sha256": _token_ids_sha256(py_eval_ids),
            "train_prose": TokenStream(prose_src, doc_iter_factory=prose_it, tok=tok),
            "train_code": TokenStream(
                f"{code_src}:post_{n_py_eval_docs}_dedup16g",
                doc_iter_factory=code_it,
                tok=tok,
                skip_nonempty_docs=n_py_eval_docs,
                forbidden_16grams=py_eval_16g,
            ),
            "wt_test": wt_te_ids,
            "py_test": py_eval_ids,
        }

    if train_corpus == "local_pilot":
        ds_tr = None
        prose_src = ""
        for ds_name in ("Salesforce/wikitext", "wikitext"):
            try:
                ds_tr = load_dataset(ds_name, "wikitext-103-raw-v1", split="train")
                prose_src = f"{ds_name}:wikitext-103-raw-v1:train[local_pilot_disjoint_from_test]"
                break
            except Exception:
                ds_tr = None
        assert ds_tr is not None
        tr_buf: list[str] = []
        tr_chars = 0
        for row in ds_tr:
            t = str(row.get("text", ""))
            if t.strip():
                tr_buf.append(t)
                tr_chars += len(t)
                if tr_chars >= 2_500_000:
                    break
        wt_tr_ids = [int(t) for t in tok.encode("\n".join(tr_buf), add_special_tokens=False)]
        return {
            "train_corpus": "local_pilot",
            "held_out_eval_only": True,
            "train_prose_source": prose_src,
            "train_code_source": "python_stdlib_train_disjoint",
            "wt_eval_source": wt_eval_source,
            "py_eval_source": "python_stdlib_test_local",
            "wt_test_sha256": _token_ids_sha256(wt_te_ids),
            "py_test_sha256": _token_ids_sha256(py_te_ids),
            "train_prose": TokenStream(prose_src, tokens=wt_tr_ids),
            "train_code": TokenStream("python_stdlib_train_disjoint", tokens=py_tr_ids),
            "wt_test": wt_te_ids,
            "py_test": py_te_ids,
        }

    raise ValueError(f"Unsupported train_corpus: {train_corpus}")

def nested_filler(corpus: Sequence[int], rng: random.Random, length: int, nl_id: int) -> list[int]:
    if length <= 0:
        return []
    margin = max(int(length), min(8192, len(corpus) - 2))
    s0 = rng.randrange(0, max(1, len(corpus) - margin - 1))
    return [nl_id] + list(corpus[s0 : s0 + length]) + [nl_id]

def rope_cs(t: int, hd: int, dev: torch.device, dt: torch.dtype, *, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    h = hd // 2
    inv = 1.0 / (10000.0 ** (torch.arange(0, h, device=dev, dtype=torch.float32) / float(h)))
    ang = torch.outer(torch.arange(int(offset), int(offset) + t, device=dev, dtype=torch.float32), inv)
    return ang.cos().to(dt).view(1, 1, t, h), ang.sin().to(dt).view(1, 1, t, h)

def swa_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, w: int | None) -> torch.Tensor:
    t = q.shape[2]
    if w is None or t <= w:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    outs: list[torch.Tensor] = []
    for st in range(0, t, w):
        en = min(t, st + w)
        ks = max(0, st - w + 1)
        d = torch.arange(st, en, device=q.device).unsqueeze(1) - torch.arange(ks, en, device=q.device).unsqueeze(0)
        allow = (d >= 0) & (d < w)
        mask = torch.zeros((1, 1, en - st, en - ks), device=q.device, dtype=q.dtype)
        mask.masked_fill_(~allow.view(1, 1, en - st, en - ks), float("-inf"))
        outs.append(F.scaled_dot_product_attention(q[:, :, st:en], k[:, :, ks:en], v[:, :, ks:en], attn_mask=mask))
    return torch.cat(outs, dim=2)

def chunk_gated_delta_rule_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    state: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, t, nh, dk = q.shape
    dv = int(v.shape[-1])
    dev = q.device
    c = min(int(chunk_size), max(1, t))
    pad = (c - (t % c)) % c
    if pad > 0:
        z_k = torch.zeros((b, pad, nh, dk), device=dev, dtype=torch.float32)
        z_v = torch.zeros((b, pad, nh, dv), device=dev, dtype=torch.float32)
        q_p = torch.cat((q, z_k), dim=1)
        k_p = torch.cat((k, z_k), dim=1)
        v_p = torch.cat((v, z_v), dim=1)
        a_p = torch.cat((alpha, torch.ones((b, pad, nh), device=dev, dtype=torch.float32)), dim=1)
        b_p = torch.cat((beta, torch.zeros((b, pad, nh), device=dev, dtype=torch.float32)), dim=1)
    else:
        q_p, k_p, v_p, a_p, b_p = q, k, v, alpha, beta

    tp = q_p.shape[1]
    nc = tp // c
    qc = q_p.permute(0, 2, 1, 3).reshape(b, nh, nc, c, dk)
    kc = k_p.permute(0, 2, 1, 3).reshape(b, nh, nc, c, dk)
    vc = v_p.permute(0, 2, 1, 3).reshape(b, nh, nc, c, dv)
    ac = a_p.permute(0, 2, 1).reshape(b, nh, nc, c)
    bc = b_p.permute(0, 2, 1).reshape(b, nh, nc, c)

    g = torch.log(ac.clamp_min(1e-6))
    g_cum = torch.cumsum(g, dim=-1)
    idx = torch.arange(c, device=dev)
    mask_le = idx.unsqueeze(1) >= idx.unsqueeze(0)
    mask_lt = idx.unsqueeze(1) > idx.unsqueeze(0)

    diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
    decay_le = torch.exp(diff.masked_fill(~mask_le, 0.0)) * mask_le.to(torch.float32)
    decay_lt = decay_le * mask_lt.to(torch.float32)

    kk = torch.matmul(kc, kc.transpose(-1, -2))
    eye_c = torch.eye(c, device=dev, dtype=torch.float32).view(1, 1, 1, c, c)
    a_mat = eye_c + (bc.unsqueeze(-1) * decay_lt) * kk

    exp_g = torch.exp(g_cum)
    rhs_w = (bc * exp_g).unsqueeze(-1) * kc
    rhs_u = bc.unsqueeze(-1) * vc
    wu = torch.linalg.solve_triangular(a_mat, torch.cat((rhs_w, rhs_u), dim=-1), upper=False, unitriangular=True)
    w_mat, u_mat = wu[..., :dk], wu[..., dk:]

    m_mat = decay_le * torch.matmul(qc, kc.transpose(-1, -2))
    q_dec = exp_g.unsqueeze(-1) * qc
    g_last = g_cum[..., -1:]
    k_tail = torch.exp((g_last - g_cum).clamp_max(0.0)).unsqueeze(-1) * kc
    exp_chunk = torch.exp(g_last).unsqueeze(-1)

    s_init = torch.zeros((b, nh, dv, dk), device=dev, dtype=torch.float32) if state is None else state.clone()
    if _FUSED_DN_INTERCHUNK is not None and dk == dv:
        s_hist, delta_all, s_cur = _FUSED_DN_INTERCHUNK(u_mat, w_mat, k_tail, exp_chunk, s_init)
    else:
        s_cur = s_init
        s_hist_l: list[torch.Tensor] = []
        delta_l: list[torch.Tensor] = []
        for ci in range(nc):
            s_hist_l.append(s_cur)
            delta_ci = u_mat[:, :, ci] - torch.matmul(w_mat[:, :, ci], s_cur.transpose(-1, -2))
            delta_l.append(delta_ci)
            s_cur = exp_chunk[:, :, ci] * s_cur + torch.matmul(delta_ci.transpose(-1, -2), k_tail[:, :, ci])
        s_hist = torch.stack(s_hist_l, dim=2)
        delta_all = torch.stack(delta_l, dim=2)

    y_all = (
        torch.matmul(q_dec, s_hist.transpose(-1, -2)) + torch.matmul(m_mat, delta_all)
    ).reshape(b, nh, tp, dv)[:, :, :t, :].permute(0, 2, 1, 3).contiguous()
    return y_all, s_cur

class CausalBlock(nn.Module):
    def __init__(self, d: int, nh: int, w: int | None, *, short_conv: bool = False) -> None:
        super().__init__()
        self.nh = nh
        self.hd = d // nh
        self.w = w
        self.short_conv = bool(short_conv)
        dff = ((d * 8) // 3 + 31) // 32 * 32
        self.n1 = nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_conv: nn.Conv1d | None = nn.Conv1d(d, d, kernel_size=4, groups=d) if self.short_conv else None
        self.k_conv: nn.Conv1d | None = nn.Conv1d(d, d, kernel_size=4, groups=d) if self.short_conv else None
        self.o = nn.Linear(d, d, bias=False)
        self.w12 = nn.Linear(d, 2 * dff, bias=False)
        self.w3 = nn.Linear(dff, d, bias=False)

    def state_nbytes(self) -> int:
        if self.w is None:
            return 0
        conv_b = (2 * 3 * self.nh * self.hd * 4) if self.short_conv else 0
        return int(2 * self.nh * max(0, int(self.w) - 1) * self.hd * 2 + conv_b)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        s: torch.Tensor,
        *,
        state: Any = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Any]:
        b, t, d = x.shape
        q_lin, k_lin, v_lin = self.qkv(self.n1(x)).chunk(3, dim=-1)
        cq_past: torch.Tensor | None = None
        ck_past: torch.Tensor | None = None
        if state is not None:
            if len(state) == 4:
                k_past, v_past, cq_past, ck_past = state
            else:
                k_past, v_past = state
        else:
            k_past = v_past = None
        if self.q_conv is not None and self.k_conv is not None:
            qt = q_lin.transpose(1, 2)
            kt = k_lin.transpose(1, 2)
            cq_in = torch.zeros((b, d, 3), device=x.device, dtype=qt.dtype) if cq_past is None else cq_past.to(qt.dtype)
            ck_in = torch.zeros((b, d, 3), device=x.device, dtype=kt.dtype) if ck_past is None else ck_past.to(kt.dtype)
            q_cat = torch.cat((cq_in, qt), dim=2)
            k_cat = torch.cat((ck_in, kt), dim=2)
            next_cq: torch.Tensor | None = q_cat[:, :, -3:].float()
            next_ck: torch.Tensor | None = k_cat[:, :, -3:].float()
            q_lin = F.silu(self.q_conv(q_cat)).transpose(1, 2)
            k_lin = F.silu(self.k_conv(k_cat)).transpose(1, 2)
        else:
            next_cq = next_ck = None
        q = q_lin.view(b, t, self.nh, self.hd).transpose(1, 2)
        k = k_lin.view(b, t, self.nh, self.hd).transpose(1, 2)
        v = v_lin.view(b, t, self.nh, self.hd).transpose(1, 2)
        q_rot = torch.stack((q[..., ::2] * c - q[..., 1::2] * s, q[..., ::2] * s + q[..., 1::2] * c), dim=-1).flatten(-2)
        k_rot = torch.stack((k[..., ::2] * c - k[..., 1::2] * s, k[..., ::2] * s + k[..., 1::2] * c), dim=-1).flatten(-2)
        if state is not None:
            assert k_past is not None and v_past is not None
            k_full = torch.cat((k_past, k_rot), dim=2)
            v_full = torch.cat((v_past, v), dim=2)
            if t == 1:
                if self.w is not None and k_full.shape[2] > self.w:
                    attn_out = F.scaled_dot_product_attention(q_rot, k_full[:, :, -self.w :], v_full[:, :, -self.w :], is_causal=False)
                else:
                    attn_out = F.scaled_dot_product_attention(q_rot, k_full, v_full, is_causal=False)
            else:
                past_len = int(k_past.shape[2])
                q_pos = torch.arange(past_len, past_len + t, device=x.device).unsqueeze(1)
                k_pos = torch.arange(0, past_len + t, device=x.device).unsqueeze(0)
                diff = q_pos - k_pos
                allow = (diff >= 0) if self.w is None else ((diff >= 0) & (diff < self.w))
                mask = torch.zeros((1, 1, t, past_len + t), device=x.device, dtype=q_rot.dtype)
                mask.masked_fill_(~allow.view(1, 1, t, past_len + t), float("-inf"))
                attn_out = F.scaled_dot_product_attention(q_rot, k_full, v_full, attn_mask=mask)
            if self.w is not None:
                keep = max(0, int(self.w) - 1)
                k_next, v_next = (k_full[:, :, -keep:], v_full[:, :, -keep:]) if keep > 0 else (k_full[:, :, :0], v_full[:, :, :0])
            else:
                k_next, v_next = k_full, v_full
            next_state: Any = (k_next, v_next, next_cq, next_ck) if self.short_conv else (k_next, v_next)
        else:
            attn_out = swa_sdpa(q_rot, k_rot, v, self.w)
            if use_cache:
                if self.w is not None:
                    keep = max(0, int(self.w) - 1)
                    k_next, v_next = (k_rot[:, :, -keep:], v[:, :, -keep:]) if keep > 0 else (k_rot[:, :, :0], v[:, :, :0])
                else:
                    k_next, v_next = k_rot, v
                next_state = (k_next, v_next, next_cq, next_ck) if self.short_conv else (k_next, v_next)
            else:
                next_state = None
        x = x + self.o(attn_out.transpose(1, 2).contiguous().view(b, t, d))
        a, g = self.w12(self.n2(x)).chunk(2, dim=-1)
        return x + self.w3(F.silu(a) * g), next_state

def path_causal_attn_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
    *,
    return_k_tilde: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    _, _, t, hd = q.shape
    dev = q.device
    eye = torch.eye(t, device=dev, dtype=torch.float32).view(1, 1, t, t)
    l_mat = eye + torch.tril(beta * torch.matmul(w, w.transpose(-1, -2)), diagonal=-1)
    qw_caus = torch.tril(torch.matmul(q, w.transpose(-1, -2)))
    u_mat = torch.linalg.solve_triangular(
        l_mat.transpose(-1, -2), qw_caus.transpose(-1, -2), upper=True, unitriangular=True
    ).transpose(-1, -2)
    wk_strict = torch.tril(beta * torch.matmul(w, k.transpose(-1, -2)), diagonal=-1)
    scores = (torch.matmul(q, k.transpose(-1, -2)) - torch.matmul(u_mat, wk_strict)) / math.sqrt(float(hd))
    causal_mask = torch.triu(torch.ones((t, t), device=dev, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal_mask.view(1, 1, t, t), float("-inf"))
    out = torch.matmul(F.softmax(scores, dim=-1), v)
    if not return_k_tilde:
        return out, None
    c_mat = torch.linalg.solve_triangular(l_mat, wk_strict, upper=False, unitriangular=True)
    k_tilde = k - torch.matmul(c_mat.transpose(-1, -2), w)
    return out, k_tilde

def path_causal_attn_sequential(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, nh, t, hd = q.shape
    dev = q.device
    k_hist: list[torch.Tensor] = []
    outs: list[torch.Tensor] = []
    inv_sqrt = 1.0 / math.sqrt(float(hd))
    for ti in range(t):
        wt = w[:, :, ti : ti + 1, :]
        bt = beta[:, :, ti : ti + 1, :]
        if k_hist:
            kp = torch.cat(k_hist, dim=2)
            proj = torch.matmul(kp, wt.transpose(-1, -2))
            kp = kp - (bt * proj) * wt
            k_cur = torch.cat((kp, k[:, :, ti : ti + 1, :]), dim=2)
        else:
            k_cur = k[:, :, ti : ti + 1, :]
        k_hist = [k_cur]
        qt = q[:, :, ti : ti + 1, :]
        sc = torch.matmul(qt, k_cur.transpose(-1, -2)) * inv_sqrt
        outs.append(torch.matmul(F.softmax(sc, dim=-1), v[:, :, : ti + 1, :]))
    return torch.cat(outs, dim=2), (k_hist[0] if k_hist else torch.zeros((b, nh, 0, hd), device=dev, dtype=torch.float32))

class PaTHBlock(nn.Module):
    def __init__(self, d: int, nh: int) -> None:
        super().__init__()
        self.d = int(d)
        self.nh = int(nh)
        self.hd = d // nh
        dff = ((d * 8) // 3 + 31) // 32 * 32
        self.n1 = nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.w_proj = nn.Linear(d, d, bias=False)
        self.w_conv = nn.Conv1d(d, d, kernel_size=4, groups=d, bias=True)
        self.beta_proj = nn.Linear(d, nh, bias=True)
        nn.init.normal_(self.beta_proj.weight, std=0.02)
        self.beta_proj.bias.data.fill_(-1.0)
        self.o = nn.Linear(d, d, bias=False)
        self.w12 = nn.Linear(d, 2 * dff, bias=False)
        self.w3 = nn.Linear(dff, d, bias=False)

    def _project(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        xn = self.n1(x)
        q_raw, k_raw, v_raw = self.qkv(xn).chunk(3, dim=-1)
        wt_in = self.w_proj(xn).transpose(1, 2)
        c_in = torch.zeros((b, self.d, 3), device=x.device, dtype=wt_in.dtype) if conv_state is None else conv_state.to(wt_in.dtype)
        w_cat = torch.cat((c_in, wt_in), dim=2)
        next_conv = w_cat[:, :, -3:].float()
        w_raw = F.silu(self.w_conv(w_cat)).transpose(1, 2)
        l2 = lambda z: z * torch.rsqrt((z * z).sum(dim=-1, keepdim=True) + 1e-6)
        q = q_raw.float().view(b, t, self.nh, self.hd).transpose(1, 2)
        k = k_raw.float().view(b, t, self.nh, self.hd).transpose(1, 2)
        v = v_raw.float().view(b, t, self.nh, self.hd).transpose(1, 2)
        w = l2(w_raw.float().view(b, t, self.nh, self.hd).transpose(1, 2))
        beta = (2.0 * torch.sigmoid(self.beta_proj(xn).float())).transpose(1, 2).unsqueeze(-1)
        return q, k, v, w, beta, next_conv

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        s: torch.Tensor,
        *,
        state: Any = None,
        use_cache: bool = False,
        force_sequential: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        del c, s
        b, t, d = x.shape
        k_past, v_past, conv_past = (state if state is not None else (None, None, None))
        q, k, v, w, beta, next_conv = self._project(x, conv_state=conv_past)
        if state is not None and k_past is not None and v_past is not None:
            if t == 1:
                proj = torch.matmul(k_past, w.transpose(-1, -2))
                k_past_rot = k_past - (beta * proj) * w
                k_full = torch.cat((k_past_rot, k), dim=2)
                v_full = torch.cat((v_past, v), dim=2)
                sc = torch.matmul(q, k_full.transpose(-1, -2)) / math.sqrt(float(self.hd))
                attn_out = torch.matmul(F.softmax(sc, dim=-1), v_full)
                next_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = (k_full, v_full, next_conv)
            else:
                eye = torch.eye(t, device=x.device, dtype=torch.float32).view(1, 1, t, t)
                l_mat = eye + torch.tril(beta * torch.matmul(w, w.transpose(-1, -2)), diagonal=-1)
                qw_caus = torch.tril(torch.matmul(q, w.transpose(-1, -2)))
                u_mat = torch.linalg.solve_triangular(
                    l_mat.transpose(-1, -2), qw_caus.transpose(-1, -2), upper=True, unitriangular=True
                ).transpose(-1, -2)
                wp = beta * torch.matmul(w, k_past.transpose(-1, -2))
                wk_strict = torch.tril(beta * torch.matmul(w, k.transpose(-1, -2)), diagonal=-1)
                inv_s = 1.0 / math.sqrt(float(self.hd))
                sc_past = (torch.matmul(q, k_past.transpose(-1, -2)) - torch.matmul(u_mat, wp)) * inv_s
                sc_cur = (torch.matmul(q, k.transpose(-1, -2)) - torch.matmul(u_mat, wk_strict)) * inv_s
                cm = torch.triu(torch.ones((t, t), device=x.device, dtype=torch.bool), diagonal=1)
                sc_cur = sc_cur.masked_fill(cm.view(1, 1, t, t), float("-inf"))
                v_full = torch.cat((v_past, v), dim=2)
                attn_out = torch.matmul(F.softmax(torch.cat((sc_past, sc_cur), dim=-1), dim=-1), v_full)
                c_past = torch.linalg.solve_triangular(l_mat, wp, upper=False, unitriangular=True)
                c_cur = torch.linalg.solve_triangular(l_mat, wk_strict, upper=False, unitriangular=True)
                k_full = torch.cat((k_past - torch.matmul(c_past.transpose(-1, -2), w), k - torch.matmul(c_cur.transpose(-1, -2), w)), dim=2)
                next_state = (k_full, v_full, next_conv)
        elif force_sequential:
            attn_out, k_tilde = path_causal_attn_sequential(q, k, v, w, beta)
            next_state = (k_tilde, v, next_conv) if use_cache else None
        else:
            used_fla = False
            if _FLA_PATH_ATTN is not None and x.is_cuda and (not use_cache):
                try:
                    y_fla, _ = _FLA_PATH_ATTN(
                        q=q.transpose(1, 2).contiguous(),
                        k=k.transpose(1, 2).contiguous(),
                        v=v.transpose(1, 2).contiguous(),
                        w=w.transpose(1, 2).contiguous(),
                        beta=beta.squeeze(-1).transpose(1, 2).contiguous(),
                    )
                    attn_out = y_fla.transpose(1, 2)
                    k_tilde = None
                    used_fla = True
                except Exception:
                    used_fla = False
            if not used_fla:
                attn_out, k_tilde = path_causal_attn_wy(q, k, v, w, beta, return_k_tilde=use_cache)
            next_state = (k_tilde, v, next_conv) if (use_cache and k_tilde is not None) else None
        x = x + self.o(attn_out.transpose(1, 2).contiguous().view(b, t, d).to(x.dtype))
        a, g = self.w12(self.n2(x)).chunk(2, dim=-1)
        return x + self.w3(F.silu(a) * g), next_state

class GatedDeltaNetLayer(nn.Module):
    def __init__(self, d: int, nh: int = 4, dk: int = 32, chunk_size: int = 64) -> None:
        super().__init__()
        self.d = int(d)
        self.nh = int(nh)
        self.dk = int(dk)
        self.chunk_size = int(chunk_size)
        dim = nh * dk
        self.norm = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * dim, bias=False)
        self.qkv_conv = nn.Conv1d(3 * dim, 3 * dim, kernel_size=4, groups=3 * dim, bias=True)
        self.ab = nn.Linear(d, 2 * nh, bias=True)
        nn.init.normal_(self.ab.weight, std=0.02)
        self.ab.bias.data[:nh].fill_(4.0)
        self.ab.bias.data[nh:].fill_(-1.0)
        self.o = nn.Linear(dim, d, bias=False)
        nn.init.normal_(self.o.weight, std=0.02)

    def state_nbytes(self) -> int:
        return int(self.nh * self.dk * self.dk * 4 + 3 * self.nh * self.dk * 3 * 4)

    @staticmethod
    def _unpack_state(state: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if state is None:
            return None, None
        if isinstance(state, tuple):
            return state[0], state[1]
        return state, None

    def _project(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        xn = self.norm(x)
        qkv_t = self.qkv(xn).transpose(1, 2)
        c_in = torch.zeros((b, qkv_t.shape[1], 3), device=x.device, dtype=qkv_t.dtype) if conv_state is None else conv_state.to(qkv_t.dtype)
        qkv_cat = torch.cat((c_in, qkv_t), dim=2)
        next_conv = qkv_cat[:, :, -3:].float()
        qkv_c = F.silu(self.qkv_conv(qkv_cat)).transpose(1, 2)
        q_raw, k_raw, v_raw = qkv_c.chunk(3, dim=-1)
        l2 = lambda z: z * torch.rsqrt((z * z).sum(dim=-1, keepdim=True) + 1e-6)
        q = l2(q_raw.float().view(b, t, self.nh, self.dk))
        k = l2(k_raw.float().view(b, t, self.nh, self.dk))
        v = v_raw.float().view(b, t, self.nh, self.dk)
        ab = self.ab(xn).float()
        alpha = torch.sigmoid(ab[..., : self.nh])
        beta = torch.sigmoid(ab[..., self.nh :])
        return q, k, v, alpha, beta, next_conv

    def forward_sequential(self, x: torch.Tensor, *, state: Any = None) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, _ = x.shape
        s_prev, c_prev = self._unpack_state(state)
        q, k, v, alpha, beta, next_conv = self._project(x, conv_state=c_prev)
        s_mat = torch.zeros((b, self.nh, self.dk, self.dk), device=x.device, dtype=torch.float32) if s_prev is None else s_prev.clone()
        ys: list[torch.Tensor] = []
        for ti in range(t):
            kt, vt, qt = k[:, ti], v[:, ti], q[:, ti]
            at = alpha[:, ti].view(b, self.nh, 1, 1)
            bt = beta[:, ti].view(b, self.nh, 1)
            s_dec = at * s_mat
            pred = torch.matmul(s_dec, kt.unsqueeze(-1)).squeeze(-1)
            delta = bt * (vt - pred)
            s_mat = s_dec + delta.unsqueeze(-1) * kt.unsqueeze(-2)
            ys.append(torch.matmul(s_mat, qt.unsqueeze(-1)).squeeze(-1))
        y_seq = torch.stack(ys, dim=1).reshape(b, t, self.nh * self.dk)
        return x + self.o(y_seq.to(x.dtype)), (s_mat, next_conv)

    def forward(self, x: torch.Tensor, *, state: Any = None, force_sequential: bool = False) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if force_sequential or x.shape[1] == 1:
            return self.forward_sequential(x, state=state)
        b, t, _ = x.shape
        s_prev, c_prev = self._unpack_state(state)
        q, k, v, alpha, beta, next_conv = self._project(x, conv_state=c_prev)
        if _FLA_CHUNK_GDN is not None and x.is_cuda:
            try:
                g_log = torch.log(alpha.clamp_min(1e-6))
                y_fla, s_fla = _FLA_CHUNK_GDN(
                    q=q, k=k, v=v, g=g_log, beta=beta,
                    scale=1.0, initial_state=(s_prev.transpose(-1, -2).contiguous() if s_prev is not None else None),
                    output_final_state=True,
                )
                return x + self.o(y_fla.reshape(b, t, self.nh * self.dk).to(x.dtype)), (s_fla.transpose(-1, -2).contiguous(), next_conv)
            except Exception:
                pass
        y_wy, s_mat = chunk_gated_delta_rule_wy(q, k, v, alpha, beta, state=s_prev, chunk_size=self.chunk_size)
        return x + self.o(y_wy.reshape(b, t, self.nh * self.dk).to(x.dtype)), (s_mat, next_conv)

class DeltaProduct2Layer(nn.Module):
    def __init__(self, d: int, nh: int = 12, dk: int = 64, chunk_size: int = 64) -> None:
        super().__init__()
        self.d = int(d)
        self.nh = int(nh)
        self.dk = int(dk)
        self.chunk_size = int(chunk_size)
        dim = nh * dk
        self.norm = nn.RMSNorm(d)
        self.qkv2 = nn.Linear(d, 5 * dim, bias=False)
        self.qkv2_conv = nn.Conv1d(5 * dim, 5 * dim, kernel_size=4, groups=5 * dim, bias=True)
        self.ab2 = nn.Linear(d, 3 * nh, bias=True)
        nn.init.normal_(self.ab2.weight, std=0.02)
        self.ab2.bias.data[:nh].fill_(4.0)
        self.ab2.bias.data[nh : 2 * nh].fill_(-1.0)
        self.ab2.bias.data[2 * nh :].fill_(-1.0)
        self.o = nn.Linear(dim, d, bias=False)
        nn.init.normal_(self.o.weight, std=0.02)

    def state_nbytes(self) -> int:
        return int(self.nh * self.dk * self.dk * 4 + 5 * self.nh * self.dk * 3 * 4)

    @staticmethod
    def _unpack_state(state: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if state is None:
            return None, None
        if isinstance(state, tuple):
            return state[0], state[1]
        return state, None

    def _project(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        xn = self.norm(x)
        qkv2_t = self.qkv2(xn).transpose(1, 2)
        c_in = torch.zeros((b, qkv2_t.shape[1], 3), device=x.device, dtype=qkv2_t.dtype) if conv_state is None else conv_state.to(qkv2_t.dtype)
        qkv2_cat = torch.cat((c_in, qkv2_t), dim=2)
        next_conv = qkv2_cat[:, :, -3:].float()
        qkv2_c = F.silu(self.qkv2_conv(qkv2_cat)).transpose(1, 2)
        q_raw, k1_raw, v1_raw, k2_raw, v2_raw = qkv2_c.chunk(5, dim=-1)
        l2 = lambda z: z * torch.rsqrt((z * z).sum(dim=-1, keepdim=True) + 1e-6)
        q = l2(q_raw.float().view(b, t, self.nh, self.dk))
        k1 = l2(k1_raw.float().view(b, t, self.nh, self.dk))
        v1 = v1_raw.float().view(b, t, self.nh, self.dk)
        k2 = l2(k2_raw.float().view(b, t, self.nh, self.dk))
        v2 = v2_raw.float().view(b, t, self.nh, self.dk)
        ab = self.ab2(xn).float()
        alpha = torch.sigmoid(ab[..., : self.nh])
        beta1 = 2.0 * torch.sigmoid(ab[..., self.nh : 2 * self.nh])
        beta2 = 2.0 * torch.sigmoid(ab[..., 2 * self.nh :])
        return q, k1, v1, k2, v2, alpha, beta1, beta2, next_conv

    def forward_sequential(self, x: torch.Tensor, *, state: Any = None) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, _ = x.shape
        s_prev, c_prev = self._unpack_state(state)
        q, k1, v1, k2, v2, alpha, beta1, beta2, next_conv = self._project(x, conv_state=c_prev)
        s_mat = torch.zeros((b, self.nh, self.dk, self.dk), device=x.device, dtype=torch.float32) if s_prev is None else s_prev.clone()
        ys: list[torch.Tensor] = []
        for ti in range(t):
            at = alpha[:, ti].view(b, self.nh, 1, 1)
            b1 = beta1[:, ti].view(b, self.nh, 1)
            b2 = beta2[:, ti].view(b, self.nh, 1)
            k1t, v1t, k2t, v2t, qt = k1[:, ti], v1[:, ti], k2[:, ti], v2[:, ti], q[:, ti]
            s_dec = at * s_mat
            p1 = torch.matmul(s_dec, k1t.unsqueeze(-1)).squeeze(-1)
            s_mid = s_dec + (b1 * (v1t - p1)).unsqueeze(-1) * k1t.unsqueeze(-2)
            p2 = torch.matmul(s_mid, k2t.unsqueeze(-1)).squeeze(-1)
            s_mat = s_mid + (b2 * (v2t - p2)).unsqueeze(-1) * k2t.unsqueeze(-2)
            ys.append(torch.matmul(s_mat, qt.unsqueeze(-1)).squeeze(-1))
        y_seq = torch.stack(ys, dim=1).reshape(b, t, self.nh * self.dk)
        return x + self.o(y_seq.to(x.dtype)), (s_mat, next_conv)

    def forward(self, x: torch.Tensor, *, state: Any = None, force_sequential: bool = False) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if force_sequential or x.shape[1] == 1:
            return self.forward_sequential(x, state=state)
        b, t, _ = x.shape
        s_prev, c_prev = self._unpack_state(state)
        q, k1, v1, k2, v2, alpha, beta1, beta2, next_conv = self._project(x, conv_state=c_prev)
        q2 = torch.stack((q, q), dim=2).reshape(b, 2 * t, self.nh, self.dk)
        k2i = torch.stack((k1, k2), dim=2).reshape(b, 2 * t, self.nh, self.dk)
        v2i = torch.stack((v1, v2), dim=2).reshape(b, 2 * t, self.nh, self.dk)
        a2i = torch.stack((alpha, torch.ones_like(alpha)), dim=2).reshape(b, 2 * t, self.nh)
        b2i = torch.stack((beta1, beta2), dim=2).reshape(b, 2 * t, self.nh)
        y2, s_mat = chunk_gated_delta_rule_wy(q2, k2i, v2i, a2i, b2i, state=s_prev, chunk_size=self.chunk_size)
        y_seq = y2[:, 1::2].reshape(b, t, self.nh * self.dk)
        return x + self.o(y_seq.to(x.dtype)), (s_mat, next_conv)

class DeltaStackLayer(nn.Module):
    def __init__(
        self,
        d: int,
        nh: int = 4,
        dk: int = 32,
        *,
        stack_size: int = 16,
        chunk_size: int = 64,
        allow_neg_eigval: bool = True,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.nh = int(nh)
        self.dk = int(dk)
        self.stack_size = int(stack_size)
        self.chunk_size = int(chunk_size)
        self.allow_neg_eigval = bool(allow_neg_eigval)
        dim = self.nh * self.dk
        self.norm = nn.RMSNorm(self.d)
        self.q_proj = nn.Linear(self.d, dim, bias=False)
        self.k_proj = nn.Linear(self.d, dim, bias=False)
        self.v_proj = nn.Linear(self.d, dim, bias=False)
        self.q_conv = nn.Conv1d(dim, dim, kernel_size=4, groups=dim, bias=True)
        self.k_conv = nn.Conv1d(dim, dim, kernel_size=4, groups=dim, bias=True)
        self.v_conv = nn.Conv1d(dim, dim, kernel_size=4, groups=dim, bias=True)
        self.b_proj = nn.Linear(self.d, self.nh, bias=True)
        nn.init.normal_(self.b_proj.weight, std=0.02)
        self.b_proj.bias.data.fill_(-1.0)
        self.action_proj = nn.Linear(self.d, self.nh * 3, bias=True)
        nn.init.normal_(self.action_proj.weight, std=0.02)
        self.action_proj.bias.data.zero_()
        self.stack_kappa = nn.Parameter(torch.full((self.nh,), math.log(math.expm1(2.0)), dtype=torch.float32))
        self.o_norm = nn.RMSNorm(self.dk)
        self.o_proj = nn.Linear(dim, self.d, bias=False)
        nn.init.normal_(self.o_proj.weight, std=0.02)

    def state_nbytes(self) -> int:
        return int(
            self.nh * self.dk * self.dk * 4
            + self.nh * self.dk * self.stack_size * 4
            + 3 * self.nh * self.dk * 3 * 4
            + self.nh * 8
            + self.nh * self.dk * 4
        )

    @staticmethod
    def _conv_silu(
        x_in: torch.Tensor,
        conv: nn.Conv1d,
        conv_state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = int(x_in.shape[0])
        xt = x_in.transpose(1, 2)
        c_in = torch.zeros((b, xt.shape[1], 3), device=xt.device, dtype=xt.dtype) if conv_state is None else conv_state.to(xt.dtype)
        x_cat = torch.cat((c_in, xt), dim=2)
        next_c = x_cat[:, :, -3:].float()
        y = F.silu(conv(x_cat)).transpose(1, 2)
        return y, next_c

    @staticmethod
    def _delta_rule_seq(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, nh, dk = q.shape
        dv = int(v.shape[-1])
        s_mat = torch.zeros((b, nh, dv, dk), device=q.device, dtype=torch.float32) if state is None else state.clone()
        ys: list[torch.Tensor] = []
        for ti in range(t):
            kt, vt, qt = k[:, ti], v[:, ti], q[:, ti]
            bt = beta[:, ti].view(b, nh, 1)
            pred = torch.matmul(s_mat, kt.unsqueeze(-1)).squeeze(-1)
            delta = bt * (vt - pred)
            s_mat = s_mat + delta.unsqueeze(-1) * kt.unsqueeze(-2)
            ys.append(torch.matmul(s_mat, qt.unsqueeze(-1)).squeeze(-1))
        return torch.stack(ys, dim=1), s_mat

    def forward(
        self,
        x: torch.Tensor,
        *,
        state: Any = None,
        force_sequential: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        b, t, _ = x.shape
        dev = x.device
        s_main_prev = state["S_main"] if isinstance(state, dict) and "S_main" in state else None
        s_stack_prev = state["S_stack"] if isinstance(state, dict) and "S_stack" in state else None
        ptr_prev = state["ptr"] if isinstance(state, dict) and "ptr" in state else None
        prev_stack_out = state["prev_stack_out"] if isinstance(state, dict) and "prev_stack_out" in state else None
        cq_prev = state["conv_q"] if isinstance(state, dict) and "conv_q" in state else None
        ck_prev = state["conv_k"] if isinstance(state, dict) and "conv_k" in state else None
        cv_prev = state["conv_v"] if isinstance(state, dict) and "conv_v" in state else None

        xn = self.norm(x)
        q_raw, next_cq = self._conv_silu(self.q_proj(xn), self.q_conv, cq_prev)
        k_raw, next_ck = self._conv_silu(self.k_proj(xn), self.k_conv, ck_prev)
        v_raw, next_cv = self._conv_silu(self.v_proj(xn), self.v_conv, cv_prev)
        l2 = lambda z: z * torch.rsqrt((z * z).sum(dim=-1, keepdim=True) + 1e-6)
        q = l2(q_raw.float().view(b, t, self.nh, self.dk))
        k = l2(k_raw.float().view(b, t, self.nh, self.dk))
        v = v_raw.float().view(b, t, self.nh, self.dk)

        beta = torch.sigmoid(self.b_proj(xn).float())
        if self.allow_neg_eigval:
            beta = beta * 2.0

        action_probs = F.softmax(self.action_proj(xn).float().view(b, t, self.nh, 3), dim=-1)
        push_prob = action_probs[..., 0]
        pop_prob = action_probs[..., 1]
        delta_ptr = push_prob - pop_prob

        ptr_dt = torch.float32 if dev.type == "mps" else torch.float64
        prev_ptr_f64 = (
            torch.zeros((b, self.nh), device=dev, dtype=ptr_dt)
            if ptr_prev is None
            else ptr_prev.to(device=dev, dtype=ptr_dt)
        )
        ptr_raw_f64 = prev_ptr_f64.unsqueeze(1) + torch.cumsum(delta_ptr.to(ptr_dt), dim=1)
        new_ptr_raw = ptr_raw_f64[:, -1]
        max_pos = float(self.stack_size - 1)
        ptr_curr = ptr_raw_f64.float().clamp(0.0, max_pos)
        ptr_prev_clamped = prev_ptr_f64.float().clamp(0.0, max_pos).unsqueeze(1)

        slots = torch.arange(self.stack_size, device=dev, dtype=torch.float32).view(1, 1, 1, self.stack_size)
        kappa = F.softplus(self.stack_kappa.float()).view(1, 1, self.nh, 1)
        k_push = F.softmax(-kappa * (slots - ptr_curr.unsqueeze(-1)).abs(), dim=-1)
        k_prev_0 = F.softmax(-kappa * (slots - ptr_prev_clamped.unsqueeze(-1)).abs(), dim=-1)
        k_pop = torch.cat((k_prev_0, k_push[:, :-1]), dim=1) if t > 1 else k_prev_0

        k_2x = torch.stack((k_pop, k_push), dim=2).reshape(b, 2 * t, self.nh, self.stack_size)
        v_2x = torch.stack((torch.zeros_like(v), v), dim=2).reshape(b, 2 * t, self.nh, self.dk)
        beta_2x = torch.stack((pop_prob, push_prob), dim=2).reshape(b, 2 * t, self.nh)
        if force_sequential or t == 1:
            stack_out_2x, s_stack = self._delta_rule_seq(k_2x, k_2x, v_2x, beta_2x, s_stack_prev)
        else:
            alpha_2x = torch.ones((b, 2 * t, self.nh), device=dev, dtype=torch.float32)
            stack_out_2x, s_stack = chunk_gated_delta_rule_wy(
                k_2x, k_2x, v_2x, alpha_2x, beta_2x, state=s_stack_prev, chunk_size=self.chunk_size,
            )

        stack_push_out = stack_out_2x[:, 1::2]
        prev_so = (
            torch.zeros((b, 1, self.nh, self.dk), device=dev, dtype=torch.float32)
            if prev_stack_out is None
            else prev_stack_out.to(device=dev, dtype=torch.float32)
        )
        stack_read = torch.cat((prev_so, stack_push_out[:, :-1]), dim=1) if t > 1 else prev_so
        next_stack_out = stack_push_out[:, -1:].contiguous()
        v_aug = v - stack_read

        if force_sequential or t == 1:
            y_main, s_main = self._delta_rule_seq(q, k, v_aug, beta, s_main_prev)
        else:
            alpha_1x = torch.ones((b, t, self.nh), device=dev, dtype=torch.float32)
            y_main, s_main = chunk_gated_delta_rule_wy(
                q, k, v_aug, alpha_1x, beta, state=s_main_prev, chunk_size=self.chunk_size,
            )

        y_norm = self.o_norm(y_main.to(self.o_norm.weight.dtype)).reshape(b, t, self.nh * self.dk)
        next_state: dict[str, torch.Tensor] = {
            "S_main": s_main,
            "S_stack": s_stack,
            "ptr": new_ptr_raw,
            "prev_stack_out": next_stack_out,
            "conv_q": next_cq,
            "conv_k": next_ck,
            "conv_v": next_cv,
        }
        return x + self.o_proj(y_norm.to(x.dtype)), next_state

class RecurrentMixerBlock(nn.Module):
    def __init__(self, d: int, nh: int, mixer_kind: str, chunk_size: int = 64, *, dk: int | None = None) -> None:
        super().__init__()
        self.mixer_kind = mixer_kind
        dk_use = (d // nh) if dk is None else int(dk)
        self.mixer: GatedDeltaNetLayer | DeltaProduct2Layer | DeltaStackLayer = (
            DeltaProduct2Layer(d, nh=nh, dk=dk_use, chunk_size=chunk_size)
            if mixer_kind == "deltaproduct2"
            else (
                DeltaStackLayer(d, nh=nh, dk=dk_use, chunk_size=chunk_size)
                if mixer_kind == "deltastack"
                else GatedDeltaNetLayer(d, nh=nh, dk=dk_use, chunk_size=chunk_size)
            )
        )
        dff = ((d * 8) // 3 + 31) // 32 * 32
        self.n2 = nn.RMSNorm(d)
        self.w12 = nn.Linear(d, 2 * dff, bias=False)
        self.w3 = nn.Linear(dff, d, bias=False)

    def state_nbytes(self) -> int:
        return self.mixer.state_nbytes()

    def apply_ffn(self, x: torch.Tensor) -> torch.Tensor:
        a, g = self.w12(self.n2(x)).chunk(2, dim=-1)
        return x + self.w3(F.silu(a) * g)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        s: torch.Tensor,
        *,
        state: Any = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        del c, s, use_cache
        x, ns = self.mixer(x, state=state)
        return self.apply_ffn(x), ns

class FeedForwardOnlyBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        dff = ((d * 8) // 3 + 31) // 32 * 32
        self.n2 = nn.RMSNorm(d)
        self.w12 = nn.Linear(d, 2 * dff, bias=False)
        self.w3 = nn.Linear(dff, d, bias=False)

    def state_nbytes(self) -> int:
        return 0

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        s: torch.Tensor,
        *,
        state: Any = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, None]:
        del c, s, state, use_cache
        a, g = self.w12(self.n2(x)).chunk(2, dim=-1)
        return x + self.w3(F.silu(a) * g), None

def _compact_per_row_indices(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    b, t = mask.shape
    dev = mask.device
    counts = mask.sum(dim=1)
    k_max = int(counts.max().item())
    if k_max == 0:
        return torch.zeros((b, 0), device=dev, dtype=torch.long), torch.zeros((b, 0), device=dev, dtype=torch.bool), 0
    pos = mask.long().cumsum(dim=1) - 1
    idx_out = torch.full((b, k_max), t, device=dev, dtype=torch.long)
    valid_out = torch.zeros((b, k_max), device=dev, dtype=torch.bool)
    nz = mask.nonzero(as_tuple=False)
    b_nz, t_nz = nz[:, 0], nz[:, 1]
    k_nz = pos[b_nz, t_nz]
    idx_out[b_nz, k_nz] = t_nz
    valid_out[b_nz, k_nz] = True
    return idx_out, valid_out, k_max

def _causal_chunked_topk_mask(act: torch.Tensor, k_top: int) -> torch.Tensor:
    b, t = act.shape
    n_t = torch.arange(1, t + 1, device=act.device, dtype=act.dtype).unsqueeze(0)
    mu_t = act.cumsum(dim=1) / n_t
    var_t = ((act * act).cumsum(dim=1) / n_t - mu_t * mu_t).clamp_min(1e-8)
    raw_m = act > (mu_t + 0.5 * var_t.sqrt())
    raw_m[:, 0] = True
    n_ch = max(1, min(4, int(k_top), t))
    base_k = max(1, int(k_top) // n_ch)
    rem_k = max(0, int(k_top) - base_k * n_ch)
    parts: list[torch.Tensor] = []
    for ci in range(n_ch):
        c0 = (ci * t) // n_ch
        c1 = ((ci + 1) * t) // n_ch
        if c1 <= c0:
            continue
        kc = base_k + (1 if ci < rem_k else 0)
        rc = raw_m[:, c0:c1]
        parts.append(rc & (rc.long().cumsum(dim=1) <= kc))
    return torch.cat(parts, dim=1)

def _ca_read_ku(
    q_win: torch.Tensor,
    ku: torch.Tensor,
    vb: torch.Tensor,
    occ: torch.Tensor,
    sc: torch.Tensor,
    nullc: torch.Tensor,
    rec_bias: torch.Tensor | None = None,
    occ_thresh: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_lags = int(q_win.shape[-2])
    ns = int(ku.shape[-2])
    sr = torch.matmul(q_win, ku.transpose(-1, -2))
    if rec_bias is not None:
        sr = sr + rec_bias
    lg = torch.where(occ.unsqueeze(-2) > occ_thresh, sr * sc, torch.full_like(sr, -100.0)).flatten(-2)
    nc = nullc.unsqueeze(1) if lg.ndim == 3 else nullc
    lm = torch.maximum(lg.max(dim=-1, keepdim=True).values, nc)
    ex = torch.exp(lg - lm)
    probs = ex / (ex.sum(dim=-1, keepdim=True) + torch.exp(nc - lm))
    ar = probs.unflatten(-1, (n_lags, ns)).sum(dim=-2)
    return (ar.unsqueeze(-1) * vb).sum(dim=-2), ar

def _ca_read(
    q_win: torch.Tensor,
    kb: torch.Tensor,
    vb: torch.Tensor,
    occ: torch.Tensor,
    sc: torch.Tensor,
    nullc: torch.Tensor,
    rec_bias: torch.Tensor | None = None,
    occ_thresh: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    ku = kb / kb.detach().norm(dim=-1, keepdim=True).clamp_min(0.1)
    return _ca_read_ku(q_win, ku, vb, occ, sc, nullc, rec_bias=rec_bias, occ_thresh=occ_thresh)

def _ca_read_occ_weighted(
    q_win: torch.Tensor,
    kb: torch.Tensor,
    vb: torch.Tensor,
    occ: torch.Tensor,
    sc: torch.Tensor,
    nullc: torch.Tensor,
    rec_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    ku = kb / kb.detach().norm(dim=-1, keepdim=True).clamp_min(0.1)
    sr = torch.matmul(q_win, ku.transpose(-1, -2))
    if rec_bias is not None:
        sr = sr + rec_bias
    sr_sc = sr * sc
    lm = torch.maximum(sr_sc.flatten(-2).max(dim=-1, keepdim=True).values, nullc)
    ex = torch.exp(sr_sc - lm.unsqueeze(-1))
    e_s = ex.sum(dim=-2)
    e_0 = torch.exp(nullc - lm)
    s_part = (occ * e_s).sum(dim=-1, keepdim=True) + e_0
    denom_s = (1.0 - occ) * e_s + s_part
    w_read = e_s / denom_s
    return (w_read.unsqueeze(-1) * vb).sum(dim=-2), occ * w_read

def _ca_read_tiled(
    q_win: torch.Tensor,
    k_hist_t: torch.Tensor,
    v_hist_t: torch.Tensor,
    o_hist_t: torch.Tensor,
    sc: torch.Tensor,
    nullc: torch.Tensor,
    rec_bias: torch.Tensor | None = None,
    tile: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    t = int(q_win.shape[1])
    if t == 0:
        return (
            torch.zeros((q_win.shape[0], 0, v_hist_t.shape[-1]), device=q_win.device, dtype=torch.float32),
            torch.zeros((q_win.shape[0], 0, 1), device=q_win.device, dtype=torch.float32),
        )
    parts: list[torch.Tensor] = []
    rh_parts: list[torch.Tensor] = []
    for t0 in range(0, t, tile):
        t1 = min(t, t0 + tile)
        r_t, ar_t = _ca_read(q_win[:, t0:t1], k_hist_t[:, t0:t1], v_hist_t[:, t0:t1], o_hist_t[:, t0:t1], sc, nullc, rec_bias=rec_bias)
        parts.append(r_t)
        rh_parts.append(ar_t.sum(dim=-1, keepdim=True))
    return torch.cat(parts, dim=1), torch.cat(rh_parts, dim=1)

def _ram_compacted_scan(
    mask: torch.Tensor,
    qa: torch.Tensor,
    ka: torch.Tensor,
    va_all: torch.Tensor,
    gw: torch.Tensor,
    spp: torch.Tensor | None,
    kb: torch.Tensor,
    vb: torch.Tensor,
    occ: torch.Tensor,
    s0k: torch.Tensor | None,
    s0v: torch.Tensor | None,
    s0o: torch.Tensor | None,
    s0f: torch.Tensor | None,
    s1k: torch.Tensor | None,
    s1v: torch.Tensor | None,
    s1o: torch.Tensor | None,
    s1f: torch.Tensor | None,
    sc: torch.Tensor,
    th: torch.Tensor,
    prior: torch.Tensor,
    nullc: torch.Tensor,
    tau_fs: float,
    ns: int,
    use_sp: bool,
    is_train: bool,
    trace: bool,
    protect_occ: bool = True,
    ca_q_win: torch.Tensor | None = None,
    ca_rec_bias: torch.Tensor | None = None,
    compute_rhit: bool = False,
    sw_dku_scale: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    b, t, dm = va_all.shape
    dev = va_all.device
    idx_k, valid_k, k_max = _compact_per_row_indices(mask)
    seg = mask.long().cumsum(dim=1) - mask.long()

    k_hist_l: list[torch.Tensor] = [kb]
    v_hist_l: list[torch.Tensor] = [vb]
    o_hist_l: list[torch.Tensor] = [occ]
    rt_act_l: list[torch.Tensor] = []
    rh_act_l: list[torch.Tensor] = []
    rs_act_l: list[torch.Tensor] = []
    ws_act_l: list[torch.Tensor] = []

    if k_max > 0:
        idx_safe = idx_k.clamp_max(t - 1)
        b_arange = torch.arange(b, device=dev).unsqueeze(1)
        qa_k = qa[b_arange, idx_safe].unbind(1)
        ka_k = ka[b_arange, idx_safe].unbind(1)
        va_k = va_all[b_arange, idx_safe].unbind(1)
        gw_k = (gw[b_arange, idx_safe] * valid_k.float()).unbind(1)
        sp_k = spp[b_arange, idx_safe].unbind(1) if spp is not None else None
        vk_u = valid_k.float().unbind(1)

        for ki in range(k_max):
            vk_f = vk_u[ki]
            if use_sp and sp_k is not None and s0k is not None and s0v is not None and s0o is not None and s0f is not None and s1k is not None and s1v is not None and s1o is not None and s1f is not None:
                spt = sp_k[ki]
                s0a = s0f.clamp(0.0, 1.0)
                vk3 = vk_f.view(b, 1, 1)
                pp = spt[:, 1].view(b, 1, 1) * vk3
                prb_r = spt[:, 2].view(b, 1, 1) * vk3
                prel = spt[:, 3].view(b, 1, 1) * vk3
                prb = prb_r * s0a.unsqueeze(-1)
                ppo = pp.squeeze(-1)
                prbo = prb_r.squeeze(-1) * s0a
                pop = prb_r + prel
                popo = pop.squeeze(-1)
                kb, s0k, s1k = (1.0 - prb) * kb + prb * s0k, (1.0 - pp - pop) * s0k + pp * kb + pop * s1k, (1.0 - pp - pop) * s1k + pp * s0k
                vb, s0v, s1v = (1.0 - prb) * vb + prb * s0v, (1.0 - pp - pop) * s0v + pp * vb + pop * s1v, (1.0 - pp - pop) * s1v + pp * s0v
                occ, s0o, s1o = (1.0 - prbo) * occ + prbo * s0o, (1.0 - ppo - popo) * s0o + ppo * occ + popo * s1o, (1.0 - ppo - popo) * s1o + ppo * s0o
                s0f, s1f = ((1.0 - ppo - popo) * s0f + ppo + popo * s1f).clamp(0.0, 1.0), ((1.0 - ppo - popo) * s1f + ppo * s0f).clamp(0.0, 1.0)

            ku = kb / kb.detach().norm(dim=-1, keepdim=True).clamp_min(0.1)
            ar_act: torch.Tensor | None = None
            if ca_q_win is None:
                sr = (ku * qa_k[ki].unsqueeze(1)).sum(dim=-1)
                lg_r = torch.where(occ > 0.05, sr * sc, torch.full_like(sr, -100.0))
                lm = torch.maximum(lg_r.max(dim=-1, keepdim=True).values, nullc)
                ex = torch.exp(lg_r - lm)
                ar_act = ex / (ex.sum(dim=-1, keepdim=True) + torch.exp(nullc - lm))
                rt_act_l.append((ar_act.unsqueeze(-1) * vb).sum(dim=1))
                if compute_rhit:
                    rh_act_l.append(ar_act.sum(dim=-1, keepdim=True))

            kt, vt, gwt = ka_k[ki], va_k[ki], gw_k[ki]
            ku_sw = _scale_clamp_grad(ku, sw_dku_scale, 1.0)
            sw = torch.where(occ > 0.05, (ku_sw * kt.unsqueeze(1)).sum(dim=-1), torch.full_like(occ, -2.0))
            hit = torch.sigmoid(14.0 * (sw.max(dim=-1).values - th)) if is_train else (sw.max(dim=-1).values > th).float()
            fs = -12.0 * occ - prior
            fh = F.one_hot(fs.argmax(dim=-1), ns).float()
            af = (F.softmax(fs / tau_fs, dim=-1) + (fh - F.softmax(fs / tau_fs, dim=-1)).detach()) if is_train else fh
            a_hit = F.softmax(sw * sc, dim=-1) if is_train else F.one_hot(sw.argmax(dim=-1), ns).float()
            aw = hit.unsqueeze(-1) * a_hit + (1.0 - hit).unsqueeze(-1) * af
            if trace:
                if ar_act is not None:
                    rs_act_l.append(ar_act.argmax(dim=-1))
                ws_act_l.append(aw.argmax(dim=-1))
            free_room = (1.0 - occ).clamp(0.0, 1.0) if protect_occ else torch.ones_like(occ)
            w_hit = hit.unsqueeze(-1) * gwt.unsqueeze(-1) * a_hit
            al = (1.0 - hit).unsqueeze(-1) * gwt.unsqueeze(-1) * af * free_room
            kb = kb + al.unsqueeze(-1) * (kt.unsqueeze(1) - kb)
            vb = vb + (w_hit + al).unsqueeze(-1) * (vt.unsqueeze(1) - vb)
            occ = (1.0 - (1.0 - occ) * (1.0 - al.clamp(0.0, 1.0))).clamp(0.0, 1.0)
            k_hist_l.append(kb)
            v_hist_l.append(vb)
            o_hist_l.append(occ)

    k_hist = torch.stack(k_hist_l, dim=1)
    v_hist = torch.stack(v_hist_l, dim=1)
    o_hist = torch.stack(o_hist_l, dim=1)
    ku_hist = k_hist / k_hist.detach().norm(dim=-1, keepdim=True).clamp_min(0.1)

    tile = 256
    b_idx = torch.arange(b, device=dev).unsqueeze(1)
    read_tiles: list[torch.Tensor] = []
    rh_tiles: list[torch.Tensor] = []
    rs_tiles: list[torch.Tensor] = []
    ws_tiles: list[torch.Tensor] = []
    nullc_t = nullc.unsqueeze(1)
    for t0 in range(0, t, tile):
        t1 = min(t, t0 + tile)
        seg_t = seg[:, t0:t1]
        ku_t = ku_hist[b_idx, seg_t]
        vb_t = v_hist[b_idx, seg_t]
        occ_t = o_hist[b_idx, seg_t]
        if ca_q_win is not None:
            r_t, ar_t = _ca_read_ku(ca_q_win[:, t0:t1], ku_t, vb_t, occ_t, sc, nullc, rec_bias=ca_rec_bias)
            read_tiles.append(r_t)
        else:
            sr_t = (ku_t * qa[:, t0:t1].unsqueeze(2)).sum(dim=-1)
            lg_t = torch.where(occ_t > 0.05, sr_t * sc, torch.full_like(sr_t, -100.0))
            lm_t = torch.maximum(lg_t.max(dim=-1, keepdim=True).values, nullc_t)
            ex_t = torch.exp(lg_t - lm_t)
            ar_t = ex_t / (ex_t.sum(dim=-1, keepdim=True) + torch.exp(nullc_t - lm_t))
            read_tiles.append((ar_t.unsqueeze(-1) * vb_t).sum(dim=2))
        if compute_rhit:
            rh_tiles.append(ar_t.sum(dim=-1, keepdim=True))
        if trace:
            rs_tiles.append(ar_t.argmax(dim=-1))
            sw_t = torch.where(occ_t > 0.05, (ku_t * ka[:, t0:t1].unsqueeze(2)).sum(dim=-1), torch.full_like(occ_t, -2.0))
            hit_t = (sw_t.max(dim=-1).values > th).float()
            fs_t = -12.0 * occ_t - prior.unsqueeze(1)
            fh_t = F.one_hot(fs_t.argmax(dim=-1), ns).float()
            aw_t = hit_t.unsqueeze(-1) * F.one_hot(sw_t.argmax(dim=-1), ns).float() + (1.0 - hit_t).unsqueeze(-1) * fh_t
            ws_tiles.append(aw_t.argmax(dim=-1))

    reads_all = torch.cat(read_tiles, dim=1) if read_tiles else torch.zeros((b, 0, dm), device=dev, dtype=torch.float32)
    r_hit_all: torch.Tensor | None = (
        (torch.cat(rh_tiles, dim=1) if rh_tiles else torch.zeros((b, 0, 1), device=dev, dtype=torch.float32))
        if compute_rhit
        else None
    )
    read_slots = torch.cat(rs_tiles, dim=1) if trace else None
    write_slots = torch.cat(ws_tiles, dim=1) if trace else None

    if k_max > 0 and (use_sp or trace):
        b_flat = torch.arange(b, device=dev).unsqueeze(1).expand(b, k_max)[valid_k]
        t_flat = idx_k[valid_k]
        if ca_q_win is None and use_sp:
            rt_act = torch.stack(rt_act_l, dim=1)
            act_pos_mask = torch.zeros((b, t), device=dev, dtype=torch.bool)
            act_pos_mask[b_flat, t_flat] = True
            act_reads = torch.zeros((b, t, dm), device=dev, dtype=torch.float32).index_put((b_flat, t_flat), rt_act[valid_k])
            reads_all = torch.where(act_pos_mask.unsqueeze(-1), act_reads, reads_all)
            if compute_rhit and r_hit_all is not None:
                rh_act = torch.stack(rh_act_l, dim=1)
                act_rh = torch.zeros((b, t, 1), device=dev, dtype=torch.float32).index_put((b_flat, t_flat), rh_act[valid_k])
                r_hit_all = torch.where(act_pos_mask.unsqueeze(-1), act_rh, r_hit_all)
        if trace and read_slots is not None and write_slots is not None:
            if ca_q_win is None:
                rs_act = torch.stack(rs_act_l, dim=1)
                read_slots = read_slots.index_put((b_flat, t_flat), rs_act[valid_k])
            ws_act = torch.stack(ws_act_l, dim=1)
            write_slots = write_slots.index_put((b_flat, t_flat), ws_act[valid_k])

    return reads_all, read_slots, write_slots, kb, vb, occ, s0k, s0v, s0o, s0f, s1k, s1v, s1o, s1f, r_hit_all

def _ram_soft_scan(
    qa: torch.Tensor,
    ka: torch.Tensor,
    va_all: torch.Tensor,
    gw: torch.Tensor,
    spp: torch.Tensor | None,
    kb: torch.Tensor,
    vb: torch.Tensor,
    occ: torch.Tensor,
    s0k: torch.Tensor | None,
    s0v: torch.Tensor | None,
    s0o: torch.Tensor | None,
    s0f: torch.Tensor | None,
    s1k: torch.Tensor | None,
    s1v: torch.Tensor | None,
    s1o: torch.Tensor | None,
    s1f: torch.Tensor | None,
    sc: torch.Tensor,
    th: torch.Tensor,
    prior: torch.Tensor,
    nullc: torch.Tensor,
    tau_fs: float,
    ns: int,
    use_sp: bool,
    protect_occ: bool = True,
    ca_q_win: torch.Tensor | None = None,
    ca_rec_bias: torch.Tensor | None = None,
    compute_rhit: bool = False,
    sw_dku_scale: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    b, t, _ = va_all.shape
    qa_u = qa.unbind(1)
    q_win_u = ca_q_win.unbind(1) if ca_q_win is not None else None
    ka_u = ka.unbind(1)
    va_u = va_all.unbind(1)
    gw_u = gw.unbind(1)
    sp_u = spp.unbind(1) if spp is not None else None
    reads_chunks: list[torch.Tensor] = []
    rh_chunks: list[torch.Tensor] = []
    for ti in range(t):
        if q_win_u is not None:
            r_ca, ar_ca = _ca_read(q_win_u[ti], kb, vb, occ, sc, nullc, rec_bias=ca_rec_bias)
            reads_chunks.append(r_ca)
            if compute_rhit:
                rh_chunks.append(ar_ca.sum(dim=-1, keepdim=True))
        if use_sp and sp_u is not None and s0k is not None and s0v is not None and s0o is not None and s0f is not None and s1k is not None and s1v is not None and s1o is not None and s1f is not None:
            spt = sp_u[ti]
            s0a = s0f.clamp(0.0, 1.0)
            pp = spt[:, 1].view(b, 1, 1)
            prb_r = spt[:, 2].view(b, 1, 1)
            prel = spt[:, 3].view(b, 1, 1)
            prb = prb_r * s0a.unsqueeze(-1)
            ppo = pp.squeeze(-1)
            prbo = prb_r.squeeze(-1) * s0a
            pop = prb_r + prel
            popo = pop.squeeze(-1)
            kb, s0k, s1k = (1.0 - prb) * kb + prb * s0k, (1.0 - pp - pop) * s0k + pp * kb + pop * s1k, (1.0 - pp - pop) * s1k + pp * s0k
            vb, s0v, s1v = (1.0 - prb) * vb + prb * s0v, (1.0 - pp - pop) * s0v + pp * vb + pop * s1v, (1.0 - pp - pop) * s1v + pp * s0v
            occ, s0o, s1o = (1.0 - prbo) * occ + prbo * s0o, (1.0 - ppo - popo) * s0o + ppo * occ + popo * s1o, (1.0 - ppo - popo) * s1o + ppo * s0o
            s0f, s1f = ((1.0 - ppo - popo) * s0f + ppo + popo * s1f).clamp(0.0, 1.0), ((1.0 - ppo - popo) * s1f + ppo * s0f).clamp(0.0, 1.0)

        ku = kb / kb.detach().norm(dim=-1, keepdim=True).clamp_min(0.1)
        if q_win_u is None:
            sr = (ku * qa_u[ti].unsqueeze(1)).sum(dim=-1)
            lg_r = torch.where(occ > 0.05, sr * sc, torch.full_like(sr, -100.0))
            lm = torch.maximum(lg_r.max(dim=-1, keepdim=True).values, nullc)
            ex = torch.exp(lg_r - lm)
            ar = ex / (ex.sum(dim=-1, keepdim=True) + torch.exp(nullc - lm))
            reads_chunks.append((ar.unsqueeze(-1) * vb).sum(dim=1))
            if compute_rhit:
                rh_chunks.append(ar.sum(dim=-1, keepdim=True))

        kt = ka_u[ti]
        vt = va_u[ti]
        gwt = gw_u[ti]
        ku_sw = _scale_clamp_grad(ku, sw_dku_scale, 1.0)
        sw = torch.where(occ > 0.05, (ku_sw * kt.unsqueeze(1)).sum(dim=-1), torch.full_like(occ, -2.0))
        hit = torch.sigmoid(14.0 * (sw.max(dim=-1).values - th))
        fs = -12.0 * occ - prior
        fh = F.one_hot(fs.argmax(dim=-1), ns).float()
        fso = F.softmax(fs / tau_fs, dim=-1)
        af = fso + (fh - fso).detach()
        a_hit = F.softmax(sw * sc, dim=-1)
        free_room = (1.0 - occ).clamp(0.0, 1.0) if protect_occ else torch.ones_like(occ)
        w_hit = hit.unsqueeze(-1) * gwt.unsqueeze(-1) * a_hit
        al = (1.0 - hit).unsqueeze(-1) * gwt.unsqueeze(-1) * af * free_room
        kb = kb + al.unsqueeze(-1) * (kt.unsqueeze(1) - kb)
        vb = vb + (w_hit + al).unsqueeze(-1) * (vt.unsqueeze(1) - vb)
        occ = (1.0 - (1.0 - occ) * (1.0 - al.clamp(0.0, 1.0))).clamp(0.0, 1.0)

    return (
        torch.stack(reads_chunks, dim=1),
        kb, vb, occ, s0k, s0v, s0o, s0f, s1k, s1v, s1o, s1f,
        (torch.stack(rh_chunks, dim=1) if compute_rhit else None),
    )

class _Entmax15Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, dim: int = -1) -> torch.Tensor:
        z_s = z - z.max(dim=dim, keepdim=True).values
        z_sorted, _ = torch.sort(z_s, dim=dim, descending=True)
        d_sz = int(z.shape[dim])
        ks = torch.arange(1, d_sz + 1, device=z.device, dtype=z.dtype)
        shape = [1] * z.ndim
        shape[dim] = d_sz
        ks = ks.view(shape)
        mean_k = z_sorted.cumsum(dim=dim) / ks
        mean_sq_k = (z_sorted * z_sorted).cumsum(dim=dim) / ks
        ss_k = (ks * (mean_sq_k - mean_k * mean_k)).clamp_min(0.0)
        tau_k = mean_k - torch.sqrt((4.0 - ss_k).clamp_min(0.0) / ks)
        valid = (ss_k <= 4.0) & (z_sorted > tau_k)
        k_idx = (valid.sum(dim=dim, keepdim=True).clamp_min(1) - 1).to(torch.long)
        tau = tau_k.gather(dim, k_idx)
        s = ((z_s - tau) * 0.5).clamp_min(0.0)
        ctx.save_for_backward(s)
        ctx.dim = dim
        return s * s

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        (s,) = ctx.saved_tensors
        dim = int(ctx.dim)
        gp = grad_out * s
        s_sum = s.sum(dim=dim, keepdim=True).clamp_min(1e-12)
        return gp - s * (gp.sum(dim=dim, keepdim=True) / s_sum), None

def _entmax15(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return _Entmax15Fn.apply(z, dim)

def _entmax15_binary(z: torch.Tensor) -> torch.Tensor:
    zc = z.clamp(-2.0, 2.0)
    return ((zc + torch.sqrt((8.0 - zc * zc).clamp_min(0.0))) * 0.25).square()

class _ClampInputGradFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, max_norm: float) -> torch.Tensor:
        ctx.max_norm = float(max_norm)
        return x

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        gf = grad_out.float()
        gn = gf.norm()
        fin = torch.isfinite(gn)
        scale = (ctx.max_norm / (gn + 1e-12)).clamp_max(1.0)
        out = torch.where(fin, gf * scale, torch.zeros_like(gf))
        return out.to(grad_out.dtype), None

def _clamp_input_grad(x: torch.Tensor, max_norm: float) -> torch.Tensor:
    return _ClampInputGradFn.apply(x, float(max_norm))

class _ScaleClampGradFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, scale: float, max_norm: float) -> torch.Tensor:
        ctx.scale = float(scale)
        ctx.max_norm = float(max_norm)
        return x

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        gf = grad_out.float() * ctx.scale
        gn = (gf * gf).sum(dim=(-2, -1), keepdim=True).sqrt()
        fin = torch.isfinite(gn)
        c_s = (ctx.max_norm / (gn + 1e-12)).clamp_max(1.0)
        out = torch.where(fin, gf * c_s, torch.zeros_like(gf))
        return out.to(grad_out.dtype), None, None

def _scale_clamp_grad(x: torch.Tensor, scale: float, max_norm: float = 1.0) -> torch.Tensor:
    if scale <= 0.0:
        return x.detach()
    return _ScaleClampGradFn.apply(x, float(scale), float(max_norm))

def _cow_mvcc_eff(
    v0: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    m0: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    depth: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    p0 = m0
    eff0 = v0
    p1 = (m1 + (1.0 - m1) * p0).clamp(0.0, 1.0)
    eff1 = m1.unsqueeze(-1) * v1 + (1.0 - m1).unsqueeze(-1) * eff0
    p2 = (m2 + (1.0 - m2) * p1).clamp(0.0, 1.0)
    eff2 = m2.unsqueeze(-1) * v2 + (1.0 - m2).unsqueeze(-1) * eff1
    d0, d1, d2 = depth[:, 0:1], depth[:, 1:2], depth[:, 2:3]
    p_eff = (d0 * p0 + d1 * p1 + d2 * p2).clamp(0.0, 1.0)
    v_eff = d0.unsqueeze(-1) * eff0 + d1.unsqueeze(-1) * eff1 + d2.unsqueeze(-1) * eff2
    return v_eff, p_eff

def _cow_sync_external_v_mutation(
    st: dict[str, torch.Tensor],
    v0: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    m0: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    depth: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    p0 = m0
    eff0 = v0
    p1 = (m1 + (1.0 - m1) * p0).clamp(0.0, 1.0)
    eff1 = m1.unsqueeze(-1) * v1 + (1.0 - m1).unsqueeze(-1) * eff0
    p2 = (m2 + (1.0 - m2) * p1).clamp(0.0, 1.0)
    eff2 = m2.unsqueeze(-1) * v2 + (1.0 - m2).unsqueeze(-1) * eff1
    d0, d1, d2 = depth[:, 0:1], depth[:, 1:2], depth[:, 2:3]
    v_cur = d0.unsqueeze(-1) * eff0 + d1.unsqueeze(-1) * eff1 + d2.unsqueeze(-1) * eff2
    s0_cur = d1.unsqueeze(-1) * eff0 + d2.unsqueeze(-1) * eff1
    s1_cur = d2.unsqueeze(-1) * eff0
    is_d0 = (d0 > 0.5).float()
    is_d1 = (d1 > 0.5).float()
    is_d2 = (d2 > 0.5).float()

    s1_st = st.get("S1_V")
    if s1_st is not None:
        mut_s1 = ((s1_st - s1_cur).abs().amax(dim=-1) > 1e-5).float() * is_d2
        ms1_b = mut_s1 > 0.5
        ms1_v = ms1_b.unsqueeze(-1)
        v1 = torch.where(ms1_v, eff1, v1)
        m1 = torch.where(ms1_b, p1, m1)
        v2 = torch.where(ms1_v, eff2, v2)
        m2 = torch.where(ms1_b, p2, m2)
        v0 = torch.where(ms1_v, s1_st, v0)
        s1_occ = st.get("S1_occ")
        if s1_occ is not None:
            m0 = torch.where(ms1_b, torch.maximum(m0, s1_occ.clamp(0.0, 1.0)), m0)

    p0 = m0
    eff0 = v0
    p1 = (m1 + (1.0 - m1) * p0).clamp(0.0, 1.0)
    eff1 = m1.unsqueeze(-1) * v1 + (1.0 - m1).unsqueeze(-1) * eff0
    p2 = (m2 + (1.0 - m2) * p1).clamp(0.0, 1.0)
    eff2 = m2.unsqueeze(-1) * v2 + (1.0 - m2).unsqueeze(-1) * eff1

    s0_st = st.get("S0_V")
    if s0_st is not None:
        mut_s0 = ((s0_st - s0_cur).abs().amax(dim=-1) > 1e-5).float()
        s0_occ = st.get("S0_occ")
        ms0_1 = (mut_s0 * is_d1) > 0.5
        ms0_1v = ms0_1.unsqueeze(-1)
        v1 = torch.where(ms0_1v, eff1, v1)
        m1 = torch.where(ms0_1, p1, m1)
        v0 = torch.where(ms0_1v, s0_st, v0)
        if s0_occ is not None:
            m0 = torch.where(ms0_1, torch.maximum(m0, s0_occ.clamp(0.0, 1.0)), m0)
        ms0_2 = (mut_s0 * is_d2) > 0.5
        ms0_2v = ms0_2.unsqueeze(-1)
        v2 = torch.where(ms0_2v, eff2, v2)
        m2 = torch.where(ms0_2, p2, m2)
        v1 = torch.where(ms0_2v, s0_st, v1)
        if s0_occ is not None:
            m1 = torch.where(ms0_2, torch.maximum(m1, s0_occ.clamp(0.0, 1.0)), m1)

    v_st = st.get("V")
    if v_st is not None:
        mut_v = ((v_st - v_cur).abs().amax(dim=-1) > 1e-5).float()
        occ_st = st["occ"].clamp(0.0, 1.0)
        mut0 = (mut_v * is_d0) > 0.5
        mut1 = (mut_v * is_d1) > 0.5
        mut2 = (mut_v * is_d2) > 0.5
        v0 = torch.where(mut0.unsqueeze(-1), v_st, v0)
        v1 = torch.where(mut1.unsqueeze(-1), v_st, v1)
        m1 = torch.where(mut1, occ_st, m1)
        v2 = torch.where(mut2.unsqueeze(-1), v_st, v2)
        m2 = torch.where(mut2, occ_st, m2)
    return v0, v1, v2, m0, m1, m2

def _cow_pack_state(
    k: torch.Tensor,
    occ_k: torch.Tensor,
    v0: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    m0: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    depth: torch.Tensor,
) -> dict[str, torch.Tensor]:
    p0 = m0
    eff0 = v0
    p1 = (m1 + (1.0 - m1) * p0).clamp(0.0, 1.0)
    eff1 = m1.unsqueeze(-1) * v1 + (1.0 - m1).unsqueeze(-1) * eff0
    p2 = (m2 + (1.0 - m2) * p1).clamp(0.0, 1.0)
    eff2 = m2.unsqueeze(-1) * v2 + (1.0 - m2).unsqueeze(-1) * eff1
    d0, d1, d2 = depth[:, 0:1], depth[:, 1:2], depth[:, 2:3]
    p_eff = (d0 * p0 + d1 * p1 + d2 * p2).clamp(0.0, 1.0)
    v_eff = d0.unsqueeze(-1) * eff0 + d1.unsqueeze(-1) * eff1 + d2.unsqueeze(-1) * eff2
    s0_v = d1.unsqueeze(-1) * eff0 + d2.unsqueeze(-1) * eff1
    s0_occ = (d1 * p0 + d2 * p1).clamp(0.0, 1.0)
    s1_v = d2.unsqueeze(-1) * eff0
    s1_occ = (d2 * p0).clamp(0.0, 1.0)
    s0_val = (d1 + d2).clamp(0.0, 1.0)
    s1_val = d2.clamp(0.0, 1.0)
    return {
        "K": k, "V": v_eff, "occ": p_eff, "occ_k": occ_k,
        "V0": v0, "V1": v1, "V2": v2, "M0": m0, "M1": m1, "M2": m2, "depth": depth,
        "S0_K": k, "S0_V": s0_v, "S0_occ": s0_occ, "S0_valid": s0_val,
        "S1_K": k, "S1_V": s1_v, "S1_occ": s1_occ, "S1_valid": s1_val,
    }

def _kolmo_occ_k(
    o0_c: torch.Tensor,
    o1_s0: torch.Tensor,
    o1_c: torch.Tensor,
    o2_s1: torch.Tensor,
    o2_s0: torch.Tensor,
    o2_c: torch.Tensor,
) -> torch.Tensor:
    u1 = torch.maximum(o1_s0, o1_c)
    u2 = torch.maximum(torch.maximum(o2_s1, o2_s0), o2_c)
    return (o0_c + u1 + u2).clamp(0.0, 1.0)

def _kolmo_sync_external_v_mutation(
    st: dict[str, torch.Tensor],
    d0: torch.Tensor,
    d1: torch.Tensor,
    d2: torch.Tensor,
    m0_c: torch.Tensor,
    m1_s0: torch.Tensor,
    m1_c: torch.Tensor,
    m2_s1: torch.Tensor,
    m2_s0: torch.Tensor,
    m2_c: torch.Tensor,
    o0_c: torch.Tensor,
    o1_s0: torch.Tensor,
    o1_c: torch.Tensor,
    o2_s1: torch.Tensor,
    o2_s0: torch.Tensor,
    o2_c: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    s1_v_st = st.get("S1_V")
    s1_o_st = st.get("S1_occ")
    if s1_v_st is not None:
        mut_s1 = (s1_v_st - m2_s1).abs().amax(dim=-1) > 1e-6
        if s1_o_st is not None:
            mut_s1 = mut_s1 | ((s1_o_st - o2_s1.clamp(0.0, 1.0)).abs() > 1e-6)
        m2_s1 = torch.where(mut_s1.unsqueeze(-1), d2.unsqueeze(-1) * s1_v_st, m2_s1)
        if s1_o_st is not None:
            o2_s1 = torch.where(mut_s1, d2 * s1_o_st, o2_s1)
    s0_v_st = st.get("S0_V")
    s0_o_st = st.get("S0_occ")
    if s0_v_st is not None:
        s0_v_exp = m1_s0 + m2_s0
        mut_s0 = (s0_v_st - s0_v_exp).abs().amax(dim=-1) > 1e-6
        if s0_o_st is not None:
            mut_s0 = mut_s0 | ((s0_o_st - (o1_s0 + o2_s0).clamp(0.0, 1.0)).abs() > 1e-6)
        m1_s0 = torch.where(mut_s0.unsqueeze(-1), d1.unsqueeze(-1) * s0_v_st, m1_s0)
        m2_s0 = torch.where(mut_s0.unsqueeze(-1), d2.unsqueeze(-1) * s0_v_st, m2_s0)
        if s0_o_st is not None:
            o1_s0 = torch.where(mut_s0, d1 * s0_o_st, o1_s0)
            o2_s0 = torch.where(mut_s0, d2 * s0_o_st, o2_s0)
    v_st = st.get("V")
    o_st = st.get("occ")
    if v_st is not None:
        v_exp = m0_c + m1_c + m2_c
        mut_v = (v_st - v_exp).abs().amax(dim=-1) > 1e-6
        if o_st is not None:
            mut_v = mut_v | ((o_st - (o0_c + o1_c + o2_c).clamp(0.0, 1.0)).abs() > 1e-6)
        m0_c = torch.where(mut_v.unsqueeze(-1), d0.unsqueeze(-1) * v_st, m0_c)
        m1_c = torch.where(mut_v.unsqueeze(-1), d1.unsqueeze(-1) * v_st, m1_c)
        m2_c = torch.where(mut_v.unsqueeze(-1), d2.unsqueeze(-1) * v_st, m2_c)
        if o_st is not None:
            o0_c = torch.where(mut_v, d0 * o_st, o0_c)
            o1_c = torch.where(mut_v, d1 * o_st, o1_c)
            o2_c = torch.where(mut_v, d2 * o_st, o2_c)
    return m0_c, m1_s0, m1_c, m2_s1, m2_s0, m2_c, o0_c, o1_s0, o1_c, o2_s1, o2_s0, o2_c

def _kolmo_pack_state(
    k: torch.Tensor,
    d0: torch.Tensor,
    d1: torch.Tensor,
    d2: torch.Tensor,
    m0_c: torch.Tensor,
    m1_s0: torch.Tensor,
    m1_c: torch.Tensor,
    m2_s1: torch.Tensor,
    m2_s0: torch.Tensor,
    m2_c: torch.Tensor,
    o0_c: torch.Tensor,
    o1_s0: torch.Tensor,
    o1_c: torch.Tensor,
    o2_s1: torch.Tensor,
    o2_s0: torch.Tensor,
    o2_c: torch.Tensor,
) -> dict[str, torch.Tensor]:
    v_exp = m0_c + m1_c + m2_c
    o_exp = (o0_c + o1_c + o2_c).clamp(0.0, 1.0)
    occ_k = _kolmo_occ_k(o0_c, o1_s0, o1_c, o2_s1, o2_s0, o2_c).detach()
    s0_v = m1_s0 + m2_s0
    s0_occ = (o1_s0 + o2_s0).clamp(0.0, 1.0)
    s1_v = m2_s1
    s1_occ = o2_s1.clamp(0.0, 1.0)
    s0_val = (d1 + d2).clamp(0.0, 1.0)
    s1_val = d2.clamp(0.0, 1.0)
    return {
        "K": k,
        "V": v_exp,
        "occ": o_exp,
        "occ_k": occ_k,
        "d0": d0,
        "d1": d1,
        "d2": d2,
        "M0_c": m0_c,
        "M1_s0": m1_s0,
        "M1_c": m1_c,
        "M2_s1": m2_s1,
        "M2_s0": m2_s0,
        "M2_c": m2_c,
        "O0_c": o0_c,
        "O1_s0": o1_s0,
        "O1_c": o1_c,
        "O2_s1": o2_s1,
        "O2_s0": o2_s0,
        "O2_c": o2_c,
        "S0_K": k,
        "S0_V": s0_v,
        "S0_occ": s0_occ,
        "S0_valid": s0_val,
        "S1_K": k,
        "S1_V": s1_v,
        "S1_occ": s1_occ,
        "S1_valid": s1_val,
    }

class RealBPESavepointRAMLayer(nn.Module):
    def __init__(
        self,
        d: int,
        ns: int = 16,
        dm: int = 64,
        *,
        d_key: int | None = None,
        use_savepoint: bool = True,
        train_topk: int = 32,
        triton_scan: str = "auto",
        wg_bias: float = -0.5,
        ctx_value: bool = False,
        protect_occupied: bool = True,
        exact_ns: bool = False,
        hybrid_key: bool = False,
        detach_reinforce: bool = False,
        detach_tx_only: bool = False,
        freeze_payload: bool = False,
        ortho_copy_init: bool = False,
        decoupled_push: bool = False,
        proto_op: bool = False,
        key_mode: str = "sym4tap",
        stack_status_feedback: bool = False,
        wg_tau1: bool = False,
        rhit_gate: bool = False,
        rhit_use_out_norm: bool = True,
        cone_gates: bool = False,
        entmax_cones: bool = False,
        sp_homotopy_delay: float = 0.0,
        sp_warm_hold: float = 0.0,
        sp_soft_hold_logit: float = 0.0,
        sp_hold_cones: bool = False,
        ram_alpha_init: float | None = None,
        v_write_ema: bool = False,
        clamp_input_grad: float = 0.0,
        sp_lam_cap: float = 1.0,
        sw_dku_scale: float = 0.0,
        cow_overlay: bool = False,
        sp_hold_softplus: bool = False,
        kolmogorov_4t: bool = False,
        wg_cone_scale_start: float = 6.0,
        wg_cone_scale_end: float = 6.0,
        wg_m_start: float = 0.15,
        wg_lam_cap: float = 1.0,
        wg_noisy_or: bool = False,
        sp_cone_scale: float = 6.0,
        sp_m_start: float = 0.20,
        sp_soft_cmd_scale: float = 6.0,
        occ_weighted_read: bool = False,
        st_hard_cones: bool = False,
        pure_entmax_gates: bool = False,
    ) -> None:
        super().__init__()
        assert key_mode in ("sym4tap", "conv4", "ca33", "ca49_rec", "ca49_past3", "ca49_past3_nobias", "sym3past", "addr_latch")
        assert not (decoupled_push and proto_op)
        assert not ((cone_gates or entmax_cones) and (decoupled_push or proto_op))
        assert not (pure_entmax_gates and (cone_gates or entmax_cones or decoupled_push or proto_op))
        assert not (cow_overlay and kolmogorov_4t)
        assert 0.0 <= float(sp_homotopy_delay) < 1.0
        assert 0.0 <= float(sp_warm_hold) < 1.0
        assert float(sp_soft_hold_logit) >= 0.0
        assert float(clamp_input_grad) >= 0.0
        assert 0.0 <= float(sp_lam_cap) <= 1.0
        assert 0.0 <= float(sw_dku_scale) <= 1.0
        assert float(wg_cone_scale_start) > 0.0 and float(wg_cone_scale_end) > 0.0
        assert 0.0 <= float(wg_m_start) <= 0.50
        assert 0.0 <= float(wg_lam_cap) <= 1.0
        assert float(sp_cone_scale) > 0.0 and float(sp_soft_cmd_scale) > 0.0
        assert 0.0 <= float(sp_m_start) <= 0.55
        self.d = int(d)
        self.d_key = int(d if d_key is None else d_key)
        self.use_savepoint = bool(use_savepoint)
        self.train_topk = int(train_topk)
        self.triton_scan = str(triton_scan)
        self.wg_bias = float(wg_bias)
        self.ctx_value = bool(ctx_value)
        self.protect_occupied = bool(protect_occupied)
        self.hybrid_key = bool(hybrid_key)
        self.detach_reinforce = bool(detach_reinforce)
        self.detach_tx_only = bool(detach_tx_only)
        self.freeze_payload = bool(freeze_payload)
        self.ortho_copy_init = bool(ortho_copy_init)
        self.decoupled_push = bool(decoupled_push)
        self.proto_op = bool(proto_op)
        self.d_op = 64
        self.key_mode = str(key_mode)
        self.stack_status_feedback = bool(stack_status_feedback)
        self.wg_tau1 = bool(wg_tau1)
        self.rhit_gate = bool(rhit_gate)
        self.rhit_use_out_norm = bool(rhit_use_out_norm)
        self.cone_gates = bool(cone_gates)
        self.entmax_cones = bool(entmax_cones)
        self.sp_homotopy_delay = float(sp_homotopy_delay)
        self.sp_warm_hold = float(sp_warm_hold)
        self.sp_soft_hold_logit = float(sp_soft_hold_logit)
        self.sp_hold_cones = bool(sp_hold_cones)
        self.ram_alpha_init = None if ram_alpha_init is None else float(ram_alpha_init)
        self.use_v_write_ema = bool(v_write_ema)
        self.clamp_input_grad = float(clamp_input_grad)
        self.sp_lam_cap = float(sp_lam_cap)
        self.sw_dku_scale = float(sw_dku_scale)
        self.cow_overlay = bool(cow_overlay and self.use_savepoint)
        self.kolmogorov_4t = bool(kolmogorov_4t and self.use_savepoint)
        self.sp_hold_softplus = bool(sp_hold_softplus or self.cow_overlay or self.kolmogorov_4t)
        self.wg_cone_scale_start = float(wg_cone_scale_start)
        self.wg_cone_scale_end = float(wg_cone_scale_end)
        self.wg_m_start = float(wg_m_start)
        self.wg_lam_cap = float(wg_lam_cap)
        self.wg_noisy_or = bool(wg_noisy_or)
        self.sp_cone_scale = float(sp_cone_scale)
        self.sp_m_start = float(sp_m_start)
        self.sp_soft_cmd_scale = float(sp_soft_cmd_scale)
        self.occ_weighted_read = bool(occ_weighted_read)
        self.st_hard_cones = bool(st_hard_cones)
        self.pure_entmax_gates = bool(pure_entmax_gates)
        self._use_cone = bool(self.cone_gates or self.entmax_cones)
        self.cur_cone_prog: float = 1.0
        self.use_direct_scan: bool = True
        assert not (self.detach_reinforce and self.detach_tx_only)
        self.ns = int(ns) if (self.use_savepoint or bool(exact_ns)) else int(ns * 3)
        self.dm = int(dm)
        self.hn = nn.RMSNorm(d)
        self.en = nn.RMSNorm(d)
        if self._use_cone:
            self.wg: nn.Linear | None = None
            self.rg = nn.Linear(d, 1)
            nn.init.normal_(self.rg.weight, std=0.02)
            nn.init.constant_(self.rg.bias, 2.0)
            if self.entmax_cones:
                if self.key_mode == "addr_latch":
                    q_wl = torch.empty((6, d), dtype=torch.float32)
                    nn.init.orthogonal_(q_wl)
                    self.wg_proto: nn.Parameter | None = nn.Parameter(q_wl[:4].clone())
                    self.latch_proto: nn.Parameter | None = nn.Parameter(q_wl[4:6].clone())
                else:
                    self.wg_proto = nn.Parameter(torch.empty((4, d), dtype=torch.float32))
                    nn.init.orthogonal_(self.wg_proto)
                    self.latch_proto = None
                self.register_buffer("h_ema", torch.zeros((d,), dtype=torch.float32))
            else:
                self.wg_proto = nn.Parameter(torch.randn((d,), dtype=torch.float32) * 0.02)
                if self.key_mode == "addr_latch":
                    self.latch_proto = nn.Parameter(torch.empty((2, d), dtype=torch.float32))
                    nn.init.orthogonal_(self.latch_proto)
                else:
                    self.latch_proto = None
                self.h_ema: torch.Tensor | None = None
        else:
            self.wg = nn.Linear(d, 3) if self.key_mode == "addr_latch" else nn.Linear(d, 1)
            self.rg = nn.Linear(d, 1)
            nn.init.normal_(self.wg.weight, std=0.02)
            if self.key_mode == "addr_latch":
                self.wg.bias.data.copy_(torch.tensor([max(0.0, -float(self.wg_bias)), 0.0, float(self.wg_bias)], dtype=torch.float32))
            else:
                nn.init.constant_(self.wg.bias, self.wg_bias)
            nn.init.normal_(self.rg.weight, std=0.02)
            nn.init.constant_(self.rg.bias, 2.0)
            self.wg_proto = None
            self.latch_proto = None
            self.h_ema = None
        if self.key_mode == "conv4":
            self.conv_k_logits: nn.Parameter | None = nn.Parameter(torch.tensor([0.0, 0.0, 0.0, 1.5], dtype=torch.float32))
            self.conv_q_logits: nn.Parameter | None = nn.Parameter(torch.tensor([0.0, 0.0, 0.0, 1.5], dtype=torch.float32))
            self.tap_w_gate: nn.Linear | None = None
            self.tap_r_gate: nn.Linear | None = None
        elif self.key_mode == "addr_latch":
            self.conv_k_logits = None
            self.conv_q_logits = None
            self.tap_w_gate = None
            self.tap_r_gate = None
        elif self.key_mode in ("ca33", "ca49_rec"):
            self.conv_k_logits = None
            self.conv_q_logits = None
            self.tap_w_gate = nn.Linear(d, 4)
            self.tap_r_gate = None
            nn.init.normal_(self.tap_w_gate.weight, std=0.02)
            self.tap_w_gate.bias.data.copy_(torch.tensor([0.5, 0.0, 0.0, 0.0] if self.wg_tau1 else [1.0, 0.0, 0.0, 0.0]))
        elif self.key_mode in ("ca49_past3", "ca49_past3_nobias"):
            self.conv_k_logits = None
            self.conv_q_logits = None
            self.tap_w_gate = nn.Linear(d, 3)
            self.tap_r_gate = None
            nn.init.normal_(self.tap_w_gate.weight, std=0.02)
            self.tap_w_gate.bias.data.zero_()
        elif self.key_mode == "sym3past":
            self.conv_k_logits = None
            self.conv_q_logits = None
            self.tap_w_gate = nn.Linear(d, 3)
            self.tap_r_gate = nn.Linear(d, 3)
            nn.init.normal_(self.tap_w_gate.weight, std=0.02)
            self.tap_w_gate.bias.data.zero_()
            nn.init.normal_(self.tap_r_gate.weight, std=0.02)
            self.tap_r_gate.bias.data.zero_()
        else:
            self.conv_k_logits = None
            self.conv_q_logits = None
            self.tap_w_gate = nn.Linear(d, 4)
            self.tap_r_gate = nn.Linear(d, 4)
            nn.init.normal_(self.tap_w_gate.weight, std=0.02)
            self.tap_w_gate.bias.data.copy_(torch.tensor([0.0, 0.0, 2.5, 0.0]))
            nn.init.normal_(self.tap_r_gate.weight, std=0.02)
            self.tap_r_gate.bias.data.copy_(torch.tensor([0.0, 2.5, 0.0, 0.0]))
        if self.use_savepoint and self._use_cone:
            self.sp: nn.Linear | None = None
            self.sp_push: nn.Linear | None = None
            self.sp_pop: nn.Linear | None = None
            self.op_proj: nn.Linear | None = None
            self.op_protos: nn.Parameter | None = None
            self.op_scale: nn.Parameter | None = None
            self.op_null_margin: nn.Parameter | None = None
            if self.entmax_cones and self.sp_hold_cones:
                q_sp = torch.empty((7, d), dtype=torch.float32)
                nn.init.orthogonal_(q_sp)
                self.sp_proto: nn.Parameter | None = nn.Parameter(q_sp[:3].clone())
                self.sp_hold_proto: nn.Parameter | None = nn.Parameter(q_sp[3:7].clone())
            else:
                self.sp_proto = nn.Parameter(torch.empty((3, d), dtype=torch.float32))
                nn.init.orthogonal_(self.sp_proto)
                self.sp_hold_proto = None
        elif self.use_savepoint and self.proto_op:
            self.sp = None
            self.sp_push = None
            self.sp_pop = None
            self.sp_proto = None
            self.sp_hold_proto = None
            self.op_proj = nn.Linear(d, self.d_op, bias=False)
            nn.init.orthogonal_(self.op_proj.weight)
            self.op_protos = nn.Parameter(torch.empty((3, self.d_op), dtype=torch.float32))
            nn.init.orthogonal_(self.op_protos)
            self.op_scale = nn.Parameter(torch.tensor(8.0))
            self.op_null_margin = nn.Parameter(torch.tensor(0.45))
        elif self.use_savepoint and self.decoupled_push:
            self.sp = None
            self.sp_push = nn.Linear(d, 1)
            self.sp_pop = nn.Linear(d, 3)
            nn.init.normal_(self.sp_push.weight, std=0.02)
            nn.init.constant_(self.sp_push.bias, -2.5)
            nn.init.normal_(self.sp_pop.weight, std=0.02)
            self.sp_pop.bias.data.copy_(torch.tensor([2.5, 0.0, 0.0]))
            self.sp_proto = None
            self.sp_hold_proto = None
            self.op_proj = None
            self.op_protos = None
            self.op_scale = None
            self.op_null_margin = None
        elif self.use_savepoint:
            self.sp = nn.Linear(d, 4)
            nn.init.normal_(self.sp.weight, std=0.02)
            self.sp.bias.data.copy_(torch.tensor([1.2 if self.pure_entmax_gates else 2.5, 0.0, 0.0, 0.0]))
            self.sp_push = None
            self.sp_pop = None
            self.sp_proto = None
            self.sp_hold_proto = None
            self.op_proj = None
            self.op_protos = None
            self.op_scale = None
            self.op_null_margin = None
        else:
            self.sp = None
            self.sp_push = None
            self.sp_pop = None
            self.sp_proto = None
            self.sp_hold_proto = None
            self.op_proj = None
            self.op_protos = None
            self.op_scale = None
            self.op_null_margin = None
        self.kp = nn.Linear(self.d_key, dm, bias=False)
        self.k_res: nn.Linear | None = nn.Linear(d, self.d_key, bias=False) if self.hybrid_key else None
        if self.k_res is not None:
            nn.init.normal_(self.k_res.weight, std=0.02)
        self.k_beta: nn.Parameter | None = nn.Parameter(torch.zeros(())) if self.hybrid_key else None
        self.vp = nn.Linear(d, dm, bias=False)
        self.vp_h: nn.Linear | None = nn.Linear(d, dm, bias=False) if self.ctx_value else None
        if self.vp_h is not None:
            nn.init.zeros_(self.vp_h.weight)
        if self.freeze_payload:
            self.vp.weight.requires_grad_(False)
            if self.vp_h is not None:
                self.vp_h.weight.requires_grad_(False)
        self.op = nn.Linear(dm, d, bias=False)
        self.out_norm: nn.RMSNorm | None = None if (self.rhit_gate and (self.pure_entmax_gates or (not self.rhit_use_out_norm))) else nn.RMSNorm(d)
        self.depth_proj: nn.Linear | None = nn.Linear(2, d, bias=False) if (self.use_savepoint and self.stack_status_feedback) else None
        if self.depth_proj is not None:
            nn.init.normal_(self.depth_proj.weight, std=0.02)
        nn.init.orthogonal_(self.kp.weight)
        nn.init.normal_(self.op.weight, std=(0.01 if self.rhit_gate else 0.02))
        if self.ortho_copy_init:
            nn.init.orthogonal_(self.vp.weight)
            with torch.no_grad():
                self.op.weight.copy_(self.vp.weight.t())
        self.scale = nn.Parameter(torch.tensor(12.0))
        self.thresh = nn.Parameter(torch.tensor(0.65))
        a0 = (math.atanh(0.25) if self.rhit_gate else 0.0) if ram_alpha_init is None else math.atanh(max(-0.99, min(0.99, float(ram_alpha_init))))
        self.ram_alpha = nn.Parameter(torch.tensor(a0, dtype=torch.float32))
        if self.use_v_write_ema:
            self.register_buffer("v_write_ema", torch.zeros((self.dm,), dtype=torch.float32))
        else:
            self.v_write_ema: torch.Tensor | None = None
        self.register_buffer("_prior", torch.arange(self.ns, dtype=torch.float32).view(1, self.ns) * 0.05, persistent=False)
        self.register_buffer("_nullc", torch.tensor([[3.0]], dtype=torch.float32), persistent=False)
        self.register_buffer("_ca49_rec_bias", torch.tensor([[0.0], [-0.20], [-0.40]], dtype=torch.float32), persistent=False)
        self._packed_ctrl: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, ...] | None,
            tuple[int, ...], torch.device, torch.dtype,
        ] | None = None

    def train(self, mode: bool = True) -> RealBPESavepointRAMLayer:
        if mode:
            self._packed_ctrl = None
        return super().train(mode)

    def _apply(self, fn: Any, recurse: bool = True) -> RealBPESavepointRAMLayer:
        self._packed_ctrl = None
        return super()._apply(fn, recurse=recurse)

    def _ctrl_versions(self) -> tuple[int, ...]:
        if self._use_cone:
            assert self.wg_proto is not None
            ps: list[torch.Tensor] = [self.rg.weight, self.rg.bias, self.wg_proto]
            if self.latch_proto is not None:
                ps.append(self.latch_proto)
            if self.use_savepoint:
                assert self.sp_proto is not None
                ps.append(self.sp_proto)
                if self.sp_hold_proto is not None:
                    ps.append(self.sp_hold_proto)
        else:
            assert self.wg is not None
            ps = [self.wg.weight, self.wg.bias, self.rg.weight, self.rg.bias]
            if self.use_savepoint:
                if self.proto_op:
                    assert self.op_proj is not None and self.op_protos is not None and self.op_scale is not None and self.op_null_margin is not None
                    ps.extend((self.op_proj.weight, self.op_protos, self.op_scale, self.op_null_margin))
                elif self.decoupled_push:
                    assert self.sp_push is not None and self.sp_pop is not None
                    ps.extend((self.sp_push.weight, self.sp_push.bias, self.sp_pop.weight, self.sp_pop.bias))
                else:
                    assert self.sp is not None
                    ps.extend((self.sp.weight, self.sp.bias))
        if self.key_mode in ("sym4tap", "sym3past"):
            assert self.tap_w_gate is not None and self.tap_r_gate is not None
            ps.extend((self.tap_w_gate.weight, self.tap_w_gate.bias, self.tap_r_gate.weight, self.tap_r_gate.bias))
        elif self.key_mode in ("ca33", "ca49_rec", "ca49_past3", "ca49_past3_nobias"):
            assert self.tap_w_gate is not None
            ps.extend((self.tap_w_gate.weight, self.tap_w_gate.bias))
        ps.append(self.vp.weight)
        if self.vp_h is not None:
            ps.append(self.vp_h.weight)
        return tuple(p._version for p in ps)

    def pack_eval_ctrl(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, ...] | None]:
        vers = self._ctrl_versions()
        dev, dt = self.rg.weight.device, self.rg.weight.dtype
        if self._packed_ctrl is not None and self._packed_ctrl[4] == vers and self._packed_ctrl[5] == dev and self._packed_ctrl[6] == dt:
            return self._packed_ctrl[0], self._packed_ctrl[1], self._packed_ctrl[2], self._packed_ctrl[3]
        with torch.no_grad():
            op_pack: tuple[torch.Tensor, ...] | None = None
            if self._use_cone:
                assert self.wg_proto is not None
                ws: list[torch.Tensor] = [self.rg.weight]
                bs: list[torch.Tensor] = [self.rg.bias]
                u_wg_c = (
                    F.normalize(self.wg_proto.float(), dim=-1).transpose(0, 1).contiguous()
                    if self.entmax_cones
                    else F.normalize(self.wg_proto.float(), dim=-1).contiguous()
                )
                u_sp_tc = (
                    F.normalize(self.sp_proto.float(), dim=-1).transpose(0, 1).contiguous()
                    if (self.use_savepoint and self.sp_proto is not None)
                    else torch.empty((0,), device=dev, dtype=torch.float32)
                )
                u_latch_tc = (
                    F.normalize(self.latch_proto.float(), dim=-1).transpose(0, 1).contiguous()
                    if self.latch_proto is not None
                    else torch.empty((0,), device=dev, dtype=torch.float32)
                )
                u_sp_hold_tc = (
                    F.normalize(self.sp_hold_proto.float(), dim=-1).transpose(0, 1).contiguous()
                    if (self.use_savepoint and self.sp_hold_proto is not None)
                    else torch.empty((0,), device=dev, dtype=torch.float32)
                )
                op_pack = (u_wg_c, u_sp_tc, u_latch_tc, u_sp_hold_tc)
            else:
                assert self.wg is not None
                ws = [self.wg.weight, self.rg.weight]
                bs = [self.wg.bias, self.rg.bias]
                if self.use_savepoint:
                    if self.proto_op:
                        assert self.op_proj is not None and self.op_protos is not None and self.op_scale is not None and self.op_null_margin is not None
                        ws.append(self.op_proj.weight)
                        bs.append(torch.zeros((self.d_op,), device=dev, dtype=dt))
                        op_pack = (
                            F.normalize(self.op_protos.float(), dim=-1).transpose(0, 1).contiguous(),
                            self.op_scale.float().clamp(2.0, 24.0),
                            self.op_null_margin.float().clamp(0.10, 0.85),
                        )
                    elif self.decoupled_push:
                        assert self.sp_push is not None and self.sp_pop is not None
                        ws.extend((self.sp_push.weight, self.sp_pop.weight))
                        bs.extend((self.sp_push.bias, self.sp_pop.bias))
                    else:
                        assert self.sp is not None
                        ws.append(self.sp.weight)
                        bs.append(self.sp.bias)
            if self.key_mode in ("sym4tap", "sym3past"):
                assert self.tap_w_gate is not None and self.tap_r_gate is not None
                ws.extend((self.tap_w_gate.weight, self.tap_r_gate.weight))
                bs.extend((self.tap_w_gate.bias, self.tap_r_gate.bias))
            elif self.key_mode in ("ca33", "ca49_rec", "ca49_past3", "ca49_past3_nobias"):
                assert self.tap_w_gate is not None
                ws.append(self.tap_w_gate.weight)
                bs.append(self.tap_w_gate.bias)
            w_ctrl = torch.cat(ws, dim=0).contiguous()
            b_ctrl = torch.cat(bs, dim=0).contiguous()
            w_vp = torch.cat((self.vp.weight, self.vp_h.weight), dim=1).contiguous() if self.vp_h is not None else None
        self._packed_ctrl = (w_ctrl, b_ctrl, w_vp, op_pack, vers, dev, dt)
        return w_ctrl, b_ctrl, w_vp, op_pack

    def init_state(self, b: int, dev: torch.device) -> dict[str, torch.Tensor]:
        z3 = lambda: torch.zeros((b, self.ns, self.dm), device=dev, dtype=torch.float32)
        z2 = lambda: torch.zeros((b, self.ns), device=dev, dtype=torch.float32)
        z1 = lambda: torch.zeros((b, 1), device=dev, dtype=torch.float32)
        if self.cow_overlay:
            depth = torch.zeros((b, 3), device=dev, dtype=torch.float32)
            depth[:, 0] = 1.0
            st = _cow_pack_state(z3(), z2(), z3(), z3(), z3(), z2(), z2(), z2(), depth)
        elif self.kolmogorov_4t:
            d0 = torch.ones((b, 1), device=dev, dtype=torch.float32)
            st = _kolmo_pack_state(z3(), d0, z1(), z1(), z3(), z3(), z3(), z3(), z3(), z3(), z2(), z2(), z2(), z2(), z2(), z2())
        else:
            st = {"K": z3(), "V": z3(), "occ": z2()}
            if self.use_savepoint:
                st.update({
                    "S0_K": z3(), "S0_V": z3(), "S0_occ": z2(), "S0_valid": z1(),
                    "S1_K": z3(), "S1_V": z3(), "S1_occ": z2(), "S1_valid": z1(),
                })
        if self.key_mode == "addr_latch":
            st["K_addr"] = torch.zeros((b, self.dm), device=dev, dtype=torch.float32)
        return st

    def state_nbytes(self) -> int:
        st0 = self.init_state(1, torch.device("cpu"))
        if self.cow_overlay:
            phys = ("K", "occ_k", "V0", "V1", "V2", "M0", "M1", "M2", "depth", "K_addr")
            return sum(st0[k].numel() * st0[k].element_size() for k in phys if k in st0)
        if self.kolmogorov_4t:
            phys_k = ("K", "d0", "d1", "d2", "M0_c", "M1_s0", "M1_c", "M2_s1", "M2_s0", "M2_c", "O0_c", "O1_s0", "O1_c", "O2_s1", "O2_s0", "O2_c", "K_addr")
            return sum(st0[k].numel() * st0[k].element_size() for k in phys_k if k in st0)
        return sum(v.numel() * v.element_size() for v in st0.values())

    def _apply_hybrid_key(self, h: torch.Tensor, k_src: torch.Tensor | None, out_dtype: torch.dtype) -> torch.Tensor | None:
        if self.k_res is None or self.k_beta is None or k_src is None:
            return k_src
        kb_s = torch.tanh(self.k_beta).float()
        hn_k = self.hn(h)
        k_base = k_src.float()
        k_norm = k_base.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        k_mix = k_base + kb_s * self.k_res(hn_k).float()
        k_rot = F.normalize(k_mix, dim=-1) * k_norm
        if not torch.is_grad_enabled():
            return torch.where(kb_s == 0.0, k_base, k_rot).to(out_dtype)
        return k_rot.to(out_dtype)

    def _project_kq_in(self, hn: torch.Tensor, kn_cat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = hn.shape[1]
        if self.key_mode == "conv4":
            assert self.conv_k_logits is not None and self.conv_q_logits is not None
            kf = kn_cat.float()
            wk = F.softmax(self.conv_k_logits.float(), dim=0)
            wq = F.softmax(self.conv_q_logits.float(), dim=0)
            k_in = (wk[0] * kf[:, 0:t] + wk[1] * kf[:, 1 : 1 + t] + wk[2] * kf[:, 2 : 2 + t] + wk[3] * kf[:, 3 : 3 + t]).to(hn.dtype)
            q_in = (wq[0] * kf[:, 0:t] + wq[1] * kf[:, 1 : 1 + t] + wq[2] * kf[:, 2 : 2 + t] + wq[3] * kf[:, 3 : 3 + t]).to(hn.dtype)
            return k_in, q_in
        assert self.tap_w_gate is not None and self.tap_r_gate is not None
        if self.key_mode == "sym3past":
            x1 = kn_cat[:, 2 : 2 + t].float()
            x2 = kn_cat[:, 1 : 1 + t].float()
            x3 = kn_cat[:, 0:t].float()
            tw = F.softmax(self.tap_w_gate(hn).float(), dim=-1)
            tr_g = F.softmax(self.tap_r_gate(hn).float(), dim=-1)
            k_in = (tw[..., 0:1] * x1 + tw[..., 1:2] * x2 + tw[..., 2:3] * x3).to(hn.dtype)
            q_in = (tr_g[..., 0:1] * x1 + tr_g[..., 1:2] * x2 + tr_g[..., 2:3] * x3).to(hn.dtype)
            return k_in, q_in
        x0 = kn_cat[:, 3 : 3 + t].float()
        x1 = kn_cat[:, 2 : 2 + t].float()
        x2 = kn_cat[:, 1 : 1 + t].float()
        x3 = kn_cat[:, 0:t].float()
        tw = F.softmax(self.tap_w_gate(hn).float(), dim=-1)
        tr_g = F.softmax(self.tap_r_gate(hn).float(), dim=-1)
        k_in = (tw[..., 0:1] * x0 + tw[..., 1:2] * x1 + tw[..., 2:3] * x2 + tw[..., 3:4] * x3).to(hn.dtype)
        q_in = (tr_g[..., 0:1] * x0 + tr_g[..., 1:2] * x1 + tr_g[..., 2:3] * x2 + tr_g[..., 3:4] * x3).to(hn.dtype)
        return k_in, q_in

    def _project_ca_kq(self, hn: torch.Tensor, kn_cat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = hn.shape[1]
        assert self.tap_w_gate is not None
        if self.key_mode in ("ca49_past3", "ca49_past3_nobias"):
            x1 = kn_cat[:, 2 : 2 + t].float()
            x2 = kn_cat[:, 1 : 1 + t].float()
            x3 = kn_cat[:, 0:t].float()
            tw = F.softmax(self.tap_w_gate(hn).float(), dim=-1)
            k_in = (tw[..., 0:1] * x1 + tw[..., 1:2] * x2 + tw[..., 2:3] * x3).to(hn.dtype)
        else:
            x0 = kn_cat[:, 3 : 3 + t].float()
            x1 = kn_cat[:, 2 : 2 + t].float()
            x2 = kn_cat[:, 1 : 1 + t].float()
            x3 = kn_cat[:, 0:t].float()
            tw = F.softmax(self.tap_w_gate(hn).float(), dim=-1)
            k_in = (tw[..., 0:1] * x0 + tw[..., 1:2] * x1 + tw[..., 2:3] * x2 + tw[..., 3:4] * x3).to(hn.dtype)
        l2 = lambda z: z * torch.rsqrt((z * z).sum(dim=-1, keepdim=True) + 1e-6)
        ka = l2(self.kp(k_in).float())
        if self.key_mode in ("ca49_rec", "ca49_past3", "ca49_past3_nobias"):
            q_all = l2(self.kp(kn_cat[:, : t + 2]).float())
            q_win = torch.stack((q_all[:, 2 : 2 + t], q_all[:, 1 : 1 + t], q_all[:, 0:t]), dim=2)
        else:
            q_all = l2(self.kp(kn_cat[:, 1 : t + 2]).float())
            q_win = torch.stack((q_all[:, 1 : 1 + t], q_all[:, 0:t]), dim=2)
        return ka, q_win

    def _cone_h_hat(self, h: torch.Tensor) -> torch.Tensor:
        if self.entmax_cones:
            assert self.h_ema is not None
            ema = self.h_ema.detach().clone() if self.training else self.h_ema
            return F.normalize(h.float() - ema.to(device=h.device, dtype=torch.float32), dim=-1)
        return F.normalize(F.layer_norm(h.float(), (self.d,)), dim=-1)

    def _cone_prog_eff(self, cone_prog: float | None = None) -> float:
        if not self.training:
            return 1.0
        p = self.cur_cone_prog if cone_prog is None else float(cone_prog)
        return max(0.0, min(1.0, float(p)))

    def _compute_addr_latch_gates(self, h: torch.Tensor, hn: torch.Tensor, wg_tau: float, wipe_ram: bool, cone_prog: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = h.shape
        if wipe_ram:
            z = torch.zeros((b, t), device=h.device, dtype=torch.float32)
            return z, z
        if self._use_cone:
            assert self.wg_proto is not None and self.latch_proto is not None
            eff_p = self._cone_prog_eff(cone_prog)
            m_wg = 0.15 + 0.35 * eff_p
            h_hat = self._cone_h_hat(h)
            u_latch = F.normalize(self.latch_proto.float(), dim=-1)
            u_wg = F.normalize(self.wg_proto.float(), dim=-1)
            latch_cos = torch.matmul(h_hat, u_latch.transpose(0, 1)).max(dim=-1).values
            wg_cos = torch.matmul(h_hat, u_wg.transpose(0, 1)).max(dim=-1).values if self.entmax_cones else (h_hat * u_wg).sum(dim=-1)
            lw = torch.stack((torch.full_like(latch_cos, 6.0 * m_wg), 6.0 * latch_cos, 6.0 * wg_cos), dim=-1)
            if self.training:
                if self.entmax_cones:
                    lam = min(1.0, max(0.0, eff_p / 0.40))
                    if lam <= 0.0:
                        probs = F.softmax(lw, dim=-1)
                    else:
                        em = _entmax15(lw, dim=-1)
                        probs = em if lam >= 1.0 else ((1.0 - lam) * F.softmax(lw, dim=-1) + lam * em)
                else:
                    probs = F.softmax(lw, dim=-1)
            else:
                probs = F.one_hot(lw.argmax(dim=-1), 3).float()
            return probs[..., 1], probs[..., 2]
        assert self.wg is not None
        lw = self.wg(hn).float()
        probs = F.softmax(lw / wg_tau, dim=-1) if self.training else F.one_hot(lw.argmax(dim=-1), 3).float()
        return probs[..., 1], probs[..., 2]

    def _latch_k_addr_scan(self, k_addr_init: torch.Tensor, k_cand: torch.Tensor, p_latch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kc_u = k_cand.unbind(1)
        pl_u = p_latch.unbind(1)
        k_cur = k_addr_init
        pre_l: list[torch.Tensor] = []
        for ti in range(int(k_cand.shape[1])):
            pre_l.append(k_cur)
            pl = pl_u[ti].unsqueeze(-1)
            k_cur = (1.0 - pl) * k_cur + pl * kc_u[ti]
        return torch.stack(pre_l, dim=1), k_cur

    def _compute_gw(self, h: torch.Tensor, hn: torch.Tensor, wg_tau: float, wipe_ram: bool, cone_prog: float | None = None) -> torch.Tensor:
        b, t, _ = h.shape
        if wipe_ram:
            return torch.zeros((b, t), device=h.device, dtype=torch.float32)
        if self._use_cone:
            assert self.wg_proto is not None
            eff_p = self._cone_prog_eff(cone_prog)
            m_wg = self.wg_m_start + (0.50 - self.wg_m_start) * eff_p
            wg_scale = self.wg_cone_scale_start if eff_p <= 0.35 else self.wg_cone_scale_end
            h_hat = self._cone_h_hat(h)
            u_wg = F.normalize(self.wg_proto.float(), dim=-1)
            if self.entmax_cones:
                wg_cos_all = torch.matmul(h_hat, u_wg.transpose(0, 1))
                if self.st_hard_cones:
                    if self.training:
                        wg_l_k = wg_scale * (wg_cos_all - m_wg)
                        gw_k = torch.sigmoid(wg_l_k)
                        gw_or = 1.0 - torch.prod(1.0 - gw_k, dim=-1)
                        if eff_p >= 0.25:
                            gw_fwd = (wg_cos_all.max(dim=-1).values > m_wg).to(gw_or.dtype)
                        else:
                            gw_fwd = gw_k.max(dim=-1).values
                        return gw_or + (gw_fwd - gw_or).detach()
                    return (wg_cos_all.max(dim=-1).values > m_wg).float()
                if self.wg_noisy_or:
                    if self.training:
                        wg_l_k = wg_scale * (wg_cos_all - m_wg)
                        lam_wg = min(self.wg_lam_cap, max(0.0, eff_p / 0.40))
                        if lam_wg <= 0.0:
                            gw_k = torch.sigmoid(wg_l_k)
                        else:
                            gw_em_k = _entmax15(torch.stack((torch.zeros_like(wg_l_k), wg_l_k), dim=-1), dim=-1)[..., 1]
                            gw_k = gw_em_k if lam_wg >= 1.0 else ((1.0 - lam_wg) * torch.sigmoid(wg_l_k) + lam_wg * gw_em_k)
                        return 1.0 - torch.prod(1.0 - gw_k, dim=-1)
                    return (wg_cos_all.max(dim=-1).values > m_wg).float()
                wg_cos = wg_cos_all.max(dim=-1).values
                wg_l = wg_scale * (wg_cos - m_wg)
                if self.training:
                    lam_wg = min(self.wg_lam_cap, max(0.0, eff_p / 0.40))
                    if lam_wg <= 0.0:
                        return torch.sigmoid(wg_l)
                    gw_em = _entmax15(torch.stack((torch.zeros_like(wg_l), wg_l), dim=-1), dim=-1)[..., 1]
                    if lam_wg >= 1.0:
                        return gw_em
                    return (1.0 - lam_wg) * torch.sigmoid(wg_l) + lam_wg * gw_em
                return (wg_l > 0.0).float()
            gw = torch.sigmoid(wg_scale * ((h_hat * u_wg).sum(dim=-1) - m_wg))
            return gw if self.training else (gw > 0.5).float()
        assert self.wg is not None
        if self.pure_entmax_gates:
            zl = self.wg(hn).float().squeeze(-1)
            return _entmax15(torch.stack((torch.zeros_like(zl), zl), dim=-1), dim=-1)[..., 1]
        gw = torch.sigmoid(self.wg(hn).float() / wg_tau).squeeze(-1)
        return gw if self.training else (gw > 0.5).float()

    def _compute_spp(self, hn: torch.Tensor, tau: float, *, h: torch.Tensor | None = None, cone_prog: float | None = None) -> torch.Tensor | None:
        if not self.use_savepoint:
            return None
        eff_p_top = self._cone_prog_eff(cone_prog)
        if self.training and self.sp_warm_hold > 0.0 and eff_p_top < self.sp_warm_hold:
            out_wh = torch.zeros((*hn.shape[:-1], 4), device=hn.device, dtype=torch.float32)
            out_wh[..., 0] = 1.0
            return out_wh
        if self._use_cone:
            assert self.sp_proto is not None and h is not None
            eff_p = eff_p_top
            delay_eff = max(self.sp_homotopy_delay, self.sp_warm_hold)
            eff_sp = (
                min(1.0, max(0.0, (eff_p - delay_eff) / max(1e-6, 1.0 - delay_eff)))
                if (self.entmax_cones and self.training and delay_eff > 0.0)
                else eff_p
            )
            m_sp = self.sp_m_start + (0.55 - self.sp_m_start) * eff_sp
            sp_sc = self.sp_cone_scale
            h_hat = self._cone_h_hat(h)
            u_sp = F.normalize(self.sp_proto.float(), dim=-1)
            sp_cos = torch.matmul(h_hat, u_sp.transpose(0, 1))
            b_em = sp_sc * m_sp
            if self.sp_hold_proto is not None:
                u_sh = F.normalize(self.sp_hold_proto.float(), dim=-1)
                hold_z: torch.Tensor | None = sp_sc * torch.matmul(h_hat, u_sh.transpose(0, 1)).max(dim=-1, keepdim=True).values
                z_hold_em = (b_em + F.softplus(hold_z - b_em)) if self.sp_hold_softplus else hold_z.clamp_min(b_em)
            else:
                hold_z = None
                z_hold_em = torch.full_like(sp_cos[..., :1], b_em)
            spl = torch.cat((z_hold_em, sp_sc * sp_cos), dim=-1)
            if self.training:
                if self.entmax_cones:
                    lam = min(self.sp_lam_cap, max(0.0, eff_sp / 0.40))
                    if self.sp_soft_hold_logit > 0.0:
                        b_soft = float(self.sp_soft_hold_logit)
                        z_hold_soft = (
                            ((b_soft + F.softplus(hold_z - b_soft)) if self.sp_hold_softplus else hold_z.clamp_min(b_soft))
                            if hold_z is not None
                            else torch.full_like(sp_cos[..., :1], b_soft)
                        )
                        spl_soft = torch.cat((z_hold_soft, self.sp_soft_cmd_scale * sp_cos), dim=-1)
                    elif abs(self.sp_soft_cmd_scale - sp_sc) > 1e-9:
                        spl_soft = torch.cat((z_hold_em, self.sp_soft_cmd_scale * sp_cos), dim=-1)
                    else:
                        spl_soft = spl
                    if self.st_hard_cones:
                        sp_soft = F.softmax(spl_soft, dim=-1)
                        if lam <= 0.0:
                            sp_fwd = sp_soft
                        else:
                            sp_em = _entmax15(spl, dim=-1)
                            sp_fwd = sp_em if lam >= 1.0 else ((1.0 - lam) * sp_soft + lam * sp_em)
                        return sp_soft + (sp_fwd - sp_soft).detach()
                    if lam <= 0.0:
                        return F.softmax(spl_soft, dim=-1)
                    sp_em = _entmax15(spl, dim=-1)
                    if lam >= 1.0:
                        return sp_em
                    return (1.0 - lam) * F.softmax(spl_soft, dim=-1) + lam * sp_em
                return F.softmax(spl, dim=-1)
            return F.one_hot(spl.argmax(dim=-1), 4).float()
        if self.proto_op:
            assert self.op_proj is not None and self.op_protos is not None and self.op_scale is not None and self.op_null_margin is not None
            u = F.normalize(self.op_proj(hn).float(), dim=-1)
            p_n = F.normalize(self.op_protos.float(), dim=-1)
            sc_op = self.op_scale.float().clamp(2.0, 24.0)
            m_null = self.op_null_margin.float().clamp(0.10, 0.85)
            op_l = sc_op * torch.matmul(u, p_n.transpose(0, 1))
            null_l = (sc_op * m_null).view(1, 1, 1).expand(hn.shape[0], hn.shape[1], 1)
            spl = torch.cat((null_l, op_l), dim=-1)
            return F.softmax(spl / tau, dim=-1) if self.training else F.one_hot(spl.argmax(dim=-1), 4).float()
        if self.decoupled_push:
            assert self.sp_push is not None and self.sp_pop is not None
            pl = self.sp_push(hn).float()
            ql = self.sp_pop(hn).float()
            pp = torch.sigmoid(pl / tau) if self.training else (pl > 0.0).float()
            pr = F.softmax(ql / tau, dim=-1) if self.training else F.one_hot(ql.argmax(dim=-1), 3).float()
            return torch.cat(((1.0 - pp) * pr[..., 0:1], pp, (1.0 - pp) * pr[..., 1:2], (1.0 - pp) * pr[..., 2:3]), dim=-1)
        assert self.sp is not None
        spl = self.sp(hn).float()
        if self.pure_entmax_gates:
            return _entmax15(spl, dim=-1)
        return F.softmax(spl / tau, dim=-1) if self.training else F.one_hot(spl.argmax(dim=-1), 4).float()

    def _stack_valid_trace(self, s0f_init: torch.Tensor, s1f_init: torch.Tensor, spp: torch.Tensor) -> torch.Tensor:
        s0_c, s1_c = s0f_init, s1f_init
        tr_v: list[torch.Tensor] = []
        for ti in range(int(spp.shape[1])):
            sp_t = spp[:, ti]
            pp_t = sp_t[:, 1:2]
            pop_t = sp_t[:, 2:3] + sp_t[:, 3:4]
            stay_t = 1.0 - pp_t - pop_t
            s0_c, s1_c = (stay_t * s0_c + pp_t + pop_t * s1_c).clamp(0.0, 1.0), (stay_t * s1_c + pp_t * s0_c).clamp(0.0, 1.0)
            tr_v.append(torch.cat((s0_c, s1_c), dim=-1))
        return torch.stack(tr_v, dim=1)

    def forward(
        self,
        h: torch.Tensor,
        x_emb: torch.Tensor,
        *,
        k_src: torch.Tensor | None = None,
        key_hist: torch.Tensor | None = None,
        state: dict[str, torch.Tensor] | None = None,
        wipe_ram: bool = False,
        temp: float = 0.5,
        sp_temp: float | None = None,
        trace: bool = False,
        force_dense_scan: bool = False,
        cone_prog: float | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        h_res = h
        if self.training and self.clamp_input_grad > 0.0:
            h = _clamp_input_grad(h, self.clamp_input_grad)
            x_emb = _clamp_input_grad(x_emb, self.clamp_input_grad)
        k_src = self._apply_hybrid_key(h, k_src, x_emb.dtype)
        tau = max(float(temp), 0.1)
        wg_tau = 1.0 if (self.wg_tau1 or self._use_cone) else tau
        tau_sp = tau if sp_temp is None else max(float(sp_temp), 0.1)
        use_split_sp_temp = bool(self.use_savepoint and sp_temp is not None and abs(tau_sp - tau) > 1e-9)
        use_rl_detach = bool(self.training and self.detach_reinforce)
        use_tx_detach = bool(self.training and self.detach_tx_only)
        use_custom_proj = bool(self.decoupled_push or self.proto_op or self._use_cone or self.pure_entmax_gates or self.key_mode != "sym4tap" or use_split_sp_temp or (self.depth_proj is not None) or self.wg_tau1 or self.rhit_gate or self.freeze_payload or self.use_v_write_ema or (self.clamp_input_grad > 0.0) or (self.sw_dku_scale > 0.0) or self.cow_overlay or self.kolmogorov_4t or self.sp_hold_softplus)
        if (
            _FUSED_SP_SCAN is not None
            and (not use_rl_detach)
            and (not use_tx_detach)
            and (not use_custom_proj)
            and (not force_dense_scan)
            and (not (h.shape[1] == 1 and (not self.training) and (not trace)))
            and (key_hist is None)
            and ((self.triton_scan == "on") or (self.triton_scan == "auto" and _HAS_TRITON_SCAN and h.is_cuda))
        ):
            out_f, st_f, tr_f = _FUSED_SP_SCAN(self, h, x_emb, k_src=k_src, state=state, wipe_ram=wipe_ram, temp=temp, trace=trace)
            kn_f = self.en(x_emb) if k_src is None else k_src.to(x_emb.dtype)
            b_f, t_f, dk_f = kn_f.shape
            if t_f >= 3:
                tr_f["next_key_hist"] = kn_f[:, -3:].detach().contiguous().clone()
            else:
                z_f = torch.zeros((b_f, 3 - t_f, dk_f), device=h.device, dtype=kn_f.dtype)
                tr_f["next_key_hist"] = torch.cat((z_f, kn_f.detach()), dim=1)
            return out_f, st_f, tr_f
        b, t, _ = h.shape
        dev = h.device
        need_rhit = bool(self.rhit_gate or self.use_v_write_ema)
        v_ema_pre = (self.v_write_ema.detach().clone() if self.training else self.v_write_ema) if self.use_v_write_ema else None
        if t == 1 and (not self.training) and (not trace) and (not force_dense_scan):
            st_in = self.init_state(b, dev) if (wipe_ram or state is None) else state
            kb, vb, occ = st_in["K"], st_in["V"], st_in["occ"]
            hn = self.hn(h)
            cn = self.en(x_emb)
            hn0 = hn[:, 0]
            cn0 = cn[:, 0]
            kn = cn if k_src is None else k_src.to(x_emb.dtype)
            kh_in = torch.zeros((b, 3, int(kn.shape[-1])), device=dev, dtype=kn.dtype) if key_hist is None else key_hist.to(device=dev, dtype=kn.dtype)
            kn_cat = torch.cat((kh_in, kn), dim=1)
            next_key_hist = kn_cat[:, -3:].detach()
            w_ctrl, b_ctrl, w_vp, op_pack = self.pack_eval_ctrl()
            ctrl = F.linear(hn0, w_ctrl.to(hn0.dtype), b_ctrl.to(hn0.dtype)).float()
            s0k = s0v = s0o = s0f = s1k = s1v = s1o = s1f = None
            spt0: torch.Tensor | None = None
            p_latch0: torch.Tensor | None = None
            gw0_al: torch.Tensor | None = None
            wg_l: torch.Tensor | None = None
            k_addr_out0: torch.Tensor | None = None
            if self._use_cone:
                assert op_pack is not None
                u_wg_c, u_sp_tc, u_latch_tc, u_sp_hold_tc = op_pack[0], op_pack[1], op_pack[2], op_pack[3]
                h_hat0 = self._cone_h_hat(h[:, 0])
                wg_cos0 = torch.matmul(h_hat0, u_wg_c).max(dim=-1).values if self.entmax_cones else (h_hat0 * u_wg_c).sum(dim=-1)
                wg_sc0 = self.wg_cone_scale_end
                if self.key_mode == "addr_latch":
                    latch_cos0 = torch.matmul(h_hat0, u_latch_tc).max(dim=-1).values
                    lw0 = torch.stack((torch.full_like(latch_cos0, wg_sc0 * 0.50), wg_sc0 * latch_cos0, wg_sc0 * wg_cos0), dim=-1)
                    w_1h = F.one_hot(lw0.argmax(dim=-1), 3).float()
                    p_latch0 = torch.zeros((b,), device=dev, dtype=torch.float32) if wipe_ram else w_1h[:, 1]
                    gw0_al = torch.zeros((b,), device=dev, dtype=torch.float32) if wipe_ram else w_1h[:, 2]
                else:
                    wg_l = wg_sc0 * (wg_cos0 - 0.50)
                rg_l = ctrl[:, 0]
                c_off = 1
                if self.use_savepoint:
                    s0k, s0v, s0o, s0f = st_in["S0_K"], st_in["S0_V"], st_in["S0_occ"], st_in["S0_valid"]
                    s1k, s1v, s1o, s1f = st_in["S1_K"], st_in["S1_V"], st_in["S1_occ"], st_in["S1_valid"]
                    sp_cos0 = torch.matmul(h_hat0, u_sp_tc)
                    sp_sc0 = self.sp_cone_scale
                    if self.sp_hold_proto is not None:
                        hz0 = sp_sc0 * torch.matmul(h_hat0, u_sp_hold_tc).max(dim=-1, keepdim=True).values
                        z_hold0 = (sp_sc0 * 0.55 + F.softplus(hz0 - sp_sc0 * 0.55)) if self.sp_hold_softplus else hz0.clamp_min(sp_sc0 * 0.55)
                    else:
                        z_hold0 = torch.full_like(sp_cos0[:, :1], sp_sc0 * 0.55)
                    sp_l0 = torch.cat((z_hold0, sp_sc0 * sp_cos0), dim=-1)
                    spt0 = F.one_hot(sp_l0.argmax(dim=-1), 4).float()
            else:
                if self.key_mode == "addr_latch":
                    w_1h = F.one_hot(ctrl[:, 0:3].argmax(dim=-1), 3).float()
                    p_latch0 = torch.zeros((b,), device=dev, dtype=torch.float32) if wipe_ram else w_1h[:, 1]
                    gw0_al = torch.zeros((b,), device=dev, dtype=torch.float32) if wipe_ram else w_1h[:, 2]
                    rg_l = ctrl[:, 3]
                    c_off = 4
                else:
                    wg_l = ctrl[:, 0]
                    rg_l = ctrl[:, 1]
                    c_off = 2
                if self.use_savepoint:
                    s0k, s0v, s0o, s0f = st_in["S0_K"], st_in["S0_V"], st_in["S0_occ"], st_in["S0_valid"]
                    s1k, s1v, s1o, s1f = st_in["S1_K"], st_in["S1_V"], st_in["S1_occ"], st_in["S1_valid"]
                    if self.proto_op:
                        assert op_pack is not None
                        p_nt, sc_op_c, m_null_c = op_pack[0], op_pack[1], op_pack[2]
                        u0 = F.normalize(ctrl[:, c_off : c_off + self.d_op], dim=-1)
                        op_l0 = sc_op_c * torch.matmul(u0, p_nt)
                        null_l0 = (sc_op_c * m_null_c).view(1, 1).expand(b, 1)
                        spt0 = F.one_hot(torch.cat((null_l0, op_l0), dim=-1).argmax(dim=-1), 4).float()
                        c_off += self.d_op
                    elif self.decoupled_push:
                        pp0 = (ctrl[:, c_off : c_off + 1] > 0.0).float()
                        pr0 = F.one_hot(ctrl[:, c_off + 1 : c_off + 4].argmax(dim=-1), 3).float()
                        spt0 = torch.cat(((1.0 - pp0) * pr0[:, 0:1], pp0, (1.0 - pp0) * pr0[:, 1:2], (1.0 - pp0) * pr0[:, 2:3]), dim=-1)
                        c_off += 4
                    else:
                        spt0 = _entmax15(ctrl[:, c_off : c_off + 4], dim=-1) if self.pure_entmax_gates else F.one_hot(ctrl[:, c_off : c_off + 4].argmax(dim=-1), 4).float()
                        c_off += 4
            q_win0: torch.Tensor | None = None
            if self.key_mode == "conv4":
                assert self.conv_k_logits is not None and self.conv_q_logits is not None
                kf = kn_cat.float()
                wk = F.softmax(self.conv_k_logits.float(), dim=0)
                wq = F.softmax(self.conv_q_logits.float(), dim=0)
                k_in0 = (wk[0] * kf[:, 0] + wk[1] * kf[:, 1] + wk[2] * kf[:, 2] + wk[3] * kf[:, 3]).to(hn0.dtype)
                q_in0 = (wq[0] * kf[:, 0] + wq[1] * kf[:, 1] + wq[2] * kf[:, 2] + wq[3] * kf[:, 3]).to(hn0.dtype)
                kq0 = self.kp(torch.stack((k_in0, q_in0), dim=1)).float()
                kq0 = kq0 * torch.rsqrt((kq0 * kq0).sum(dim=-1, keepdim=True) + 1e-6)
                ka0, qa0 = kq0[:, 0], kq0[:, 1]
            elif self.key_mode == "addr_latch":
                assert p_latch0 is not None
                k_addr_in0 = st_in["K_addr"] if "K_addr" in st_in else torch.zeros((b, self.dm), device=dev, dtype=torch.float32)
                kc0 = self.kp(kn[:, 0]).float()
                kc0 = kc0 * torch.rsqrt((kc0 * kc0).sum(dim=-1, keepdim=True) + 1e-6)
                ka0 = k_addr_in0 * torch.rsqrt((k_addr_in0 * k_addr_in0).sum(dim=-1, keepdim=True).clamp_min(1e-2))
                q_win0 = ka0.unsqueeze(1)
                qa0 = torch.zeros_like(ka0)
                pl0 = p_latch0.unsqueeze(-1)
                k_addr_out0 = (1.0 - pl0) * k_addr_in0 + pl0 * kc0
            elif self.key_mode in ("ca33", "ca49_rec"):
                tw0 = F.softmax(ctrl[:, c_off : c_off + 4], dim=-1)
                kf = kn_cat.float()
                k_in0 = (tw0[:, 0:1] * kf[:, 3] + tw0[:, 1:2] * kf[:, 2] + tw0[:, 2:3] * kf[:, 1] + tw0[:, 3:4] * kf[:, 0]).to(hn0.dtype)
                if self.key_mode == "ca49_rec":
                    kq0 = self.kp(torch.stack((k_in0, kn_cat[:, 2], kn_cat[:, 1], kn_cat[:, 0]), dim=1)).float()
                    kq0 = kq0 * torch.rsqrt((kq0 * kq0).sum(dim=-1, keepdim=True) + 1e-6)
                    ka0, q_win0 = kq0[:, 0], kq0[:, 1:4]
                else:
                    kq0 = self.kp(torch.stack((k_in0, kn_cat[:, 2], kn_cat[:, 1]), dim=1)).float()
                    kq0 = kq0 * torch.rsqrt((kq0 * kq0).sum(dim=-1, keepdim=True) + 1e-6)
                    ka0, q_win0 = kq0[:, 0], kq0[:, 1:3]
                qa0 = torch.zeros_like(ka0)
            elif self.key_mode in ("ca49_past3", "ca49_past3_nobias"):
                tw0 = F.softmax(ctrl[:, c_off : c_off + 3], dim=-1)
                kf = kn_cat.float()
                k_in0 = (tw0[:, 0:1] * kf[:, 2] + tw0[:, 1:2] * kf[:, 1] + tw0[:, 2:3] * kf[:, 0]).to(hn0.dtype)
                kq0 = self.kp(torch.stack((k_in0, kn_cat[:, 2], kn_cat[:, 1], kn_cat[:, 0]), dim=1)).float()
                kq0 = kq0 * torch.rsqrt((kq0 * kq0).sum(dim=-1, keepdim=True) + 1e-6)
                ka0, q_win0 = kq0[:, 0], kq0[:, 1:4]
                qa0 = torch.zeros_like(ka0)
            elif self.key_mode == "sym3past":
                tw0 = F.softmax(ctrl[:, c_off : c_off + 3], dim=-1)
                tr0 = F.softmax(ctrl[:, c_off + 3 : c_off + 6], dim=-1)
                kf = kn_cat.float()
                k_in0 = (tw0[:, 0:1] * kf[:, 2] + tw0[:, 1:2] * kf[:, 1] + tw0[:, 2:3] * kf[:, 0]).to(hn0.dtype)
                q_in0 = (tr0[:, 0:1] * kf[:, 2] + tr0[:, 1:2] * kf[:, 1] + tr0[:, 2:3] * kf[:, 0]).to(hn0.dtype)
                kq0 = self.kp(torch.stack((k_in0, q_in0), dim=1)).float()
                kq0 = kq0 * torch.rsqrt((kq0 * kq0).sum(dim=-1, keepdim=True) + 1e-6)
                ka0, qa0 = kq0[:, 0], kq0[:, 1]
            else:
                tw0 = F.softmax(ctrl[:, c_off : c_off + 4], dim=-1)
                tr0 = F.softmax(ctrl[:, c_off + 4 : c_off + 8], dim=-1)
                kf = kn_cat.float()
                k_in0 = (tw0[:, 0:1] * kf[:, 3] + tw0[:, 1:2] * kf[:, 2] + tw0[:, 2:3] * kf[:, 1] + tw0[:, 3:4] * kf[:, 0]).to(hn0.dtype)
                q_in0 = (tr0[:, 0:1] * kf[:, 3] + tr0[:, 1:2] * kf[:, 2] + tr0[:, 2:3] * kf[:, 1] + tr0[:, 3:4] * kf[:, 0]).to(hn0.dtype)
                kq0 = self.kp(torch.stack((k_in0, q_in0), dim=1)).float()
                kq0 = kq0 * torch.rsqrt((kq0 * kq0).sum(dim=-1, keepdim=True) + 1e-6)
                ka0, qa0 = kq0[:, 0], kq0[:, 1]
            va0 = (
                F.linear(torch.cat((cn0, hn0), dim=-1), w_vp.to(hn0.dtype)).float()
                if w_vp is not None
                else self.vp(cn0).float()
            )
            if gw0_al is not None:
                gw0 = gw0_al
            else:
                assert wg_l is not None
                if wipe_ram:
                    gw0 = torch.zeros((b,), device=dev, dtype=torch.float32)
                elif self.pure_entmax_gates:
                    gw0 = _entmax15(torch.stack((torch.zeros_like(wg_l), wg_l), dim=-1), dim=-1)[..., 1]
                elif self.entmax_cones:
                    gw0 = (wg_l > 0.0).float()
                else:
                    gw0 = (torch.sigmoid(wg_l / wg_tau) > 0.5).float()
            sc = self.scale.clamp(2.0, 32.0)
            th = self.thresh.clamp(0.60, 0.95)
            rec_b0 = self._ca49_rec_bias if self.key_mode in ("ca49_rec", "ca49_past3") else None
            q_win0_eff = q_win0 if q_win0 is not None else (qa0.unsqueeze(1) if need_rhit else None)
            r_hit0: torch.Tensor | None = None
            cow_t1_out: dict[str, torch.Tensor] | None = None
            if self.cow_overlay:
                assert spt0 is not None
                occ_k0 = st_in["occ_k"]
                v0_0, v1_0, v2_0 = st_in["V0"], st_in["V1"], st_in["V2"]
                m0_0, m1_0, m2_0 = st_in["M0"], st_in["M1"], st_in["M2"]
                dep0 = st_in["depth"]
                if (state is not None) and (not wipe_ram):
                    v0_0, v1_0, v2_0, m0_0, m1_0, m2_0 = _cow_sync_external_v_mutation(
                        st_in, v0_0, v1_0, v2_0, m0_0, m1_0, m2_0, dep0,
                    )
                g_m0 = 1.0 - gw0.detach()
                p_pu0, p_rb0, p_rl0 = g_m0 * spt0[:, 1], g_m0 * spt0[:, 2], g_m0 * spt0[:, 3]
                d0_0, d1_0, d2_0 = dep0[:, 0], dep0[:, 1], dep0[:, 2]
                mg10 = (p_rl0 * d1_0).unsqueeze(-1) * m1_0
                mg21 = (p_rl0 * d2_0).unsqueeze(-1) * m2_0
                v0_0 = (1.0 - mg10.unsqueeze(-1)) * v0_0 + mg10.unsqueeze(-1) * v1_0
                m0_0 = (m0_0 + mg10 * (1.0 - m0_0)).clamp(0.0, 1.0)
                v1_0 = (1.0 - mg21.unsqueeze(-1)) * v1_0 + mg21.unsqueeze(-1) * v2_0
                m1_0 = (m1_0 + mg21 * (1.0 - m1_0)).clamp(0.0, 1.0)
                c1_0 = ((p_rb0 + p_rl0) * d1_0 + p_pu0 * d0_0).clamp(0.0, 1.0).unsqueeze(-1)
                c2_0 = ((p_rb0 + p_rl0) * d2_0 + p_pu0 * d1_0).clamp(0.0, 1.0).unsqueeze(-1)
                v1_0, m1_0 = v1_0 * (1.0 - c1_0.unsqueeze(-1)), m1_0 * (1.0 - c1_0)
                v2_0, m2_0 = v2_0 * (1.0 - c2_0.unsqueeze(-1)), m2_0 * (1.0 - c2_0)
                occ_k0 = (1.0 - (1.0 - m0_0) * (1.0 - m1_0) * (1.0 - m2_0)).clamp(0.0, 1.0).detach()
                ph0 = (1.0 - p_pu0 - p_rb0 - p_rl0).clamp(0.0, 1.0)
                dep_r0 = torch.stack((
                    (ph0 + p_rb0 + p_rl0) * d0_0 + (p_rb0 + p_rl0) * d1_0,
                    p_pu0 * d0_0 + ph0 * d1_0 + (p_rb0 + p_rl0) * d2_0,
                    p_pu0 * d1_0 + (ph0 + p_pu0) * d2_0,
                ), dim=-1)
                dep0 = dep_r0 / dep_r0.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                ve0, pe0 = _cow_mvcc_eff(v0_0, v1_0, v2_0, m0_0, m1_0, m2_0, dep0)
                ku0 = kb / kb.norm(dim=-1, keepdim=True).clamp_min(0.1)
                nullc0 = self._nullc.expand(b, 1)
                if q_win0_eff is not None:
                    r0_p, ar0_p = _ca_read(q_win0_eff, kb, ve0, pe0, sc, nullc0, rec_bias=rec_b0)
                    read0 = r0_p.unsqueeze(1)
                    r_hit0 = ar0_p.sum(dim=-1, keepdim=True).unsqueeze(1)
                else:
                    sr0 = (ku0 * qa0.unsqueeze(1)).sum(dim=-1)
                    lg0 = torch.where(pe0 > 0.05, sr0 * sc, torch.full_like(sr0, -100.0))
                    lm0 = torch.maximum(lg0.max(dim=-1, keepdim=True).values, nullc0)
                    ex0 = torch.exp(lg0 - lm0)
                    ar0 = ex0 / (ex0.sum(dim=-1, keepdim=True) + torch.exp(nullc0 - lm0))
                    read0 = (ar0.unsqueeze(-1) * ve0).sum(dim=1, keepdim=True)
                    r_hit0 = ar0.sum(dim=-1, keepdim=True).unsqueeze(1)
                sw0 = torch.where(occ_k0 > 0.05, (ku0 * ka0.unsqueeze(1)).sum(dim=-1), torch.full_like(occ_k0, -2.0))
                hit0 = (sw0.max(dim=-1).values > th).float()
                fs0 = -12.0 * occ_k0 - self._prior
                af0 = F.one_hot(fs0.argmax(dim=-1), self.ns).float()
                ah0 = F.one_hot(sw0.argmax(dim=-1), self.ns).float()
                fr0 = (1.0 - occ_k0).clamp(0.0, 1.0) if self.protect_occupied else torch.ones_like(occ_k0)
                wh0 = hit0.unsqueeze(-1) * gw0.unsqueeze(-1) * ah0
                al0 = (1.0 - hit0).unsqueeze(-1) * gw0.unsqueeze(-1) * af0 * fr0
                kb = kb + al0.unsqueeze(-1) * (ka0.unsqueeze(1) - kb)
                occ_k0 = (1.0 - (1.0 - occ_k0) * (1.0 - al0.clamp(0.0, 1.0))).clamp(0.0, 1.0)
                awe0 = wh0 + al0
                w0_0, w1_0, w2_0 = dep0[:, 0:1] * awe0, dep0[:, 1:2] * awe0, dep0[:, 2:3] * awe0
                v0_0 = (1.0 - w0_0.unsqueeze(-1)) * v0_0 + w0_0.unsqueeze(-1) * va0.unsqueeze(1)
                m0_0 = (m0_0 + w0_0 * (1.0 - m0_0)).clamp(0.0, 1.0)
                v1_0 = (1.0 - w1_0.unsqueeze(-1)) * v1_0 + w1_0.unsqueeze(-1) * va0.unsqueeze(1)
                m1_0 = (m1_0 + w1_0 * (1.0 - m1_0)).clamp(0.0, 1.0)
                v2_0 = (1.0 - w2_0.unsqueeze(-1)) * v2_0 + w2_0.unsqueeze(-1) * va0.unsqueeze(1)
                m2_0 = (m2_0 + w2_0 * (1.0 - m2_0)).clamp(0.0, 1.0)
                cow_t1_out = _cow_pack_state(kb, occ_k0, v0_0, v1_0, v2_0, m0_0, m1_0, m2_0, dep0)
                s0f = cow_t1_out["S0_valid"]
                s1f = cow_t1_out["S1_valid"]
            elif self.kolmogorov_4t:
                assert spt0 is not None
                d0_0, d1_0, d2_0 = st_in["d0"], st_in["d1"], st_in["d2"]
                m0c_0, m1s0_0, m1c_0 = st_in["M0_c"], st_in["M1_s0"], st_in["M1_c"]
                m2s1_0, m2s0_0, m2c_0 = st_in["M2_s1"], st_in["M2_s0"], st_in["M2_c"]
                o0c_0, o1s0_0, o1c_0 = st_in["O0_c"], st_in["O1_s0"], st_in["O1_c"]
                o2s1_0, o2s0_0, o2c_0 = st_in["O2_s1"], st_in["O2_s0"], st_in["O2_c"]
                if (state is not None) and (not wipe_ram):
                    m0c_0, m1s0_0, m1c_0, m2s1_0, m2s0_0, m2c_0, o0c_0, o1s0_0, o1c_0, o2s1_0, o2s0_0, o2c_0 = _kolmo_sync_external_v_mutation(
                        st_in, d0_0, d1_0, d2_0, m0c_0, m1s0_0, m1c_0, m2s1_0, m2s0_0, m2c_0, o0c_0, o1s0_0, o1c_0, o2s1_0, o2s0_0, o2c_0,
                    )
                nullc0 = self._nullc.expand(b, 1)
                if q_win0_eff is not None:
                    ve0_r = m0c_0 + m1c_0 + m2c_0
                    oe0_r = (o0c_0 + o1c_0 + o2c_0).clamp(0.0, 1.0)
                    if self.occ_weighted_read:
                        r0_p, ar0_p = _ca_read_occ_weighted(q_win0_eff, kb, ve0_r, oe0_r, sc, nullc0, rec_bias=rec_b0)
                    else:
                        r0_p, ar0_p = _ca_read(q_win0_eff, kb, ve0_r, oe0_r, sc, nullc0, rec_bias=rec_b0, occ_thresh=1e-6)
                    read0 = r0_p.unsqueeze(1)
                    r_hit0 = ar0_p.sum(dim=-1, keepdim=True).unsqueeze(1)
                ph0, pp0, prb0, prl0 = spt0[:, 0:1], spt0[:, 1:2], spt0[:, 2:3], spt0[:, 3:4]
                pop0 = prb0 + prl0
                stay0_0, stay2_0 = ph0 + pop0, ph0 + pp0
                d0_n = stay0_0 * d0_0 + pop0 * d1_0
                d1_n = pp0 * d0_0 + ph0 * d1_0 + pop0 * d2_0
                d2_n = pp0 * d1_0 + stay2_0 * d2_0
                s0v0, s2v0 = stay0_0.unsqueeze(-1), stay2_0.unsqueeze(-1)
                phv0, ppv0 = ph0.unsqueeze(-1), pp0.unsqueeze(-1)
                rbv0, rlv0, popv0 = prb0.unsqueeze(-1), prl0.unsqueeze(-1), pop0.unsqueeze(-1)
                m0c_n = s0v0 * m0c_0 + rbv0 * m1s0_0 + rlv0 * m1c_0
                m1s0_n = ppv0 * m0c_0 + phv0 * m1s0_0 + popv0 * m2s1_0
                m1c_n = ppv0 * m0c_0 + phv0 * m1c_0 + rbv0 * m2s0_0 + rlv0 * m2c_0
                m2s1_n = ppv0 * m1s0_0 + s2v0 * m2s1_0
                m2s0_n = ppv0 * m1c_0 + s2v0 * m2s0_0
                m2c_n = ppv0 * m1c_0 + s2v0 * m2c_0
                o0c_n = stay0_0 * o0c_0 + prb0 * o1s0_0 + prl0 * o1c_0
                o1s0_n = pp0 * o0c_0 + ph0 * o1s0_0 + pop0 * o2s1_0
                o1c_n = pp0 * o0c_0 + ph0 * o1c_0 + prb0 * o2s0_0 + prl0 * o2c_0
                o2s1_n = pp0 * o1s0_0 + stay2_0 * o2s1_0
                o2s0_n = pp0 * o1c_0 + stay2_0 * o2s0_0
                o2c_n = pp0 * o1c_0 + stay2_0 * o2c_0
                d0_0, d1_0, d2_0 = d0_n, d1_n, d2_n
                m0c_0, m1s0_0, m1c_0, m2s1_0, m2s0_0, m2c_0 = m0c_n, m1s0_n, m1c_n, m2s1_n, m2s0_n, m2c_n
                o0c_0, o1s0_0, o1c_0, o2s1_0, o2s0_0, o2c_0 = o0c_n, o1s0_n, o1c_n, o2s1_n, o2s0_n, o2c_n
                ku0 = kb / kb.norm(dim=-1, keepdim=True).clamp_min(0.1)
                if q_win0_eff is None:
                    ve0_r = m0c_0 + m1c_0 + m2c_0
                    oe0_r = (o0c_0 + o1c_0 + o2c_0).clamp(0.0, 1.0)
                    sr0 = (ku0 * qa0.unsqueeze(1)).sum(dim=-1)
                    if self.occ_weighted_read:
                        sr0_sc = sr0 * sc
                        lm0 = torch.maximum(sr0_sc.max(dim=-1, keepdim=True).values, nullc0)
                        e_s0 = torch.exp(sr0_sc - lm0)
                        s_p0 = (oe0_r * e_s0).sum(dim=-1, keepdim=True) + torch.exp(nullc0 - lm0)
                        w_r0 = e_s0 / ((1.0 - oe0_r) * e_s0 + s_p0)
                        read0 = (w_r0.unsqueeze(-1) * ve0_r).sum(dim=1, keepdim=True)
                        r_hit0 = (oe0_r * w_r0).sum(dim=-1, keepdim=True).unsqueeze(1)
                    else:
                        lg0 = torch.where(oe0_r > 1e-6, sr0 * sc, torch.full_like(sr0, -100.0))
                        lm0 = torch.maximum(lg0.max(dim=-1, keepdim=True).values, nullc0)
                        ex0 = torch.exp(lg0 - lm0)
                        ar0 = ex0 / (ex0.sum(dim=-1, keepdim=True) + torch.exp(nullc0 - lm0))
                        read0 = (ar0.unsqueeze(-1) * ve0_r).sum(dim=1, keepdim=True)
                        r_hit0 = ar0.sum(dim=-1, keepdim=True).unsqueeze(1)
                k_occ0 = _kolmo_occ_k(o0c_0, o1s0_0, o1c_0, o2s1_0, o2s0_0, o2c_0).detach()
                sw0 = torch.where(k_occ0 > 0.05, (ku0 * ka0.unsqueeze(1)).sum(dim=-1), torch.full_like(k_occ0, -2.0))
                hit0 = (sw0.max(dim=-1).values > th).float()
                fs0 = -12.0 * k_occ0 - self._prior
                af0 = F.one_hot(fs0.argmax(dim=-1), self.ns).float()
                ah0 = F.one_hot(sw0.argmax(dim=-1), self.ns).float()
                fr0 = (1.0 - k_occ0).clamp(0.0, 1.0) if self.protect_occupied else torch.ones_like(k_occ0)
                wh0 = hit0.unsqueeze(-1) * gw0.unsqueeze(-1) * ah0
                al0 = (1.0 - hit0).unsqueeze(-1) * gw0.unsqueeze(-1) * af0 * fr0
                wv0 = (wh0 + al0).clamp(0.0, 1.0)
                kb = kb + al0.unsqueeze(-1) * (ka0.unsqueeze(1) - kb)
                wvu0 = wv0.unsqueeze(-1)
                vtu0 = va0.unsqueeze(1)
                m0c_0 = (1.0 - wvu0) * m0c_0 + wvu0 * (d0_0.unsqueeze(-1) * vtu0)
                m1c_0 = (1.0 - wvu0) * m1c_0 + wvu0 * (d1_0.unsqueeze(-1) * vtu0)
                m2c_0 = (1.0 - wvu0) * m2c_0 + wvu0 * (d2_0.unsqueeze(-1) * vtu0)
                o0c_0 = (1.0 - wv0) * o0c_0 + wv0 * d0_0
                o1c_0 = (1.0 - wv0) * o1c_0 + wv0 * d1_0
                o2c_0 = (1.0 - wv0) * o2c_0 + wv0 * d2_0
                cow_t1_out = _kolmo_pack_state(kb, d0_0, d1_0, d2_0, m0c_0, m1s0_0, m1c_0, m2s1_0, m2s0_0, m2c_0, o0c_0, o1s0_0, o1c_0, o2s1_0, o2s0_0, o2c_0)
                s0f = cow_t1_out["S0_valid"]
                s1f = cow_t1_out["S1_valid"]
            elif _FUSED_STEP_T1 is not None and _HAS_TRITON_SCAN and kb.is_cuda:
                r0_ca: torch.Tensor | None = None
                if q_win0_eff is not None:
                    r0_ca, ar0_ca = _ca_read(q_win0_eff, kb, vb, occ, sc, self._nullc.expand(b, 1), rec_bias=rec_b0)
                    r_hit0 = ar0_ca.sum(dim=-1, keepdim=True).unsqueeze(1)
                r0_f, kb_o, vb_o, occ_o, s0k, s0v, s0o, s0f, s1k, s1v, s1o, s1f = _FUSED_STEP_T1(
                    qa0, ka0, va0, gw0, spt0,
                    kb, vb, occ, s0k, s0v, s0o, s0f, s1k, s1v, s1o, s1f,
                    sc, th, self._prior.squeeze(0), self._nullc.reshape(()),
                    use_sp=self.use_savepoint, protect_occ=self.protect_occupied,
                )
                assert r0_f is not None and kb_o is not None and vb_o is not None and occ_o is not None
                read0 = (r0_ca if r0_ca is not None else r0_f).unsqueeze(1)
                kb, vb, occ = kb_o, vb_o, occ_o
            else:
                nullc0 = self._nullc.expand(b, 1)
                read0_ca: torch.Tensor | None = None
                r_hit0_ca: torch.Tensor | None = None
                if q_win0_eff is not None:
                    r0_ca_p, ar0_ca_p = _ca_read(q_win0_eff, kb, vb, occ, sc, nullc0, rec_bias=rec_b0)
                    read0_ca = r0_ca_p.unsqueeze(1)
                    r_hit0_ca = ar0_ca_p.sum(dim=-1, keepdim=True).unsqueeze(1)
                if self.use_savepoint and spt0 is not None and s0k is not None and s0v is not None and s0o is not None and s0f is not None and s1k is not None and s1v is not None and s1o is not None and s1f is not None:
                    s0a = s0f.clamp(0.0, 1.0)
                    pp = spt0[:, 1].view(b, 1, 1)
                    prb_r = spt0[:, 2].view(b, 1, 1)
                    prel = spt0[:, 3].view(b, 1, 1)
                    prb = prb_r * s0a.unsqueeze(-1)
                    ppo, prbo = pp.squeeze(-1), prb_r.squeeze(-1) * s0a
                    pop, popo = prb_r + prel, (prb_r + prel).squeeze(-1)
                    kb, s0k, s1k = (1.0 - prb) * kb + prb * s0k, (1.0 - pp - pop) * s0k + pp * kb + pop * s1k, (1.0 - pp - pop) * s1k + pp * s0k
                    vb, s0v, s1v = (1.0 - prb) * vb + prb * s0v, (1.0 - pp - pop) * s0v + pp * vb + pop * s1v, (1.0 - pp - pop) * s1v + pp * s0v
                    occ, s0o, s1o = (1.0 - prbo) * occ + prbo * s0o, (1.0 - ppo - popo) * s0o + ppo * occ + popo * s1o, (1.0 - ppo - popo) * s1o + ppo * s0o
                    s0f, s1f = ((1.0 - ppo - popo) * s0f + ppo + popo * s1f).clamp(0.0, 1.0), ((1.0 - ppo - popo) * s1f + ppo * s0f).clamp(0.0, 1.0)
                ku = kb / kb.norm(dim=-1, keepdim=True).clamp_min(0.1)
                if read0_ca is not None:
                    read0 = read0_ca
                    r_hit0 = r_hit0_ca
                else:
                    sr = (ku * qa0.unsqueeze(1)).sum(dim=-1)
                    lg_r = torch.where(occ > 0.05, sr * sc, torch.full_like(sr, -100.0))
                    lm = torch.maximum(lg_r.max(dim=-1, keepdim=True).values, nullc0)
                    ex = torch.exp(lg_r - lm)
                    ar = ex / (ex.sum(dim=-1, keepdim=True) + torch.exp(nullc0 - lm))
                    read0 = (ar.unsqueeze(-1) * vb).sum(dim=1, keepdim=True)
                    r_hit0 = ar.sum(dim=-1, keepdim=True).unsqueeze(1)
                sw = torch.where(occ > 0.05, (ku * ka0.unsqueeze(1)).sum(dim=-1), torch.full_like(occ, -2.0))
                hit = (sw.max(dim=-1).values > th).float()
                fs = -12.0 * occ - self._prior
                af = F.one_hot(fs.argmax(dim=-1), self.ns).float()
                a_hit = F.one_hot(sw.argmax(dim=-1), self.ns).float()
                free_room = (1.0 - occ).clamp(0.0, 1.0) if self.protect_occupied else torch.ones_like(occ)
                w_hit = hit.unsqueeze(-1) * gw0.unsqueeze(-1) * a_hit
                al = (1.0 - hit).unsqueeze(-1) * gw0.unsqueeze(-1) * af * free_room
                kb = kb + al.unsqueeze(-1) * (ka0.unsqueeze(1) - kb)
                vb = vb + (w_hit + al).unsqueeze(-1) * (va0.unsqueeze(1) - vb)
                occ = (1.0 - (1.0 - occ) * (1.0 - al.clamp(0.0, 1.0))).clamp(0.0, 1.0)
            gr = torch.sigmoid(rg_l).unsqueeze(1)
            if v_ema_pre is not None:
                assert r_hit0 is not None
                read0_eff = read0 - r_hit0 * v_ema_pre.to(device=read0.device, dtype=read0.dtype)
            else:
                read0_eff = read0
            h_rms = h.detach().float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt().to(h.dtype)
            if self.rhit_gate:
                assert r_hit0 is not None
                op_out0 = self.op(read0_eff.to(h.dtype))
                if self.out_norm is not None:
                    op_out0 = self.out_norm(op_out0)
                ram_delta = (gr.unsqueeze(-1).to(h.dtype) * r_hit0.to(h.dtype)) * op_out0 * h_rms
            else:
                assert self.out_norm is not None
                r_rms = read0_eff.float().pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
                miss_gate = (r_rms / (r_rms + 0.5)).to(h.dtype)
                ram_delta = (gr.unsqueeze(-1).to(h.dtype) * miss_gate) * self.out_norm(self.op(read0_eff.to(h.dtype))) * h_rms
            alpha_t0 = torch.tanh(self.ram_alpha).to(h.dtype)
            out = h + alpha_t0 * ram_delta
            if self.depth_proj is not None and (not wipe_ram) and s0f is not None and s1f is not None:
                sv0 = torch.cat((s0f, s1f), dim=-1).unsqueeze(1).to(h.dtype)
                out = out + alpha_t0 * h_rms * self.depth_proj(sv0)
            if cow_t1_out is not None:
                st_out = cow_t1_out
            else:
                st_out = {"K": kb, "V": vb, "occ": occ}
                if self.use_savepoint and s0k is not None and s0v is not None and s0o is not None and s0f is not None and s1k is not None and s1v is not None and s1o is not None and s1f is not None:
                    st_out.update({
                        "S0_K": s0k, "S0_V": s0v, "S0_occ": s0o, "S0_valid": s0f,
                        "S1_K": s1k, "S1_V": s1v, "S1_occ": s1o, "S1_valid": s1f,
                    })
            if k_addr_out0 is not None:
                st_out["K_addr"] = k_addr_out0
            return out, st_out, {
                "read_slots": None,
                "write_slots": None,
                "reader_steps": 1,
                "wipe_ram_mode": "enabled_reader_zeroed_bank" if wipe_ram else "normal",
                "ram_alpha": None,
                "next_key_hist": next_key_hist,
            }
        st = self.init_state(b, dev) if (wipe_ram or state is None) else {k: v.clone() for k, v in state.items()}

        hn = self.hn(h)
        cn = self.en(x_emb)
        kn = cn if k_src is None else k_src.to(x_emb.dtype)
        dk_in = int(kn.shape[-1])
        kh_in = torch.zeros((b, 3, dk_in), device=dev, dtype=kn.dtype) if key_hist is None else key_hist.to(device=dev, dtype=kn.dtype)
        kn_cat = torch.cat((kh_in, kn), dim=1)
        next_key_hist = kn_cat[:, -3:].detach().contiguous().clone() if t > 1 else kn_cat[:, -3:].detach()
        q_win: torch.Tensor | None = None
        k_addr_out: torch.Tensor | None = None
        ca_rec_b: torch.Tensor | None = self._ca49_rec_bias if self.key_mode in ("ca49_rec", "ca49_past3") else None
        if self.key_mode == "addr_latch":
            p_latch, gw = self._compute_addr_latch_gates(h, hn, wg_tau, wipe_ram, cone_prog=cone_prog)
            l2 = lambda z: z * torch.rsqrt((z * z).sum(dim=-1, keepdim=True) + 1e-6)
            k_cand = l2(self.kp(kn).float())
            k_addr_in = st["K_addr"] if "K_addr" in st else torch.zeros((b, self.dm), device=dev, dtype=torch.float32)
            k_addr_pre, k_addr_out = self._latch_k_addr_scan(k_addr_in, k_cand, p_latch)
            ka = k_addr_pre * torch.rsqrt((k_addr_pre * k_addr_pre).sum(dim=-1, keepdim=True).clamp_min(1e-2))
            q_win = ka.unsqueeze(2)
            qa = torch.zeros_like(ka)
        elif self.key_mode in ("ca33", "ca49_rec", "ca49_past3", "ca49_past3_nobias"):
            ka, q_win = self._project_ca_kq(hn, kn_cat)
            qa = torch.zeros_like(ka)
            gw = self._compute_gw(h, hn, wg_tau, wipe_ram, cone_prog=cone_prog)
        else:
            k_in, q_in = self._project_kq_in(hn, kn_cat)
            l2 = lambda z: z * torch.rsqrt((z * z).sum(dim=-1, keepdim=True) + 1e-6)
            ka = l2(self.kp(k_in).float())
            qa = l2(self.kp(q_in).float())
            gw = self._compute_gw(h, hn, wg_tau, wipe_ram, cone_prog=cone_prog)
        q_win_eff = q_win if q_win is not None else (qa.unsqueeze(2) if need_rhit else None)

        gr = torch.sigmoid(self.rg(hn).float()).squeeze(-1)
        va_all = self.vp(cn).float() + (self.vp_h(hn).float() if self.vp_h is not None else 0.0)
        if self.freeze_payload:
            va_all = va_all.detach()

        spp = self._compute_spp(hn, tau_sp, h=h, cone_prog=cone_prog)
        if self.entmax_cones and self.training and torch.is_grad_enabled():
            assert self.h_ema is not None
            with torch.no_grad():
                self.h_ema.mul_(0.99).add_(h.detach().float().mean(dim=(0, 1)), alpha=0.01)

        kb, vb, occ = st["K"], st["V"], st["occ"]
        s0k = st["S0_K"] if self.use_savepoint else None
        s0v = st["S0_V"] if self.use_savepoint else None
        s0o = st["S0_occ"] if self.use_savepoint else None
        s0f = st["S0_valid"] if self.use_savepoint else None
        s1k = st["S1_K"] if self.use_savepoint else None
        s1v = st["S1_V"] if self.use_savepoint else None
        s1o = st["S1_occ"] if self.use_savepoint else None
        s1f = st["S1_valid"] if self.use_savepoint else None
        s0f_init, s1f_init = s0f, s1f
        spp_trace: torch.Tensor | None = None
        sc = self.scale.clamp(2.0, 32.0)
        th = self.thresh.clamp(0.60, 0.95)
        prior = self._prior
        nullc = self._nullc.expand(b, 1)

        read_slots: torch.Tensor | None = None
        write_slots: torch.Tensor | None = None
        reinforce_logp: torch.Tensor | None = None
        r_hit_all: torch.Tensor | None = None
        ka_s = ka.detach() if use_tx_detach else ka
        va_s = va_all.detach() if use_tx_detach else va_all
        gw_s = gw.detach() if use_tx_detach else gw
        spp_s = spp.detach() if (use_tx_detach and spp is not None) else spp
        th_s = th.detach() if use_tx_detach else th
        cow_st_out: dict[str, torch.Tensor] | None = None
        cow_sv_trace: torch.Tensor | None = None
        if self.cow_overlay:
            assert spp_s is not None
            occ_k = st["occ_k"]
            v0, v1, v2 = st["V0"], st["V1"], st["V2"]
            m0, m1, m2 = st["M0"], st["M1"], st["M2"]
            dep = st["depth"]
            if (not self.training) and (state is not None) and (not wipe_ram):
                v0, v1, v2, m0, m1, m2 = _cow_sync_external_v_mutation(st, v0, v1, v2, m0, m1, m2, dep)
            qa_u = qa.unbind(1)
            q_win_u = q_win_eff.unbind(1) if q_win_eff is not None else None
            ka_u = ka_s.unbind(1)
            va_u = va_s.unbind(1)
            gw_u = gw_s.unbind(1)
            sp_u = spp_s.unbind(1)
            reads_lc: list[torch.Tensor] = []
            rh_lc: list[torch.Tensor] = []
            rs_lc: list[torch.Tensor] = []
            ws_lc: list[torch.Tensor] = []
            sv_lc: list[torch.Tensor] = []
            for ti in range(t):
                kt, vt, gwt, spt = ka_u[ti], va_u[ti], gw_u[ti], sp_u[ti]
                g_m = 1.0 - gwt.detach()
                p_pu, p_rb, p_rl = g_m * spt[:, 1], g_m * spt[:, 2], g_m * spt[:, 3]
                d0, d1, d2 = dep[:, 0], dep[:, 1], dep[:, 2]
                mg10 = (p_rl * d1).unsqueeze(-1) * m1
                mg21 = (p_rl * d2).unsqueeze(-1) * m2
                v0 = (1.0 - mg10.unsqueeze(-1)) * v0 + mg10.unsqueeze(-1) * v1
                m0 = (m0 + mg10 * (1.0 - m0)).clamp(0.0, 1.0)
                v1 = (1.0 - mg21.unsqueeze(-1)) * v1 + mg21.unsqueeze(-1) * v2
                m1 = (m1 + mg21 * (1.0 - m1)).clamp(0.0, 1.0)
                c1 = ((p_rb + p_rl) * d1 + p_pu * d0).clamp(0.0, 1.0).unsqueeze(-1)
                c2 = ((p_rb + p_rl) * d2 + p_pu * d1).clamp(0.0, 1.0).unsqueeze(-1)
                v1, m1 = v1 * (1.0 - c1.unsqueeze(-1)), m1 * (1.0 - c1)
                v2, m2 = v2 * (1.0 - c2.unsqueeze(-1)), m2 * (1.0 - c2)
                occ_k = (1.0 - (1.0 - m0) * (1.0 - m1) * (1.0 - m2)).clamp(0.0, 1.0).detach()
                ph = (1.0 - p_pu - p_rb - p_rl).clamp(0.0, 1.0)
                dep_r = torch.stack((
                    (ph + p_rb + p_rl) * d0 + (p_rb + p_rl) * d1,
                    p_pu * d0 + ph * d1 + (p_rb + p_rl) * d2,
                    p_pu * d1 + (ph + p_pu) * d2,
                ), dim=-1)
                dep = dep_r / dep_r.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                ve, pe = _cow_mvcc_eff(v0, v1, v2, m0, m1, m2, dep)
                ku = kb / kb.detach().norm(dim=-1, keepdim=True).clamp_min(0.1)
                if q_win_u is not None:
                    r_ca, ar = _ca_read(q_win_u[ti], kb, ve, pe, sc, nullc, rec_bias=ca_rec_b)
                    reads_lc.append(r_ca)
                else:
                    sr = (ku * qa_u[ti].unsqueeze(1)).sum(dim=-1)
                    lg_r = torch.where(pe > 0.05, sr * sc, torch.full_like(sr, -100.0))
                    lm = torch.maximum(lg_r.max(dim=-1, keepdim=True).values, nullc)
                    ex = torch.exp(lg_r - lm)
                    ar = ex / (ex.sum(dim=-1, keepdim=True) + torch.exp(nullc - lm))
                    reads_lc.append((ar.unsqueeze(-1) * ve).sum(dim=1))
                if need_rhit:
                    rh_lc.append(ar.sum(dim=-1, keepdim=True))
                ku_sw = _scale_clamp_grad(ku, self.sw_dku_scale, 1.0)
                sw = torch.where(occ_k > 0.05, (ku_sw * kt.unsqueeze(1)).sum(dim=-1), torch.full_like(occ_k, -2.0))
                hit = torch.sigmoid(14.0 * (sw.max(dim=-1).values - th_s)) if self.training else (sw.max(dim=-1).values > th_s).float()
                fs = -12.0 * occ_k - prior
                fh = F.one_hot(fs.argmax(dim=-1), self.ns).float()
                fso = F.softmax(fs / max(tau, 0.2), dim=-1)
                af = fh if (not self.training) else (fso + (fh - fso).detach())
                a_hit = F.softmax(sw * sc, dim=-1) if self.training else F.one_hot(sw.argmax(dim=-1), self.ns).float()
                aw = hit.unsqueeze(-1) * a_hit + (1.0 - hit).unsqueeze(-1) * af
                if trace:
                    rs_lc.append(ar.argmax(dim=-1))
                    ws_lc.append(aw.argmax(dim=-1))
                free_room = (1.0 - occ_k).clamp(0.0, 1.0) if self.protect_occupied else torch.ones_like(occ_k)
                w_hit = hit.unsqueeze(-1) * gwt.unsqueeze(-1) * a_hit
                al = (1.0 - hit).unsqueeze(-1) * gwt.unsqueeze(-1) * af * free_room
                kb = kb + al.unsqueeze(-1) * (kt.unsqueeze(1) - kb)
                occ_k = (1.0 - (1.0 - occ_k) * (1.0 - al.clamp(0.0, 1.0))).clamp(0.0, 1.0)
                awe = w_hit + al
                w0, w1, w2 = dep[:, 0:1] * awe, dep[:, 1:2] * awe, dep[:, 2:3] * awe
                v0 = (1.0 - w0.unsqueeze(-1)) * v0 + w0.unsqueeze(-1) * vt.unsqueeze(1)
                m0 = (m0 + w0 * (1.0 - m0)).clamp(0.0, 1.0)
                v1 = (1.0 - w1.unsqueeze(-1)) * v1 + w1.unsqueeze(-1) * vt.unsqueeze(1)
                m1 = (m1 + w1 * (1.0 - m1)).clamp(0.0, 1.0)
                v2 = (1.0 - w2.unsqueeze(-1)) * v2 + w2.unsqueeze(-1) * vt.unsqueeze(1)
                m2 = (m2 + w2 * (1.0 - m2)).clamp(0.0, 1.0)
                if self.depth_proj is not None and not wipe_ram:
                    sv_lc.append(torch.cat(((dep[:, 1:2] + dep[:, 2:3]).clamp(0.0, 1.0), dep[:, 2:3].clamp(0.0, 1.0)), dim=-1))
            reads_all = torch.stack(reads_lc, dim=1)
            r_hit_all = torch.stack(rh_lc, dim=1) if need_rhit else None
            read_slots = torch.stack(rs_lc, dim=1) if trace else None
            write_slots = torch.stack(ws_lc, dim=1) if trace else None
            cow_sv_trace = torch.stack(sv_lc, dim=1) if sv_lc else None
            cow_st_out = _cow_pack_state(kb, occ_k, v0, v1, v2, m0, m1, m2, dep)
            spp_trace = spp_s
        elif self.kolmogorov_4t:
            assert spp_s is not None
            d0_k, d1_k, d2_k = st["d0"], st["d1"], st["d2"]
            m0c_k, m1s0_k, m1c_k = st["M0_c"], st["M1_s0"], st["M1_c"]
            m2s1_k, m2s0_k, m2c_k = st["M2_s1"], st["M2_s0"], st["M2_c"]
            o0c_k, o1s0_k, o1c_k = st["O0_c"], st["O1_s0"], st["O1_c"]
            o2s1_k, o2s0_k, o2c_k = st["O2_s1"], st["O2_s0"], st["O2_c"]
            if (not self.training) and (state is not None) and (not wipe_ram):
                m0c_k, m1s0_k, m1c_k, m2s1_k, m2s0_k, m2c_k, o0c_k, o1s0_k, o1c_k, o2s1_k, o2s0_k, o2c_k = _kolmo_sync_external_v_mutation(
                    st, d0_k, d1_k, d2_k, m0c_k, m1s0_k, m1c_k, m2s1_k, m2s0_k, m2c_k, o0c_k, o1s0_k, o1c_k, o2s1_k, o2s0_k, o2c_k,
                )
            if (not trace) and (not force_dense_scan) and t > 1 and (_FUSED_KOLMO_SCAN_FN is not None) and ((self.triton_scan == "on") or (self.triton_scan == "auto" and _HAS_TRITON_SCAN and h.is_cuda)):
                q_win_in = q_win_eff if q_win_eff is not None else qa.unsqueeze(2)
                read_pre_sp = bool(q_win_eff is not None)
                rb1_v = -0.20 if self.key_mode in ("ca49_rec", "ca49_past3") else 0.0
                rb2_v = -0.40 if self.key_mode in ("ca49_rec", "ca49_past3") else 0.0
                dep_in = torch.cat((d0_k, d1_k, d2_k), dim=-1)
                reads_all, rh_k4, dep_tr, kb, dep_out, m0c_k, m1s0_k, m1c_k, m2s1_k, m2s0_k, m2c_k, o0c_k, o1s0_k, o1c_k, o2s1_k, o2s0_k, o2c_k = _FUSED_KOLMO_SCAN_FN.apply(
                    q_win_in, ka_s, va_s, gw_s, spp_s,
                    kb, dep_in, m0c_k, m1s0_k, m1c_k, m2s1_k, m2s0_k, m2c_k, o0c_k, o1s0_k, o1c_k, o2s1_k, o2s0_k, o2c_k,
                    sc, th_s, bool(self.training), bool(self.protect_occupied), read_pre_sp, rb1_v, rb2_v, 0, self.sw_dku_scale, self.occ_weighted_read,
                )
                r_hit_all = rh_k4.unsqueeze(-1) if need_rhit else None
                d0_k, d1_k, d2_k = dep_out[:, 0:1], dep_out[:, 1:2], dep_out[:, 2:3]
                if self.depth_proj is not None and not wipe_ram:
                    cow_sv_trace = torch.cat(((dep_tr[..., 1:2] + dep_tr[..., 2:3]).clamp(0.0, 1.0), dep_tr[..., 2:3].clamp(0.0, 1.0)), dim=-1)
            else:
                qa_u = qa.unbind(1)
                q_win_u = q_win_eff.unbind(1) if q_win_eff is not None else None
                ka_u = ka_s.unbind(1)
                va_u = va_s.unbind(1)
                gw_u = gw_s.unbind(1)
                sp_u = spp_s.unbind(1)
                reads_lk: list[torch.Tensor] = []
                rh_lk: list[torch.Tensor] = []
                rs_lk: list[torch.Tensor] = []
                ws_lk: list[torch.Tensor] = []
                sv_lk: list[torch.Tensor] = []
                for ti in range(t):
                    kt, vt, gwt, spt = ka_u[ti], va_u[ti], gw_u[ti], sp_u[ti]
                    ar_pre: torch.Tensor | None = None
                    if q_win_u is not None:
                        ve_p = m0c_k + m1c_k + m2c_k
                        oe_p = (o0c_k + o1c_k + o2c_k).clamp(0.0, 1.0)
                        if self.occ_weighted_read:
                            r_ca, ar_pre = _ca_read_occ_weighted(q_win_u[ti], kb, ve_p, oe_p, sc, nullc, rec_bias=ca_rec_b)
                        else:
                            r_ca, ar_pre = _ca_read(q_win_u[ti], kb, ve_p, oe_p, sc, nullc, rec_bias=ca_rec_b, occ_thresh=1e-6)
                        reads_lk.append(r_ca)
                    ph, pp, prb, prl = spt[:, 0:1], spt[:, 1:2], spt[:, 2:3], spt[:, 3:4]
                    pop = prb + prl
                    stay0, stay2 = ph + pop, ph + pp
                    d0_n = stay0 * d0_k + pop * d1_k
                    d1_n = pp * d0_k + ph * d1_k + pop * d2_k
                    d2_n = pp * d1_k + stay2 * d2_k
                    s0_v, s2_v = stay0.unsqueeze(-1), stay2.unsqueeze(-1)
                    ph_v, pp_v = ph.unsqueeze(-1), pp.unsqueeze(-1)
                    rb_v, rl_v, pop_v = prb.unsqueeze(-1), prl.unsqueeze(-1), pop.unsqueeze(-1)
                    m0c_n = s0_v * m0c_k + rb_v * m1s0_k + rl_v * m1c_k
                    m1s0_n = pp_v * m0c_k + ph_v * m1s0_k + pop_v * m2s1_k
                    m1c_n = pp_v * m0c_k + ph_v * m1c_k + rb_v * m2s0_k + rl_v * m2c_k
                    m2s1_n = pp_v * m1s0_k + s2_v * m2s1_k
                    m2s0_n = pp_v * m1c_k + s2_v * m2s0_k
                    m2c_n = pp_v * m1c_k + s2_v * m2c_k
                    o0c_n = stay0 * o0c_k + prb * o1s0_k + prl * o1c_k
                    o1s0_n = pp * o0c_k + ph * o1s0_k + pop * o2s1_k
                    o1c_n = pp * o0c_k + ph * o1c_k + prb * o2s0_k + prl * o2c_k
                    o2s1_n = pp * o1s0_k + stay2 * o2s1_k
                    o2s0_n = pp * o1c_k + stay2 * o2s0_k
                    o2c_n = pp * o1c_k + stay2 * o2c_k
                    d0_k, d1_k, d2_k = d0_n, d1_n, d2_n
                    m0c_k, m1s0_k, m1c_k, m2s1_k, m2s0_k, m2c_k = m0c_n, m1s0_n, m1c_n, m2s1_n, m2s0_n, m2c_n
                    o0c_k, o1s0_k, o1c_k, o2s1_k, o2s0_k, o2c_k = o0c_n, o1s0_n, o1c_n, o2s1_n, o2s0_n, o2c_n
                    ku = kb / kb.detach().norm(dim=-1, keepdim=True).clamp_min(0.1)
                    if ar_pre is not None:
                        ar = ar_pre
                    else:
                        ve_p = m0c_k + m1c_k + m2c_k
                        oe_p = (o0c_k + o1c_k + o2c_k).clamp(0.0, 1.0)
                        sr = (ku * qa_u[ti].unsqueeze(1)).sum(dim=-1)
                        if self.occ_weighted_read:
                            sr_sc = sr * sc
                            lm = torch.maximum(sr_sc.max(dim=-1, keepdim=True).values, nullc)
                            e_s = torch.exp(sr_sc - lm)
                            s_p = (oe_p * e_s).sum(dim=-1, keepdim=True) + torch.exp(nullc - lm)
                            w_r = e_s / ((1.0 - oe_p) * e_s + s_p)
                            reads_lk.append((w_r.unsqueeze(-1) * ve_p).sum(dim=1))
                            ar = oe_p * w_r
                        else:
                            lg_r = torch.where(oe_p > 1e-6, sr * sc, torch.full_like(sr, -100.0))
                            lm = torch.maximum(lg_r.max(dim=-1, keepdim=True).values, nullc)
                            ex = torch.exp(lg_r - lm)
                            ar = ex / (ex.sum(dim=-1, keepdim=True) + torch.exp(nullc - lm))
                            reads_lk.append((ar.unsqueeze(-1) * ve_p).sum(dim=1))
                    if need_rhit:
                        rh_lk.append(ar.sum(dim=-1, keepdim=True))
                    k_occ = _kolmo_occ_k(o0c_k, o1s0_k, o1c_k, o2s1_k, o2s0_k, o2c_k).detach()
                    ku_sw = _scale_clamp_grad(ku, self.sw_dku_scale, 1.0)
                    sw = torch.where(k_occ > 0.05, (ku_sw * kt.unsqueeze(1)).sum(dim=-1), torch.full_like(k_occ, -2.0))
                    hit = torch.sigmoid(14.0 * (sw.max(dim=-1).values - th_s)) if self.training else (sw.max(dim=-1).values > th_s).float()
                    fs = -12.0 * k_occ - prior
                    af = F.one_hot(fs.argmax(dim=-1), self.ns).float()
                    a_hit = F.softmax(sw * sc, dim=-1) if self.training else F.one_hot(sw.argmax(dim=-1), self.ns).float()
                    aw = hit.unsqueeze(-1) * a_hit + (1.0 - hit).unsqueeze(-1) * af
                    if trace:
                        rs_lk.append(ar.argmax(dim=-1))
                        ws_lk.append(aw.argmax(dim=-1))
                    free_room = (1.0 - k_occ).clamp(0.0, 1.0) if self.protect_occupied else torch.ones_like(k_occ)
                    w_hit = hit.unsqueeze(-1) * gwt.unsqueeze(-1) * a_hit
                    al = (1.0 - hit).unsqueeze(-1) * gwt.unsqueeze(-1) * af * free_room
                    w_val = (w_hit + al).clamp(0.0, 1.0)
                    kb = kb + al.unsqueeze(-1) * (kt.unsqueeze(1) - kb)
                    wv_u = w_val.unsqueeze(-1)
                    vt_u = vt.unsqueeze(1)
                    m0c_k = (1.0 - wv_u) * m0c_k + wv_u * (d0_k.unsqueeze(-1) * vt_u)
                    m1c_k = (1.0 - wv_u) * m1c_k + wv_u * (d1_k.unsqueeze(-1) * vt_u)
                    m2c_k = (1.0 - wv_u) * m2c_k + wv_u * (d2_k.unsqueeze(-1) * vt_u)
                    o0c_k = (1.0 - w_val) * o0c_k + w_val * d0_k
                    o1c_k = (1.0 - w_val) * o1c_k + w_val * d1_k
                    o2c_k = (1.0 - w_val) * o2c_k + w_val * d2_k
                    if self.depth_proj is not None and not wipe_ram:
                        sv_lk.append(torch.cat(((d1_k + d2_k).clamp(0.0, 1.0), d2_k.clamp(0.0, 1.0)), dim=-1))
                reads_all = torch.stack(reads_lk, dim=1)
                r_hit_all = torch.stack(rh_lk, dim=1) if need_rhit else None
                read_slots = torch.stack(rs_lk, dim=1) if trace else None
                write_slots = torch.stack(ws_lk, dim=1) if trace else None
                cow_sv_trace = torch.stack(sv_lk, dim=1) if sv_lk else None
            cow_st_out = _kolmo_pack_state(kb, d0_k, d1_k, d2_k, m0c_k, m1s0_k, m1c_k, m2s1_k, m2s0_k, m2c_k, o0c_k, o1s0_k, o1c_k, o2s1_k, o2s0_k, o2c_k)
            spp_trace = spp_s
        elif use_rl_detach:
            gw_prob = torch.zeros_like(gw) if wipe_ram else gw.clamp(1e-5, 1.0 - 1e-5)
            gw_act = torch.zeros_like(gw_prob) if wipe_ram else torch.bernoulli(gw_prob.detach())
            logp_gw = (
                torch.zeros_like(gw_prob)
                if wipe_ram
                else (gw_act * torch.log(gw_prob) + (1.0 - gw_act) * torch.log(1.0 - gw_prob))
            )
            sp_act: torch.Tensor | None = None
            if self.use_savepoint and spp is not None:
                sp_prob = spp.clamp(1e-5, 1.0)
                sp_prob = sp_prob / sp_prob.sum(dim=-1, keepdim=True)
                sp_idx = torch.multinomial(sp_prob.detach().reshape(-1, 4), 1).reshape(b, t)
                sp_act = F.one_hot(sp_idx, 4).float()
                logp_sp = torch.log(sp_prob.gather(-1, sp_idx.unsqueeze(-1)).squeeze(-1))
                reinforce_logp = logp_gw + logp_sp
            else:
                reinforce_logp = logp_gw
            with torch.no_grad():
                active_rl = gw_act > 0.5
                if self.use_savepoint and sp_act is not None:
                    active_rl = active_rl | (sp_act[:, :, 0] < 0.5)
                reads_all, read_slots, write_slots, kb, vb, occ, s0k, s0v, s0o, s0f, s1k, s1v, s1o, s1f, r_hit_all = _ram_compacted_scan(
                    active_rl, qa.detach(), ka.detach(), va_all.detach(), gw_act.detach(),
                    (sp_act.detach() if sp_act is not None else None),
                    kb, vb, occ, s0k, s0v, s0o, s0f, s1k, s1v, s1o, s1f,
                    sc.detach(), th.detach(), prior, nullc, max(tau, 0.2), self.ns, self.use_savepoint, False, False, self.protect_occupied,
                    ca_q_win=(q_win_eff.detach() if q_win_eff is not None else None), ca_rec_bias=ca_rec_b, compute_rhit=need_rhit,
                )
            spp_trace = sp_act.detach() if sp_act is not None else None
        elif self.training and (not trace) and (not force_dense_scan):
            if self.train_topk > 0 and t > self.train_topk:
                act = gw_s if (spp_s is None) else (gw_s + (1.0 - spp_s[..., 0]))
                mask_tr = _causal_chunked_topk_mask(act.detach(), self.train_topk)
                reads_all, read_slots, write_slots, kb, vb, occ, s0k, s0v, s0o, s0f, s1k, s1v, s1o, s1f, r_hit_all = _ram_compacted_scan(
                    mask_tr, qa, ka_s, va_s, gw_s, spp_s, kb, vb, occ, s0k, s0v, s0o, s0f, s1k, s1v, s1o, s1f,
                    sc, th_s, prior, nullc, max(tau, 0.2), self.ns, self.use_savepoint, True, False, self.protect_occupied,
                    ca_q_win=q_win_eff, ca_rec_bias=ca_rec_b, compute_rhit=need_rhit, sw_dku_scale=self.sw_dku_scale,
                )
                if spp_s is not None:
                    hold_1h = F.one_hot(torch.zeros((b, t), device=dev, dtype=torch.long), 4).float()
                    spp_trace = torch.where(mask_tr.unsqueeze(-1), spp_s, hold_1h)
            elif use_custom_proj and _FUSED_SCAN_FN is not None and (not use_tx_detach) and ((self.triton_scan == "on") or (self.triton_scan == "auto" and _HAS_TRITON_SCAN and h.is_cuda)):
                z3_f = torch.zeros((b, self.ns, self.dm), device=dev, dtype=torch.float32)
                z2_f = torch.zeros((b, self.ns), device=dev, dtype=torch.float32)
                z1_f = torch.zeros((b, 1), device=dev, dtype=torch.float32)
                spp_f = spp_s if spp_s is not None else F.one_hot(torch.zeros((b, t), device=dev, dtype=torch.long), 4).float()
                if _FUSED_DIRECT_SCAN_FN is not None and self.use_direct_scan and (_FUSED_SCAN_FN is _ORIG_FUSED_SCAN_FN):
                    q_win_in = q_win_eff if q_win_eff is not None else qa.unsqueeze(2)
                    read_pre_sp = bool(q_win_eff is not None)
                    rb1_v = -0.20 if self.key_mode in ("ca49_rec", "ca49_past3") else 0.0
                    rb2_v = -0.40 if self.key_mode in ("ca49_rec", "ca49_past3") else 0.0
                    reads_all, rh_flat, kb, vb, occ, s0k_o, s0v_o, s0o_o, s0f_o, s1k_o, s1v_o, s1o_o, s1f_o = _FUSED_DIRECT_SCAN_FN.apply(
                        q_win_in, ka_s, va_s, gw_s, spp_f, torch.ones((b, t), device=dev, dtype=torch.bool),
                        kb, vb, occ,
                        s0k if s0k is not None else z3_f, s0v if s0v is not None else z3_f,
                        s0o if s0o is not None else z2_f, s0f if s0f is not None else z1_f,
                        s1k if s1k is not None else z3_f, s1v if s1v is not None else z3_f,
                        s1o if s1o is not None else z2_f, s1f if s1f is not None else z1_f,
                        sc, th_s, max(tau, 0.2), self.use_savepoint, True, self.protect_occupied,
                        read_pre_sp, rb1_v, rb2_v, 0, self.sw_dku_scale,
                    )
                    r_hit_all = rh_flat.unsqueeze(-1) if need_rhit else None
                else:
                    k_hist_f, v_hist_f, o_hist_f, reads_f, kb, vb, occ, s0k_o, s0v_o, s0o_o, s0f_o, s1k_o, s1v_o, s1o_o, s1f_o = _FUSED_SCAN_FN.apply(
                        qa, ka_s, va_s, gw_s, spp_f, torch.ones((b, t), device=dev, dtype=torch.bool),
                        kb, vb, occ,
                        s0k if s0k is not None else z3_f, s0v if s0v is not None else z3_f,
                        s0o if s0o is not None else z2_f, s0f if s0f is not None else z1_f,
                        s1k if s1k is not None else z3_f, s1v if s1v is not None else z3_f,
                        s1o if s1o is not None else z2_f, s1f if s1f is not None else z1_f,
                        sc, th_s, max(tau, 0.2), self.use_savepoint, True, self.protect_occupied, self.sw_dku_scale,
                    )
                    if q_win_eff is not None:
                        reads_all, r_hit_all = _ca_read_tiled(q_win_eff, k_hist_f[:, :t], v_hist_f[:, :t], o_hist_f[:, :t], sc, nullc, rec_bias=ca_rec_b)
                    else:
                        reads_all = reads_f
                if self.use_savepoint:
                    s0k, s0v, s0o, s0f, s1k, s1v, s1o, s1f = s0k_o, s0v_o, s0o_o, s0f_o, s1k_o, s1v_o, s1o_o, s1f_o
                spp_trace = spp_s
            else:
                reads_all, kb, vb, occ, s0k, s0v, s0o, s0f, s1k, s1v, s1o, s1f, r_hit_all = _ram_soft_scan(
                    qa, ka_s, va_s, gw_s, spp_s, kb, vb, occ, s0k, s0v, s0o, s0f, s1k, s1v, s1o, s1f,
                    sc, th_s, prior, nullc, max(tau, 0.2), self.ns, self.use_savepoint, self.protect_occupied,
                    ca_q_win=q_win_eff, ca_rec_bias=ca_rec_b, compute_rhit=need_rhit, sw_dku_scale=self.sw_dku_scale,
                )
                spp_trace = spp_s
        elif (not self.training) and (not force_dense_scan) and (t > 1):
            if (not trace) and (_FUSED_SCAN_FN is not None) and ((self.triton_scan == "on") or (self.triton_scan == "auto" and _HAS_TRITON_SCAN and h.is_cuda)):
                z3_f = torch.zeros((b, self.ns, self.dm), device=dev, dtype=torch.float32)
                z2_f = torch.zeros((b, self.ns), device=dev, dtype=torch.float32)
                z1_f = torch.zeros((b, 1), device=dev, dtype=torch.float32)
                spp_f = spp if spp is not None else F.one_hot(torch.zeros((b, t), device=dev, dtype=torch.long), 4).float()
                if _FUSED_DIRECT_SCAN_FN is not None and self.use_direct_scan and (_FUSED_SCAN_FN is _ORIG_FUSED_SCAN_FN):
                    q_win_in = q_win_eff if q_win_eff is not None else qa.unsqueeze(2)
                    read_pre_sp = bool(q_win_eff is not None)
                    rb1_v = -0.20 if self.key_mode in ("ca49_rec", "ca49_past3") else 0.0
                    rb2_v = -0.40 if self.key_mode in ("ca49_rec", "ca49_past3") else 0.0
                    reads_all, rh_flat, kb, vb, occ, s0k_o, s0v_o, s0o_o, s0f_o, s1k_o, s1v_o, s1o_o, s1f_o = _FUSED_DIRECT_SCAN_FN.apply(
                        q_win_in, ka, va_all, gw, spp_f, torch.ones((b, t), device=dev, dtype=torch.bool),
                        kb, vb, occ,
                        s0k if s0k is not None else z3_f, s0v if s0v is not None else z3_f,
                        s0o if s0o is not None else z2_f, s0f if s0f is not None else z1_f,
                        s1k if s1k is not None else z3_f, s1v if s1v is not None else z3_f,
                        s1o if s1o is not None else z2_f, s1f if s1f is not None else z1_f,
                        sc, th, max(tau, 0.2), self.use_savepoint, False, self.protect_occupied,
                        read_pre_sp, rb1_v, rb2_v, 0,
                    )
                    r_hit_all = rh_flat.unsqueeze(-1) if need_rhit else None
                else:
                    k_hist_f, v_hist_f, o_hist_f, reads_f, kb, vb, occ, s0k_o, s0v_o, s0o_o, s0f_o, s1k_o, s1v_o, s1o_o, s1f_o = _FUSED_SCAN_FN.apply(
                        qa, ka, va_all, gw, spp_f, torch.ones((b, t), device=dev, dtype=torch.bool),
                        kb, vb, occ,
                        s0k if s0k is not None else z3_f, s0v if s0v is not None else z3_f,
                        s0o if s0o is not None else z2_f, s0f if s0f is not None else z1_f,
                        s1k if s1k is not None else z3_f, s1v if s1v is not None else z3_f,
                        s1o if s1o is not None else z2_f, s1f if s1f is not None else z1_f,
                        sc, th, max(tau, 0.2), self.use_savepoint, False, self.protect_occupied,
                    )
                    if q_win_eff is not None:
                        reads_all, r_hit_all = _ca_read_tiled(q_win_eff, k_hist_f[:, :t], v_hist_f[:, :t], o_hist_f[:, :t], sc, nullc, rec_bias=ca_rec_b)
                    else:
                        reads_all = reads_f
                if self.use_savepoint:
                    s0k, s0v, s0o, s0f, s1k, s1v, s1o, s1f = s0k_o, s0v_o, s0o_o, s0f_o, s1k_o, s1v_o, s1o_o, s1f_o
            else:
                active = gw > 0.5
                if self.use_savepoint and spp is not None:
                    active = active | (spp[:, :, 0] < 0.5)
                reads_all, read_slots, write_slots, kb, vb, occ, s0k, s0v, s0o, s0f, s1k, s1v, s1o, s1f, r_hit_all = _ram_compacted_scan(
                    active, qa, ka, va_all, gw, spp, kb, vb, occ, s0k, s0v, s0o, s0f, s1k, s1v, s1o, s1f,
                    sc, th, prior, nullc, max(tau, 0.2), self.ns, self.use_savepoint, False, trace, self.protect_occupied,
                    ca_q_win=q_win_eff, ca_rec_bias=ca_rec_b, compute_rhit=need_rhit,
                )
            spp_trace = spp
        else:
            qa_u = qa.unbind(1)
            q_win_u = q_win_eff.unbind(1) if q_win_eff is not None else None
            ka_u = ka_s.unbind(1)
            va_u = va_s.unbind(1)
            gw_u = gw_s.unbind(1)
            sp_u = spp_s.unbind(1) if spp_s is not None else None
            reads_l: list[torch.Tensor] = []
            rh_l: list[torch.Tensor] = []
            rs_l: list[torch.Tensor] = []
            ws_l: list[torch.Tensor] = []
            for ti in range(t):
                ar_ca: torch.Tensor | None = None
                if q_win_u is not None:
                    r_ca, ar_ca = _ca_read(q_win_u[ti], kb, vb, occ, sc, nullc, rec_bias=ca_rec_b)
                    reads_l.append(r_ca)
                if self.use_savepoint and sp_u is not None and s0k is not None and s0v is not None and s0o is not None and s0f is not None and s1k is not None and s1v is not None and s1o is not None and s1f is not None:
                    spt = sp_u[ti]
                    s0a = s0f.clamp(0.0, 1.0)
                    pp = spt[:, 1].view(b, 1, 1)
                    prb_r = spt[:, 2].view(b, 1, 1)
                    prel = spt[:, 3].view(b, 1, 1)
                    prb = prb_r * s0a.unsqueeze(-1)
                    ppo, prbo = pp.squeeze(-1), prb_r.squeeze(-1) * s0a
                    pop, popo = prb_r + prel, (prb_r + prel).squeeze(-1)
                    kb, s0k, s1k = (1.0 - prb) * kb + prb * s0k, (1.0 - pp - pop) * s0k + pp * kb + pop * s1k, (1.0 - pp - pop) * s1k + pp * s0k
                    vb, s0v, s1v = (1.0 - prb) * vb + prb * s0v, (1.0 - pp - pop) * s0v + pp * vb + pop * s1v, (1.0 - pp - pop) * s1v + pp * s0v
                    occ, s0o, s1o = (1.0 - prbo) * occ + prbo * s0o, (1.0 - ppo - popo) * s0o + ppo * occ + popo * s1o, (1.0 - ppo - popo) * s1o + ppo * s0o
                    s0f, s1f = ((1.0 - ppo - popo) * s0f + ppo + popo * s1f).clamp(0.0, 1.0), ((1.0 - ppo - popo) * s1f + ppo * s0f).clamp(0.0, 1.0)

                ku = kb / kb.detach().norm(dim=-1, keepdim=True).clamp_min(0.1)
                if ar_ca is not None:
                    ar = ar_ca
                else:
                    sr = (ku * qa_u[ti].unsqueeze(1)).sum(dim=-1)
                    lg_r = torch.where(occ > 0.05, sr * sc, torch.full_like(sr, -100.0))
                    lm = torch.maximum(lg_r.max(dim=-1, keepdim=True).values, nullc)
                    ex = torch.exp(lg_r - lm)
                    ar = ex / (ex.sum(dim=-1, keepdim=True) + torch.exp(nullc - lm))
                    reads_l.append((ar.unsqueeze(-1) * vb).sum(dim=1))
                if need_rhit:
                    rh_l.append(ar.sum(dim=-1, keepdim=True))
                kt, vt, gwt = ka_u[ti], va_u[ti], gw_u[ti]
                ku_sw = _scale_clamp_grad(ku, self.sw_dku_scale, 1.0)
                sw = torch.where(occ > 0.05, (ku_sw * kt.unsqueeze(1)).sum(dim=-1), torch.full_like(occ, -2.0))
                hit = torch.sigmoid(14.0 * (sw.max(dim=-1).values - th_s)) if self.training else (sw.max(dim=-1).values > th_s).float()
                fs = -12.0 * occ - prior
                fh = F.one_hot(fs.argmax(dim=-1), self.ns).float()
                fso = F.softmax(fs / max(tau, 0.2), dim=-1)
                af = fh if (not self.training) else (fso + (fh - fso).detach())
                a_hit = F.softmax(sw * sc, dim=-1) if self.training else F.one_hot(sw.argmax(dim=-1), self.ns).float()
                aw = hit.unsqueeze(-1) * a_hit + (1.0 - hit).unsqueeze(-1) * af
                if trace:
                    rs_l.append(ar.argmax(dim=-1))
                    ws_l.append(aw.argmax(dim=-1))
                free_room = (1.0 - occ).clamp(0.0, 1.0) if self.protect_occupied else torch.ones_like(occ)
                w_hit = hit.unsqueeze(-1) * gwt.unsqueeze(-1) * a_hit
                al = (1.0 - hit).unsqueeze(-1) * gwt.unsqueeze(-1) * af * free_room
                kb = kb + al.unsqueeze(-1) * (kt.unsqueeze(1) - kb)
                vb = vb + (w_hit + al).unsqueeze(-1) * (vt.unsqueeze(1) - vb)
                occ = (1.0 - (1.0 - occ) * (1.0 - al.clamp(0.0, 1.0))).clamp(0.0, 1.0)
            reads_all = torch.stack(reads_l, dim=1)
            r_hit_all = torch.stack(rh_l, dim=1) if need_rhit else None
            read_slots = torch.stack(rs_l, dim=1) if trace else None
            write_slots = torch.stack(ws_l, dim=1) if trace else None
            spp_trace = spp_s

        if self.use_v_write_ema and self.training and torch.is_grad_enabled():
            assert self.v_write_ema is not None
            with torch.no_grad():
                w_ema = (gw_act if use_rl_detach else gw).detach().float()
                w_sum = w_ema.sum()
                has_w = (w_sum > 1e-6).to(torch.float32)
                v_mean = (va_all.detach().float() * w_ema.unsqueeze(-1)).sum(dim=(0, 1)) / w_sum.clamp_min(1e-6)
                step_a = 0.01 * has_w
                self.v_write_ema.mul_(1.0 - step_a).add_(v_mean * step_a)
        if v_ema_pre is not None:
            assert r_hit_all is not None
            reads_eff = reads_all - r_hit_all * v_ema_pre.to(device=reads_all.device, dtype=reads_all.dtype)
        else:
            reads_eff = reads_all

        if cow_st_out is not None:
            st.update(cow_st_out)
        else:
            st.update({"K": kb, "V": vb, "occ": occ})
            if self.use_savepoint:
                assert s0k is not None and s0v is not None and s0o is not None and s0f is not None
                assert s1k is not None and s1v is not None and s1o is not None and s1f is not None
                st.update({"S0_K": s0k, "S0_V": s0v, "S0_occ": s0o, "S0_valid": s0f, "S1_K": s1k, "S1_V": s1v, "S1_occ": s1o, "S1_valid": s1f})
        if k_addr_out is not None:
            st["K_addr"] = k_addr_out
        h_rms = h.detach().float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt().to(h.dtype)
        if self.rhit_gate:
            assert r_hit_all is not None
            op_out_all = self.op(reads_eff.to(h.dtype))
            if self.out_norm is not None:
                op_out_all = self.out_norm(op_out_all)
            ram_delta = (gr.unsqueeze(-1).to(h.dtype) * r_hit_all.to(h.dtype)) * op_out_all * h_rms
        else:
            assert self.out_norm is not None
            r_rms = reads_eff.float().pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
            miss_gate = (r_rms / (r_rms + 0.5)).to(h.dtype)
            ram_delta = (gr.unsqueeze(-1).to(h.dtype) * miss_gate) * self.out_norm(self.op(reads_eff.to(h.dtype))) * h_rms
        alpha_t = torch.tanh(self.ram_alpha).to(h.dtype)
        out = h_res + alpha_t * ram_delta
        if self.depth_proj is not None and (not wipe_ram):
            if cow_sv_trace is not None:
                out = out + alpha_t * h_rms * self.depth_proj(cow_sv_trace.to(h.dtype))
            elif s0f_init is not None and s1f_init is not None and spp_trace is not None:
                sv_tr = self._stack_valid_trace(s0f_init, s1f_init, spp_trace).to(h.dtype)
                out = out + alpha_t * h_rms * self.depth_proj(sv_tr)
        tr_out: dict[str, Any] = {
            "read_slots": read_slots,
            "write_slots": write_slots,
            "reader_steps": int(t),
            "wipe_ram_mode": "enabled_reader_zeroed_bank" if wipe_ram else "normal",
            "ram_alpha": float(torch.tanh(self.ram_alpha).item()),
            "next_key_hist": next_key_hist,
        }
        if trace and self.vp_h is not None:
            tr_out["va_all"] = va_all.detach()
        if reinforce_logp is not None:
            tr_out["reinforce_logp"] = reinforce_logp
        if r_hit_all is not None:
            tr_out["r_hit"] = r_hit_all
        return out, st, tr_out

def _hash_rademacher_basis(ids: torch.Tensor, d_key: int, dtype: torch.dtype) -> torch.Tensor:
    if _FUSED_HASH_RADEMACHER_BASIS is not None and ids.is_cuda:
        return _FUSED_HASH_RADEMACHER_BASIS(ids, d_key, dtype)
    mask31 = 0x7FFFFFFF
    dims = torch.arange(int(d_key), device=ids.device, dtype=torch.int64)
    h = ((((ids.to(torch.int64) & mask31).unsqueeze(-1) * 1103515245) + 12345) ^ ((dims + 1) * 1597334677)) & mask31
    h = ((h ^ (h >> 15)) * 668265263) & mask31
    h = ((h ^ (h >> 13)) * 374761393) & mask31
    h = h ^ (h >> 16)
    return (((h >> 7) & 1).to(torch.float32) * 2.0 - 1.0).to(dtype)

def _make_hash_codebook(n_heads: int, n_buckets: int, d_key: int, seed: int = 20261227) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    c = torch.randn((n_heads, n_buckets, d_key), generator=g, dtype=torch.float32)
    return F.normalize(c, dim=-1)

def _hash_kolmo_sync_external_v_mutation(
    st: dict[str, torch.Tensor],
    d0: torch.Tensor,
    d1: torch.Tensor,
    d2: torch.Tensor,
    m0_c: torch.Tensor,
    m1_s0: torch.Tensor,
    m1_c: torch.Tensor,
    m2_s1: torch.Tensor,
    m2_s0: torch.Tensor,
    m2_c: torch.Tensor,
    n_sf: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    is_5d = m0_c.ndim == 5
    dev = m0_c.device
    if is_5d:
        bsz, n_h, n_b, dk, dm = m0_c.shape
        flat_dim = n_h * dk * dm

        def _unpack_v(t_flat: torch.Tensor) -> torch.Tensor:
            return t_flat.to(device=dev, dtype=torch.float32).view(bsz, n_b, n_h, dk, dm).permute(0, 2, 1, 3, 4)

        def _mut_mask(diff: torch.Tensor) -> torch.Tensor:
            return (diff.abs().amax(dim=(-2, -1)) > 1e-6).unsqueeze(-1).unsqueeze(-1)

        d0_e = d0.view(bsz, 1, 1, 1, 1)
        d1_e = d1.view(bsz, 1, 1, 1, 1)
        d2_e = d2.view(bsz, 1, 1, 1, 1)
        if 0 < n_sf < n_h:
            d0_h = torch.cat((torch.ones((bsz, n_sf, 1, 1, 1), device=dev, dtype=torch.float32), d0_e.expand(bsz, n_h - n_sf, 1, 1, 1)), dim=1)
            d1_h = torch.cat((torch.zeros((bsz, n_sf, 1, 1, 1), device=dev, dtype=torch.float32), d1_e.expand(bsz, n_h - n_sf, 1, 1, 1)), dim=1)
            d2_h = torch.cat((torch.zeros((bsz, n_sf, 1, 1, 1), device=dev, dtype=torch.float32), d2_e.expand(bsz, n_h - n_sf, 1, 1, 1)), dim=1)
        else:
            d0_h, d1_h, d2_h = d0_e, d1_e, d2_e
    else:
        bsz, n_h, n_b, dm = m0_c.shape
        flat_dim = n_h * dm

        def _unpack_v(t_flat: torch.Tensor) -> torch.Tensor:
            return t_flat.to(device=dev, dtype=torch.float32).view(bsz, n_b, n_h, dm).permute(0, 2, 1, 3)

        def _mut_mask(diff: torch.Tensor) -> torch.Tensor:
            return (diff.abs().amax(dim=-1) > 1e-6).unsqueeze(-1)

        if 0 < n_sf < n_h:
            d0_h = torch.cat((torch.ones((bsz, n_sf, 1, 1), device=dev, dtype=torch.float32), d0.expand(bsz, n_h - n_sf, 1, 1)), dim=1)
            d1_h = torch.cat((torch.zeros((bsz, n_sf, 1, 1), device=dev, dtype=torch.float32), d1.expand(bsz, n_h - n_sf, 1, 1)), dim=1)
            d2_h = torch.cat((torch.zeros((bsz, n_sf, 1, 1), device=dev, dtype=torch.float32), d2.expand(bsz, n_h - n_sf, 1, 1)), dim=1)
        else:
            d0_h, d1_h, d2_h = d0, d1, d2

    s1_v_raw = st.get("S1_V")
    if isinstance(s1_v_raw, torch.Tensor) and s1_v_raw.shape == (bsz, n_b, flat_dim):
        s1_v = _unpack_v(s1_v_raw)
        mut_s1 = _mut_mask(s1_v - m2_s1)
        s1_tgt = torch.where(d2_h > 1e-6, s1_v, torch.zeros_like(s1_v))
        m2_s1 = torch.where(mut_s1, s1_tgt, m2_s1)

    s0_v_raw = st.get("S0_V")
    if isinstance(s0_v_raw, torch.Tensor) and s0_v_raw.shape == (bsz, n_b, flat_dim):
        s0_v = _unpack_v(s0_v_raw)
        mut_s0 = _mut_mask(s0_v - (m1_s0 + m2_s0))
        s0_mass = (d1_h + d2_h).clamp_min(1e-6)
        w1 = torch.where((d1_h + d2_h) > 1e-6, d1_h / s0_mass, torch.zeros_like(d1_h))
        w2 = torch.where((d1_h + d2_h) > 1e-6, d2_h / s0_mass, torch.zeros_like(d2_h))
        m1_s0 = torch.where(mut_s0, w1 * s0_v, m1_s0)
        m2_s0 = torch.where(mut_s0, w2 * s0_v, m2_s0)

    v_raw = st.get("V")
    if isinstance(v_raw, torch.Tensor) and v_raw.shape == (bsz, n_b, flat_dim):
        v_st = _unpack_v(v_raw)
        mut_v = _mut_mask(v_st - (m0_c + m1_c + m2_c))
        m0_c = torch.where(mut_v, d0_h * v_st, m0_c)
        m1_c = torch.where(mut_v, d1_h * v_st, m1_c)
        m2_c = torch.where(mut_v, d2_h * v_st, m2_c)
    return m0_c, m1_s0, m1_c, m2_s1, m2_s0, m2_c

class HashSavepointRAMLayer(nn.Module):
    def __init__(
        self,
        d: int,
        *,
        write_lags: tuple[int, ...] = (1, 2, 2, 3),
        n_buckets: int = 128,
        dm: int = 32,
        d_key: int = 64,
        use_savepoint: bool = True,
        freeze_payload: bool = False,
        ortho_copy_init: bool = False,
        hash_sp_linear: bool = False,
        hash_tied_tx: bool = False,
        hash_local_wg: bool = False,
        hash_shared_tx_payload: bool | None = None,
        stack_free_heads: int | None = None,
        hash_residual_tx: bool = False,
        hash_iso_gates: bool = False,
        hash_iso_sp_lags: int = 3,
        hash_iso_wg: bool = False,
        hash_auth_veto: bool = False,
        hash_ctx_sp: bool = False,
        hash_semantic_ctrl: bool = False,
        hash_ctx_keys: bool = False,
        hash_auth_win: int = 5,
        hash_auth_maxpool: bool = False,
        hash_ste_hard_sp: bool = False,
        hash_sharp_wg: bool = False,
        hash_auth_out_ch: int = 1,
        vocab_size: int = 0,
        hash_matrix_delta: bool = False,
        triton_scan: str = "auto",
    ) -> None:
        super().__init__()
        self.d = int(d)
        raw_lags = tuple(int(x) for x in write_lags)
        for lag in raw_lags:
            assert lag in (1, 2, 3)
        assert int(hash_auth_win) in (1, 4, 5, 6), hash_auth_win
        assert int(hash_auth_out_ch) in (1, 3), hash_auth_out_ch
        self.n_heads = len(raw_lags)
        self.n_buckets = int(n_buckets)
        self.ns = int(n_buckets)
        self.dm = int(dm)
        self.d_key = int(d_key)
        self.use_savepoint = bool(use_savepoint)
        self.freeze_payload = bool(freeze_payload)
        self.ortho_copy_init = bool(ortho_copy_init)
        self.hash_sp_linear = bool(hash_sp_linear)
        self.hash_tied_tx = bool(hash_tied_tx)
        self.hash_local_wg = bool(hash_local_wg)
        self.vocab_size = int(vocab_size)
        self.hash_semantic_ctrl = bool(hash_semantic_ctrl and self.use_savepoint)
        self.hash_ctx_sp = bool(hash_ctx_sp and self.use_savepoint and self.vocab_size > 0 and (not self.hash_semantic_ctrl))
        self._uses_auth_sp = bool(self.hash_ctx_sp or self.hash_semantic_ctrl)
        self.hash_ctx_keys = bool(hash_ctx_keys)
        self.hash_auth_maxpool = bool(hash_auth_maxpool and self._uses_auth_sp)
        self.hash_ste_hard_sp = bool(hash_ste_hard_sp and self._uses_auth_sp)
        self.hash_sharp_wg = bool(hash_sharp_wg and self.hash_local_wg and self.hash_tied_tx)
        self.hash_auth_win = 1 if self.hash_auth_maxpool else (int(hash_auth_win) if self._uses_auth_sp else 1)
        self._uses_u_hist = bool(self._uses_auth_sp and (self.hash_auth_win > 1 or self.hash_auth_maxpool))
        self.sp_auth_dim = 32
        self.sp_auth_out_ch = int(hash_auth_out_ch) if (self._uses_auth_sp and (not self.hash_auth_maxpool) and self.hash_auth_win == 1) else 1
        self.hash_iso_gates = bool(hash_iso_gates and (not self._uses_auth_sp))
        self.hash_iso_sp_lags = int(hash_iso_sp_lags) if int(hash_iso_sp_lags) in (2, 3, 4) else 3
        self.hash_iso_wg = bool(hash_iso_wg and self.hash_iso_gates)
        self.sp_d_key = max(64, int(self.d_key)) if self.hash_iso_gates else int(self.d_key)
        self.k_src_dim = max(int(self.d_key), int(self.sp_d_key))
        self.hash_auth_veto = bool(hash_auth_veto and self.use_savepoint and self.hash_iso_gates and self.hash_sp_linear and (not self._uses_auth_sp))
        self.hash_matrix_delta = bool(hash_matrix_delta)
        self.hash_shared_tx_payload = bool(self.hash_tied_tx if hash_shared_tx_payload is None else hash_shared_tx_payload)
        if stack_free_heads is None:
            self.stack_free_heads = 1 if self.n_heads > 1 else 0
        else:
            self.stack_free_heads = int(stack_free_heads) if (0 < int(stack_free_heads) < self.n_heads) else 0
        if self.hash_tied_tx and 0 < self.stack_free_heads < self.n_heads:
            self.write_lags = tuple(1 if i < self.stack_free_heads else lag for i, lag in enumerate(raw_lags))
        else:
            self.write_lags = raw_lags
        self.hash_residual_tx = bool(hash_residual_tx and self.hash_tied_tx and 0 < self.stack_free_heads < self.n_heads)
        self.triton_scan = str(triton_scan)
        self.cur_cone_prog: float = 1.0
        self.key_mode = "ca49_past3"
        self.exact_ns = True
        self.protect_occupied: bool = False
        self.train_topk: int = 0
        self.k_beta = None
        self.vp_h = None
        self.out_norm = None
        self.read_scale = math.sqrt(float(self.d) / float(self.dm))
        self.sp_scale_override: float | None = None
        self.sp_detach_in_fwd: bool = False
        self.sp_force_override: torch.Tensor | None = None

        self.register_buffer("codebook", _make_hash_codebook(self.n_heads, self.n_buckets, self.d_key))
        self.register_buffer("write_lag_idx", torch.tensor([x - 1 for x in self.write_lags], dtype=torch.long))
        self.register_buffer("_sp_bias_floor", torch.tensor([-8.0, -8.0, -6.0], dtype=torch.float32), persistent=False)
        self.register_buffer("_dep_c0", torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32), persistent=False)
        if self.hash_matrix_delta:
            self.register_buffer("_matrix_delta_marker", torch.ones(1, dtype=torch.uint8), persistent=True)
        self.hn = nn.RMSNorm(d)
        self.en = nn.RMSNorm(d)
        n_ctrl_h = (self.stack_free_heads + 1) if (self.hash_tied_tx and 0 < self.stack_free_heads < self.n_heads) else self.n_heads
        self.wg = nn.Linear(d, n_ctrl_h)
        nn.init.normal_(self.wg.weight, std=0.02)
        self.wg.bias.data.fill_(-0.8)

        wg_in_dim = (4 * self.sp_d_key) if self.hash_iso_wg else (4 * d)
        sp_in_dim = (self.hash_iso_sp_lags * self.sp_d_key) if (self.hash_iso_gates and self.hash_sp_linear) else ((4 * self.sp_d_key) if self.hash_iso_gates else (4 * d))
        if self.hash_local_wg and self.hash_tied_tx and 0 < self.stack_free_heads < self.n_heads:
            self.wg_tx_local: nn.Linear | None = nn.Linear(wg_in_dim, 1)
            nn.init.normal_(self.wg_tx_local.weight, std=0.05)
            if self.hash_sharp_wg:
                self.wg_tx_local.bias.data.fill_(0.4)
                self.wg_tx_local.bias.requires_grad_(True)
                self.wg_tx_log_scale: nn.Parameter | None = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
            else:
                self.wg_tx_local.bias.data.zero_()
                self.wg_tx_local.bias.requires_grad_(False)
                self.wg_tx_log_scale = None
        else:
            self.wg_tx_local = None
            self.wg_tx_log_scale = None

        self.tap_r = nn.Linear(d, n_ctrl_h * 4)
        nn.init.normal_(self.tap_r.weight, std=0.02)
        self.tap_r.bias.data.zero_()
        self.tap_r.bias.data.view(n_ctrl_h, 4)[:, 0] = 1.0
        if self.hash_tied_tx and 0 < self.stack_free_heads < self.n_heads:
            self.tap_r.bias.data.view(n_ctrl_h, 4)[-1, 0] = 1.5

        if self.hash_ctx_keys:
            self.ctx_key_proj: nn.Linear | None = nn.Linear(self.d, self.k_src_dim, bias=False)
            nn.init.normal_(self.ctx_key_proj.weight, std=0.02)
            self.ctx_key_beta: nn.Parameter | None = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        else:
            self.ctx_key_proj = None
            self.ctx_key_beta = None

        if self.use_savepoint and self._uses_auth_sp:
            self.sp: nn.Module | None = None
            self.sp_auth: nn.Linear | None = None
            self.sp_tok: nn.Embedding | None = None
            if self.hash_semantic_ctrl:
                self.sp_bi1: nn.Embedding | None = None
                self.sp_bi2: nn.Embedding | None = None
                self.sp_tok_bias: nn.Parameter | None = None
                sem_dim = min(64, max(32, self.d // 4))
                self.sp_sem_conv: nn.Conv1d | None = nn.Conv1d(self.d, sem_dim, kernel_size=4, bias=True)
                nn.init.normal_(self.sp_sem_conv.weight, std=0.02)
                self.sp_sem_conv.bias.data.zero_()
                self.sp_sem_out: nn.Linear | None = nn.Linear(sem_dim, 3)
                nn.init.normal_(self.sp_sem_out.weight, std=0.05)
                self.sp_sem_out.bias.data.fill_(-6.0)
            else:
                self.sp_bi1 = nn.Embedding(32749, 3)
                self.sp_bi2 = nn.Embedding(32719, 3)
                nn.init.zeros_(self.sp_bi1.weight)
                nn.init.zeros_(self.sp_bi2.weight)
                self.sp_tok_bias = nn.Parameter(torch.full((3,), -8.0, dtype=torch.float32))
                self.sp_sem_conv = None
                self.sp_sem_out = None
            if self.hash_auth_maxpool:
                self.sp_auth_proj: nn.Linear | None = None
                self.sp_auth_mlp: nn.Sequential | None = None
                self.sp_auth_w: nn.Parameter | None = nn.Parameter(torch.zeros(self.d, dtype=torch.float32))
                self.sp_auth_b: nn.Parameter | None = nn.Parameter(torch.full((1,), 2.0, dtype=torch.float32))
            elif self.hash_auth_win > 1:
                self.sp_auth_w = None
                self.sp_auth_b = None
                self.sp_auth_proj = nn.Linear(self.d, self.sp_auth_dim)
                nn.init.normal_(self.sp_auth_proj.weight, std=0.02)
                self.sp_auth_proj.bias.data.zero_()
                sp_a0 = nn.Linear(self.sp_auth_dim * self.hash_auth_win, 64)
                sp_a1 = nn.Linear(64, 1)
                nn.init.normal_(sp_a0.weight, std=0.02)
                sp_a0.bias.data.zero_()
                nn.init.zeros_(sp_a1.weight)
                sp_a1.bias.data.fill_(0.5)
                self.sp_auth_mlp = nn.Sequential(sp_a0, nn.SiLU(), sp_a1)
            else:
                self.sp_auth_w = None
                self.sp_auth_b = None
                self.sp_auth_proj = None
                sp_ah = max(16, self.d // 2)
                sp_a0 = nn.Linear(self.d, sp_ah)
                sp_a1 = nn.Linear(sp_ah, self.sp_auth_out_ch)
                nn.init.normal_(sp_a0.weight, std=0.02)
                sp_a0.bias.data.zero_()
                nn.init.zeros_(sp_a1.weight)
                sp_a1.bias.data.fill_(1.5 if self.sp_auth_out_ch == 3 else 0.5)
                self.sp_auth_mlp = nn.Sequential(sp_a0, nn.SiLU(), sp_a1)
        else:
            self.sp_tok = None
            self.sp_bi1 = None
            self.sp_bi2 = None
            self.sp_tok_bias = None
            self.sp_sem_conv = None
            self.sp_sem_out = None
            self.sp_auth_w = None
            self.sp_auth_b = None
            self.sp_auth_proj = None
            self.sp_auth_mlp = None
            if self.use_savepoint:
                if self.hash_sp_linear:
                    sp_lin = nn.Linear(sp_in_dim, 3)
                    if self.hash_iso_gates:
                        with torch.no_grad():
                            w0 = torch.randn_like(sp_lin.weight)
                            sp_lin.weight.copy_(F.normalize(w0, dim=-1) * 0.05)
                        if self.hash_iso_sp_lags == 2:
                            sp_lin.bias.data.copy_(torch.tensor([-0.357, -5.0, -0.357], dtype=sp_lin.bias.dtype))
                        else:
                            sp_lin.bias.data.copy_(torch.tensor([-1.54, -1.54, -1.179], dtype=sp_lin.bias.dtype))
                    else:
                        nn.init.normal_(sp_lin.weight, std=0.05)
                        sp_lin.bias.data.zero_()
                    self.sp = sp_lin
                else:
                    sp_h = max(16, self.d // 2)
                    sp0 = nn.Linear(sp_in_dim, sp_h)
                    sp1 = nn.Linear(sp_h, 4)
                    nn.init.normal_(sp0.weight, std=0.02)
                    sp0.bias.data.zero_()
                    nn.init.normal_(sp1.weight, std=0.02)
                    sp1.bias.data.copy_(torch.tensor([1.2, 0.0, 0.0, 0.0]))
                    self.sp = nn.Sequential(sp0, nn.SiLU(), sp1)
            else:
                self.sp = None
            if self.hash_auth_veto:
                self.sp_auth = nn.Linear(d, 3)
                nn.init.normal_(self.sp_auth.weight, std=0.02)
                self.sp_auth.bias.data.fill_(1.0)
            else:
                self.sp_auth = None

        n_pay_h = (self.stack_free_heads + 1) if (self.hash_shared_tx_payload and 0 < self.stack_free_heads < self.n_heads) else self.n_heads
        tot_dm = n_pay_h * self.dm
        self.vp = nn.Linear(d, tot_dm, bias=False)
        self.op = nn.Linear(tot_dm, d, bias=False)
        if self.ortho_copy_init:
            nn.init.orthogonal_(self.vp.weight)
            with torch.no_grad():
                self.op.weight.copy_(self.vp.weight.t())
        else:
            nn.init.normal_(self.vp.weight, std=0.02)
            nn.init.normal_(self.op.weight, std=0.02)
        if self.freeze_payload:
            self.vp.weight.requires_grad_(False)
            self.op.weight.requires_grad_(False)

        self.head_gain = nn.Parameter(torch.full((self.n_heads,), 1.0 / math.sqrt(float(self.n_heads))))
        self.ram_alpha = nn.Parameter(torch.zeros(()))
        if self.hash_residual_tx:
            self.ram_alpha_cache: nn.Parameter | None = nn.Parameter(torch.tensor(0.25))
        else:
            self.ram_alpha_cache = None
        self._decode_pre_cache_fn: Any = self._decode_pre_cache_ctrl
        self._decode_mid_tx_fn: Any = self._decode_mid_tx_ctrl
        self._decode_post_tx_fn: Any = self._decode_post_tx_out
        self._decode_prep_l0_fn: Any = self._decode_prep_l0_ctrl
        self._decode_h_cache_ctrl_fn: Any = self._decode_h_cache_ctrl
        self._decode_h_tx_ctrl_fn: Any = self._decode_h_tx_ctrl
        self._train_pre_cache_fn: Any = self._train_pre_cache_ctrl
        self._train_mid_tx_fn: Any = self._train_mid_tx_ctrl
        self._train_post_tx_fn: Any = self._train_post_tx_out
        self._train_prep_l0_fn: Any = self._train_prep_l0_ctrl
        self._train_h_cache_ctrl_fn: Any = self._train_h_cache_ctrl
        self._train_h_tx_ctrl_fn: Any = self._train_h_tx_ctrl
        self._train_ctrl_compiled: bool = False
        if self.hash_ste_hard_sp:
            self.register_buffer("_ste_hard_sp_marker", torch.ones(1, dtype=torch.uint8))
        self._eval_packed: bool = False
        self._eval_op_ready: torch.Tensor | None = None
        self._eval_ste_ready: torch.Tensor | None = None
        self._eval_w_wg_norm: torch.Tensor | None = None
        self._eval_wg_scale: torch.Tensor | None = None

    def train(self, mode: bool = True) -> HashSavepointRAMLayer:
        if mode:
            self._eval_packed = False
            self._eval_op_ready = None
            self._eval_ste_ready = None
            self._eval_w_wg_norm = None
            self._eval_wg_scale = None
        return super().train(mode)

    def enable_decode_ctrl_compile(self) -> None:
        self.pack_eval_ctrl()
        self._decode_pre_cache_fn = torch.compile(self._decode_pre_cache_ctrl, mode="default")
        self._decode_mid_tx_fn = torch.compile(self._decode_mid_tx_ctrl, mode="default")
        self._decode_post_tx_fn = torch.compile(self._decode_post_tx_out, mode="default")
        self._decode_prep_l0_fn = torch.compile(self._decode_prep_l0_ctrl, mode="default")
        self._decode_h_cache_ctrl_fn = torch.compile(self._decode_h_cache_ctrl, mode="default")
        self._decode_h_tx_ctrl_fn = torch.compile(self._decode_h_tx_ctrl, mode="default")

    def enable_train_ctrl_compile(self, backend: str = "inductor") -> None:
        kw: dict[str, Any] = {"mode": "default"} if backend == "inductor" else {"backend": backend}
        self._train_pre_cache_fn = torch.compile(self._train_pre_cache_ctrl, **kw)
        self._train_mid_tx_fn = torch.compile(self._train_mid_tx_ctrl, **kw)
        self._train_post_tx_fn = torch.compile(self._train_post_tx_out, **kw)
        self._train_prep_l0_fn = torch.compile(self._train_prep_l0_ctrl, **kw)
        self._train_h_cache_ctrl_fn = torch.compile(self._train_h_cache_ctrl, **kw)
        self._train_h_tx_ctrl_fn = torch.compile(self._train_h_tx_ctrl, **kw)
        self._train_ctrl_compiled = True

    def pack_eval_ctrl(self) -> None:
        if self.training:
            self._eval_packed = False
            self._eval_op_ready = None
            self._eval_ste_ready = None
            self._eval_w_wg_norm = None
            self._eval_wg_scale = None
            return
        with torch.no_grad():
            if self.hash_ctx_sp and self.sp_bi1 is not None and self.sp_bi2 is not None:
                rb_ready = torch.tanh(self.ram_alpha.detach()).abs() >= 0.15
                max_push = 16.0 * torch.minimum(self.sp_bi1.weight.detach()[:, 0].max(), self.sp_bi2.weight.detach()[:, 0].max())
                max_rb = 16.0 * torch.minimum(self.sp_bi1.weight.detach()[:, 1].max(), self.sp_bi2.weight.detach()[:, 1].max())
                max_rel = 16.0 * torch.minimum(self.sp_bi1.weight.detach()[:, 2].max(), self.sp_bi2.weight.detach()[:, 2].max())
                rel_ready = rb_ready & (max_push >= 6.0) & (max_rb >= 6.0)
                self._eval_op_ready = torch.stack((rb_ready, rb_ready, rel_ready)).view(1, 1, 3).contiguous()
                self._eval_ste_ready = (rb_ready & (max_push >= 8.0) & (max_rb >= 8.0) & (max_rel >= 8.0)).view(1, 1, 1).contiguous()
            else:
                self._eval_op_ready = None
                self._eval_ste_ready = None
            if self.wg_tx_local is not None and int(self.wg_tx_local.in_features) == 4 * self.d:
                w_wg = F.normalize(self.wg_tx_local.weight.detach().float(), dim=-1).to(self.wg_tx_local.weight.dtype)
                w0, w1, w2, w3 = w_wg.split(self.d, dim=-1)
                self._eval_w_wg_norm = torch.stack((w3.squeeze(0), w2.squeeze(0), w1.squeeze(0), w0.squeeze(0)), dim=0).contiguous()
            else:
                self._eval_w_wg_norm = None
            if self.wg_tx_log_scale is not None:
                self._eval_wg_scale = self.wg_tx_log_scale.detach().float().exp().clamp(8.0, 48.0).contiguous()
            else:
                self._eval_wg_scale = None
            self._eval_packed = True

    def state_nbytes_packed(self) -> int:
        n_planes = 6 if self.use_savepoint else 1
        uh_bytes = 16 if self.hash_auth_maxpool else ((self.hash_auth_win - 1) * self.sp_auth_dim * 4 if self.hash_auth_win > 1 else 0)
        sem_bytes = 3 * self.d * 4 if self.hash_semantic_ctrl else 0
        ctx_extra = (28 + uh_bytes + sem_bytes) if (self.use_savepoint and self._uses_auth_sp) else 0
        if self.hash_matrix_delta:
            return int(n_planes * self.n_heads * self.n_buckets * self.d_key * self.dm * 2 + 3 * self.k_src_dim * 4 + 3 * self.d * 4 + ctx_extra)
        return int(n_planes * self.n_heads * self.n_buckets * self.dm * 2 + self.n_heads * self.n_buckets * self.d_key * 2 + 3 * self.k_src_dim * 4 + 3 * self.d * 4 + ctx_extra)

    def state_nbytes_actual_fp32(self) -> int:
        st = self.init_state(1, torch.device("cpu"), dtype=torch.float32)
        return int(sum(t.numel() * t.element_size() for t in st.values() if isinstance(t, torch.Tensor)))

    def state_nbytes(self) -> int:
        return self.state_nbytes_packed()

    def init_state(self, bsz: int, device: torch.device, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
        if self.hash_matrix_delta:
            z = lambda: torch.zeros((bsz, self.n_heads, self.n_buckets, self.d_key, self.dm), device=device, dtype=dtype)
            m0 = z()
            v_flat = torch.zeros((bsz, self.n_buckets, self.n_heads * self.d_key * self.dm), device=device, dtype=dtype)
            occ_flat = torch.zeros((bsz, self.n_buckets), device=device, dtype=dtype)
            st_out: dict[str, torch.Tensor] = {
                "d0": torch.ones((bsz, 1, 1, 1, 1), device=device, dtype=dtype),
                "d1": torch.zeros((bsz, 1, 1, 1, 1), device=device, dtype=dtype),
                "d2": torch.zeros((bsz, 1, 1, 1, 1), device=device, dtype=dtype),
                "M0_c": m0,
                "M1_s0": z(),
                "M1_c": z(),
                "M2_s1": z(),
                "M2_s0": z(),
                "M2_c": z(),
                "E_hist": torch.zeros((bsz, 3, self.d), device=device, dtype=dtype),
                "V": v_flat,
                "S0_V": v_flat.clone(),
                "S1_V": v_flat.clone(),
                "occ": occ_flat,
                "S0_valid": torch.zeros((bsz, 1), device=device, dtype=dtype),
                "S1_valid": torch.zeros((bsz, 1), device=device, dtype=dtype),
            }
            if self.use_savepoint and self._uses_auth_sp:
                st_out["prev_tok_id"] = torch.full((bsz, 2), -1, device=device, dtype=torch.int64)
                st_out["prev_op_mass"] = torch.zeros((bsz, 1, 3), device=device, dtype=torch.float32)
                if self.hash_auth_maxpool:
                    st_out["prev_u_hist"] = torch.zeros((bsz, 4, 1), device=device, dtype=torch.float32)
                elif self.hash_auth_win > 1:
                    st_out["prev_u_hist"] = torch.zeros((bsz, self.hash_auth_win - 1, self.sp_auth_dim), device=device, dtype=torch.float32)
                if self.hash_semantic_ctrl:
                    st_out["prev_sem_hist"] = torch.zeros((bsz, 3, self.d), device=device, dtype=torch.float32)
            return st_out
        z = lambda: torch.zeros((bsz, self.n_heads, self.n_buckets, self.dm), device=device, dtype=dtype)
        m0 = z()
        v_flat = torch.zeros((bsz, self.n_buckets, self.n_heads * self.dm), device=device, dtype=dtype)
        occ_flat = torch.zeros((bsz, self.n_buckets), device=device, dtype=dtype)
        st_out = {
            "d0": torch.ones((bsz, 1, 1, 1), device=device, dtype=dtype),
            "d1": torch.zeros((bsz, 1, 1, 1), device=device, dtype=dtype),
            "d2": torch.zeros((bsz, 1, 1, 1), device=device, dtype=dtype),
            "M0_c": m0,
            "M1_s0": z(),
            "M1_c": z(),
            "M2_s1": z(),
            "M2_s0": z(),
            "M2_c": z(),
            "K_tag": torch.zeros((bsz, self.n_heads, self.n_buckets, self.d_key), device=device, dtype=dtype),
            "E_hist": torch.zeros((bsz, 3, self.d), device=device, dtype=dtype),
            "V": v_flat,
            "S0_V": v_flat.clone(),
            "S1_V": v_flat.clone(),
            "occ": occ_flat,
            "S0_valid": torch.zeros((bsz, 1), device=device, dtype=dtype),
            "S1_valid": torch.zeros((bsz, 1), device=device, dtype=dtype),
        }
        if self.use_savepoint and self._uses_auth_sp:
            st_out["prev_tok_id"] = torch.full((bsz, 2), -1, device=device, dtype=torch.int64)
            st_out["prev_op_mass"] = torch.zeros((bsz, 1, 3), device=device, dtype=torch.float32)
            if self.hash_auth_maxpool:
                st_out["prev_u_hist"] = torch.zeros((bsz, 4, 1), device=device, dtype=torch.float32)
            elif self.hash_auth_win > 1:
                st_out["prev_u_hist"] = torch.zeros((bsz, self.hash_auth_win - 1, self.sp_auth_dim), device=device, dtype=torch.float32)
            if self.hash_semantic_ctrl:
                st_out["prev_sem_hist"] = torch.zeros((bsz, 3, self.d), device=device, dtype=torch.float32)
        return st_out

    def _populate_state_views_inplace(self, out_s: dict[str, torch.Tensor], bsz: int) -> None:
        m0_c = out_s["M0_c"]
        if m0_c.ndim == 5:
            flat_d = self.n_heads * self.d_key * self.dm
            v_exp_out = (m0_c + out_s["M1_c"] + out_s["M2_c"]).permute(0, 2, 1, 3, 4).reshape(bsz, self.n_buckets, flat_d)
            s0_exp_out = (out_s["M1_s0"] + out_s["M2_s0"]).permute(0, 2, 1, 3, 4).reshape(bsz, self.n_buckets, flat_d)
            s1_exp_out = out_s["M2_s1"].permute(0, 2, 1, 3, 4).reshape(bsz, self.n_buckets, flat_d)
        else:
            flat_d = self.n_heads * self.dm
            v_exp_out = (m0_c + out_s["M1_c"] + out_s["M2_c"]).permute(0, 2, 1, 3).reshape(bsz, self.n_buckets, flat_d)
            s0_exp_out = (out_s["M1_s0"] + out_s["M2_s0"]).permute(0, 2, 1, 3).reshape(bsz, self.n_buckets, flat_d)
            s1_exp_out = out_s["M2_s1"].permute(0, 2, 1, 3).reshape(bsz, self.n_buckets, flat_d)
        out_s["V"] = v_exp_out
        out_s["S0_V"] = s0_exp_out
        out_s["S1_V"] = s1_exp_out
        out_s["occ"] = (v_exp_out.detach().norm(dim=-1) > 1e-4).to(v_exp_out.dtype)
        out_s["S0_valid"] = (out_s["d1"] + out_s["d2"]).view(bsz, 1).clamp(0.0, 1.0)
        out_s["S1_valid"] = out_s["d2"].view(bsz, 1).clamp(0.0, 1.0)

    def _apply_ctx_keys(self, k_src: torch.Tensor, h_ctx_key: torch.Tensor | None) -> torch.Tensor:
        if (not self.hash_ctx_keys) or (self.ctx_key_proj is None) or (self.ctx_key_beta is None) or (h_ctx_key is None):
            return k_src
        h_ln = F.layer_norm(h_ctx_key, (self.d,))
        k_ctx = self.ctx_key_proj(h_ln.to(self.ctx_key_proj.weight.dtype))
        beta_ctx = torch.tanh(self.ctx_key_beta).to(k_src.dtype)
        return k_src + beta_ctx * k_ctx.to(k_src.dtype)

    def _fit_key_dim(self, t: torch.Tensor, target_dim: int) -> torch.Tensor:
        tf = t.float()
        cur = int(tf.shape[-1])
        if cur == target_dim:
            return tf
        if cur > target_dim:
            return tf[..., :target_dim]
        return F.pad(tf, (0, target_dim - cur))

    def _compute_bucket_and_sp_lags(
        self,
        k_src: torch.Tensor,
        key_hist: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = k_src.shape
        k_norm = F.normalize(self._fit_key_dim(k_src, self.k_src_dim), dim=-1)
        if key_hist is None:
            k_pad = torch.zeros((bsz, 3, self.k_src_dim), device=k_src.device, dtype=torch.float32)
        else:
            k_pad = self._fit_key_dim(key_hist.to(device=k_src.device, dtype=torch.float32), self.k_src_dim)
        k_src_full = torch.cat((k_pad, k_norm), dim=1)
        k_pay_full = F.normalize(k_src_full[..., : self.d_key], dim=-1) if self.k_src_dim > self.d_key else k_src_full
        cb = self.codebook.to(device=k_src.device, dtype=torch.float32)
        k_pay_score = k_pay_full[:, : 2 + seq_len]
        scores = torch.einsum("btd,hmd->bthm", k_pay_score, cb)
        b_full = scores.argmax(dim=-1)
        l1 = b_full[:, 2 : 2 + seq_len, :]
        l2 = b_full[:, 1 : 1 + seq_len, :]
        l3 = b_full[:, 0:seq_len, :]
        b_lags = torch.stack((l1, l2, l3), dim=-1)
        k_lags = torch.stack((k_pay_full[:, 2 : 2 + seq_len], k_pay_full[:, 1 : 1 + seq_len], k_pay_full[:, 0:seq_len]), dim=2)
        if self.sp_d_key == self.d_key:
            k_sp_t = k_pay_full[:, 3 : 3 + seq_len]
            k_sp_lags = k_lags
        else:
            k_sp_full = k_src_full if self.sp_d_key == self.k_src_dim else F.normalize(k_src_full[..., : self.sp_d_key], dim=-1)
            k_sp_t = k_sp_full[:, 3 : 3 + seq_len]
            k_sp_lags = torch.stack((k_sp_full[:, 2 : 2 + seq_len], k_sp_full[:, 1 : 1 + seq_len], k_sp_full[:, 0:seq_len]), dim=2)
        next_hist = k_src_full[:, -3:, :].detach().contiguous().clone() if seq_len > 1 else k_src_full[:, -3:, :].detach()
        return b_lags, k_lags, k_sp_t, k_sp_lags, next_hist

    def _compute_bucket_lags(
        self,
        k_src: torch.Tensor,
        key_hist: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b_lags, k_lags, _, _, next_hist = self._compute_bucket_and_sp_lags(k_src, key_hist)
        return b_lags, k_lags, next_hist

    def _compute_tag_hits(
        self,
        k_lags: torch.Tensor,
        b_lags: torch.Tensor,
        b_write: torch.Tensor,
        beta: torch.Tensor,
        k_tag_in: torch.Tensor,
        write_lag_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        wli = self.write_lag_idx if write_lag_idx is None else write_lag_idx
        if _FUSED_HASH_TAG_HITS is not None:
            return _FUSED_HASH_TAG_HITS(
                k_lags, b_lags, b_write, beta, k_tag_in, wli, triton_scan=self.triton_scan,
            )
        bsz, seq_len, n_h = beta.shape
        k_tag = k_tag_in.detach().clone()
        k_w_all = k_lags[:, :, wli, :]
        hits: list[torch.Tensor] = []
        with torch.no_grad():
            for ti in range(seq_len):
                bt = b_lags[:, ti]
                idx_r = bt.unsqueeze(-1).expand(bsz, n_h, 3, self.d_key)
                k_gath = torch.gather(k_tag, dim=2, index=idx_r)
                tag_cos = (k_lags[:, ti].unsqueeze(1) * k_gath).sum(dim=-1)
                z_tag = 16.0 * (tag_cos - 0.70)
                t_hit = _entmax15(torch.stack((torch.zeros_like(z_tag), z_tag), dim=-1), dim=-1)[..., 1]
                hits.append(t_hit)
                bwt = b_write[:, ti]
                wm = (beta[:, ti].detach() > 0.05).unsqueeze(-1)
                idx_w = bwt.unsqueeze(-1).unsqueeze(-1).expand(bsz, n_h, 1, self.d_key)
                old_k = torch.gather(k_tag, dim=2, index=idx_w).squeeze(2)
                new_k = torch.where(wm, k_w_all[:, ti], old_k)
                k_tag = k_tag.scatter(2, idx_w, new_k.unsqueeze(2))
        return torch.stack(hits, dim=1), k_tag

    def _compute_iso_gate_in(
        self,
        k_src: torch.Tensor,
        k_lags: torch.Tensor,
    ) -> torch.Tensor:
        k_norm_t = F.normalize(k_src.float(), dim=-1)
        iso_cat = torch.cat((k_norm_t, k_lags[:, :, 0], k_lags[:, :, 1], k_lags[:, :, 2]), dim=-1)
        return F.normalize(iso_cat, dim=-1)

    def _compute_iso_sp_in(
        self,
        k_src: torch.Tensor,
        k_lags: torch.Tensor,
    ) -> torch.Tensor:
        if self.hash_iso_sp_lags == 4:
            return self._compute_iso_gate_in(k_src, k_lags)
        k_norm_t = F.normalize(k_src.float(), dim=-1)
        if self.hash_iso_sp_lags == 2:
            return torch.cat((k_norm_t, k_lags[:, :, 0]), dim=-1)
        iso_cat = torch.cat((k_norm_t, k_lags[:, :, 0], k_lags[:, :, 1]), dim=-1)
        return F.normalize(iso_cat, dim=-1)

    def _compute_e_basis(
        self,
        x_emb: torch.Tensor,
        e_hist_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            seq_len = int(x_emb.shape[1])
            e_full_det = torch.cat((e_hist_in.to(device=x_emb.device, dtype=torch.float32), x_emb.detach().float()), dim=1)
            e1 = e_full_det[:, 2 : 2 + seq_len]
            e2 = e_full_det[:, 1 : 1 + seq_len]
            n1 = e1.norm(dim=-1, keepdim=True)
            u1_f = torch.where(n1 > 1e-6, e1 / n1.clamp_min(1e-6), torch.zeros_like(e1))
            e2_o = e2 - (e2 * u1_f).sum(dim=-1, keepdim=True) * u1_f
            n2 = e2_o.norm(dim=-1, keepdim=True)
            u2_f = torch.where(n2 > 1e-6, e2_o / n2.clamp_min(1e-6), torch.zeros_like(e2_o))
            e_hist_out = e_full_det[:, -3:].contiguous().clone() if seq_len > 1 else e_full_det[:, -3:]
            u1 = u1_f.to(x_emb.dtype)
            u2 = u2_f.to(x_emb.dtype)
        return u1, u2, e_hist_out

    def _project_h_syn_with_basis(
        self,
        h: torch.Tensor,
        x_emb: torch.Tensor,
        e_hist_in: torch.Tensor,
        *,
        need_sp_cat: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_len = int(h.shape[1])
        u1, u2, e_hist_out = self._compute_e_basis(x_emb, e_hist_in)
        c1 = (h * u1).sum(dim=-1, keepdim=True, dtype=torch.float32).to(h.dtype)
        c2 = (h * u2).sum(dim=-1, keepdim=True, dtype=torch.float32).to(h.dtype)
        h_syn = h - c1 * u1 - c2 * u2
        en_full = self.en(torch.cat((e_hist_in.to(device=x_emb.device, dtype=x_emb.dtype), x_emb), dim=1))
        en_x = en_full[:, 3 : 3 + seq_len]
        if not need_sp_cat:
            return h_syn, en_x, en_full, e_hist_out, u1, u2
        sp_cat = torch.cat((en_x, en_full[:, 2 : 2 + seq_len], en_full[:, 1 : 1 + seq_len], en_full[:, 0:seq_len]), dim=-1)
        sp_in = F.normalize(sp_cat.float(), dim=-1).to(sp_cat.dtype) if (self.hash_sp_linear or self.hash_local_wg) else (0.5 * sp_cat)
        return h_syn, en_x, sp_in, e_hist_out, u1, u2

    def _project_h_syn(
        self,
        h: torch.Tensor,
        x_emb: torch.Tensor,
        e_hist_in: torch.Tensor,
        *,
        need_sp_cat: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_syn, en_x, sp_in, e_hist_out, _, _ = self._project_h_syn_with_basis(h, x_emb, e_hist_in, need_sp_cat=need_sp_cat)
        return h_syn, en_x, sp_in, e_hist_out

    def _compute_wg_tx_logits(
        self,
        gate_in: torch.Tensor,
        seq_len: int,
        *,
        is_en_full: bool,
    ) -> torch.Tensor:
        assert self.wg_tx_local is not None
        if self.wg_tx_log_scale is None:
            wg_scale: float | torch.Tensor = 8.0
        elif (
            (not self.training)
            and self._eval_packed
            and self._eval_wg_scale is not None
            and self._eval_wg_scale.device == gate_in.device
        ):
            wg_scale = self._eval_wg_scale
        else:
            wg_scale = self.wg_tx_log_scale.float().exp().clamp(8.0, 48.0)
        if is_en_full:
            if (
                seq_len == 1
                and (not self.training)
                and self._eval_packed
                and self._eval_w_wg_norm is not None
                and self._eval_w_wg_norm.device == gate_in.device
            ):
                w_st = self._eval_w_wg_norm.to(gate_in.dtype)
                dot = (gate_in * w_st.unsqueeze(0)).sum(dim=(-2, -1), dtype=torch.float32).view(int(gate_in.shape[0]), 1, 1)
                nrm = (gate_in * gate_in).sum(dim=(-2, -1), dtype=torch.float32).clamp_min(1e-12).sqrt().view(int(gate_in.shape[0]), 1, 1)
                return wg_scale * (dot / nrm - 0.22) + self.wg_tx_local.bias.float()
            w_wg = F.normalize(self.wg_tx_local.weight.float(), dim=-1).to(gate_in.dtype)
            w0, w1, w2, w3 = w_wg.split(self.d, dim=-1)
            dot = (
                F.linear(gate_in[:, 3 : 3 + seq_len], w0)
                + F.linear(gate_in[:, 2 : 2 + seq_len], w1)
                + F.linear(gate_in[:, 1 : 1 + seq_len], w2)
                + F.linear(gate_in[:, 0:seq_len], w3)
            ).float()
            en_sq = (gate_in * gate_in).sum(dim=-1, keepdim=True, dtype=torch.float32)
            nrm = (
                en_sq[:, 3 : 3 + seq_len]
                + en_sq[:, 2 : 2 + seq_len]
                + en_sq[:, 1 : 1 + seq_len]
                + en_sq[:, 0:seq_len]
            ).clamp_min(1e-12).sqrt()
            return wg_scale * (dot / nrm - 0.22) + self.wg_tx_local.bias.float()
        u_wg = F.normalize(gate_in.float(), dim=-1)
        w_wg = F.normalize(self.wg_tx_local.weight.float(), dim=-1)
        return wg_scale * (F.linear(u_wg, w_wg) - 0.22) + self.wg_tx_local.bias.float()

    def _compute_sp_logits(self, sp_in: torch.Tensor, hn: torch.Tensor | None = None) -> torch.Tensor | None:
        del hn
        if (not self.use_savepoint) or (self.sp is None):
            return None
        if self.hash_sp_linear and isinstance(self.sp, nn.Linear):
            u_raw = sp_in.float()
            if self.hash_iso_gates:
                is_win2 = self.hash_iso_sp_lags == 2
                w_raw = self.sp.weight.float()
                sp_b = -1.5 - 8.5 * torch.sigmoid(self.sp.bias.float())
                if is_win2:
                    k0, k1 = u_raw.chunk(2, dim=-1)
                    cos01 = (k0 * k1).sum(dim=-1, keepdim=True)
                    innov = ((0.95 - cos01) / 0.10).clamp(0.0, 1.0)
                    w0, w1 = w_raw.chunk(2, dim=-1)
                    w0_b = w0 / w0.norm(dim=-1, keepdim=True).clamp_min(1.0)
                    w1_b = w1 / w1.norm(dim=-1, keepdim=True).clamp_min(1.0)
                    r0 = w0_b.norm(dim=-1).detach()
                    r1 = w1_b.norm(dim=-1).detach()
                    r_det = torch.sqrt(0.5 * (r0 * r0 + r1 * r1))
                    r_dag = torch.minimum(r0, r1)
                    d0 = F.linear(k0, w0_b)
                    d1 = F.linear(k1, w1_b)
                    smin = (-torch.logsumexp(torch.stack((-12.0 * d0, -12.0 * d1), dim=0), dim=0) + math.log(2.0)) / 12.0
                    raw_cos = smin * innov
                    sc_sp = 26.0 if self.sp_scale_override is None else float(self.sp_scale_override)
                    m_sp = 0.60
                else:
                    u = F.normalize(u_raw, dim=-1)
                    sc_sp = 22.0 if self.sp_scale_override is None else float(self.sp_scale_override)
                    m_sp = 0.45
                    w_n = w_raw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    w_ball = w_raw / w_n.clamp_min(1.0)
                    r_det = w_ball.norm(dim=-1).detach()
                    r_dag = r_det
                    raw_cos = F.linear(u, w_ball)
                cmd_logits = sc_sp * (raw_cos - m_sp * r_det) + sp_b * (1.0 - r_det)
                rb_ready = torch.tanh(self.ram_alpha.detach()).abs() >= 0.15
                push_ready = rb_ready & (r_dag[1] >= 0.55)
                rel_ready = push_ready & (r_dag[0] >= 0.55)
                z_push_probe = torch.where(
                    rb_ready,
                    torch.full_like(cmd_logits[..., 0:1], -1.8),
                    torch.full_like(cmd_logits[..., 0:1], -20.0),
                )
                z_push = torch.where(push_ready, cmd_logits[..., 0:1], z_push_probe)
                z_rb = torch.where(rb_ready, cmd_logits[..., 1:2], torch.full_like(cmd_logits[..., 1:2], -20.0))
                z_rel = torch.where(rel_ready, cmd_logits[..., 2:3], torch.full_like(cmd_logits[..., 2:3], -20.0))
                cmd_logits = torch.cat((z_push, z_rb, z_rel), dim=-1)
            else:
                sc_sp = 22.0 if self.sp_scale_override is None else float(self.sp_scale_override)
                u = F.normalize(u_raw, dim=-1)
                w_sp = F.normalize(self.sp.weight.float(), dim=-1)
                cmd_logits = sc_sp * (F.linear(u, w_sp) - 0.45) + self.sp.bias.float()
            z_hold = torch.zeros_like(cmd_logits[..., :1])
            return torch.cat((z_hold, cmd_logits), dim=-1)
        return self.sp(sp_in).float()

    def _compute_ctx_sp_with_state(
        self,
        tok_ids: torch.Tensor | None,
        h0_src: torch.Tensor,
        prev_tok_id: torch.Tensor | None = None,
        prev_op_mass: torch.Tensor | None = None,
        *,
        x_emb: torch.Tensor | None = None,
        prev_u_hist: torch.Tensor | None = None,
        prev_sem_hist: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        assert (self.sp_auth_mlp is not None) or (self.sp_auth_w is not None and self.sp_auth_b is not None)
        bsz, seq_len = int(h0_src.shape[0]), int(h0_src.shape[1])
        dev = h0_src.device
        if prev_op_mass is None:
            pm = torch.zeros((bsz, 1, 3), device=dev, dtype=torch.float32)
        else:
            pm = prev_op_mass.to(device=dev, dtype=torch.float32)
            if int(pm.shape[-1]) == 1:
                pm = pm.expand(bsz, 1, 3)
        next_pt: torch.Tensor | None = None
        next_sh: torch.Tensor | None = None
        if self.hash_semantic_ctrl:
            assert self.sp_sem_conv is not None and self.sp_sem_out is not None
            h_s0 = h0_src.float()
            h_centered = h_s0 - h_s0.mean(dim=-1, keepdim=True)
            h_unit = F.normalize(h_centered, dim=-1, eps=1e-6)
            sh = (
                torch.zeros((bsz, 3, self.d), device=dev, dtype=torch.float32)
                if prev_sem_hist is None
                else prev_sem_hist.to(device=dev, dtype=torch.float32)
            )
            h_cat = torch.cat((sh, h_unit), dim=1)
            next_sh = h_cat[:, -3:].detach().float()
            sem_hid = F.silu(self.sp_sem_conv(h_cat.transpose(1, 2).to(self.sp_sem_conv.weight.dtype))).transpose(1, 2)
            g_pair = torch.sigmoid(self.sp_sem_out(sem_hid).float())
            if tok_ids is not None:
                pt_s = (
                    torch.full((bsz, 2), -1, device=dev, dtype=torch.int64)
                    if prev_tok_id is None
                    else prev_tok_id.to(device=dev, dtype=torch.int64)
                )
                if int(pt_s.shape[1]) == 1:
                    pt_s = torch.cat((torch.full((bsz, 1), -1, device=dev, dtype=torch.int64), pt_s), dim=1)
                next_pt = torch.cat((pt_s, tok_ids.to(torch.int64)), dim=1)[:, -2:].detach()
            else:
                next_pt = torch.full((bsz, 2), -1, device=dev, dtype=torch.int64)
        else:
            assert self.sp_bi1 is not None and self.sp_bi2 is not None and self.sp_tok_bias is not None and tok_ids is not None
            if prev_tok_id is None:
                pt = torch.full((bsz, 2), -1, device=dev, dtype=torch.int64)
            else:
                pt = prev_tok_id.to(device=dev, dtype=torch.int64)
                if int(pt.shape[1]) == 1:
                    pt = torch.cat((torch.full((bsz, 1), -1, device=dev, dtype=torch.int64), pt), dim=1)
            tok_i64 = tok_ids.to(torch.int64)
            tok_cat = torch.cat((pt, tok_i64), dim=1)
            ids_p1 = tok_cat[:, 1 : 1 + seq_len]
            ids_p2 = tok_cat[:, 0:seq_len]
            h1 = (ids_p2.clamp_min(0) * 10131 + ids_p1.clamp_min(0) * 27577 + tok_i64 * 31064) % 32749
            h2 = (ids_p2.clamp_min(0) * 7585 + ids_p1.clamp_min(0) * 8789 + tok_i64 * 21271 + 17) % 32719
            a0 = 16.0 * self.sp_bi1(h1).float()
            a1 = 16.0 * self.sp_bi2(h2).float()
            eff_bias = torch.maximum(self.sp_tok_bias.float(), self._sp_bias_floor)
            z_pair = -torch.logsumexp(torch.stack((-a0, -a1), dim=0), dim=0) + math.log(2.0) + eff_bias.view(1, 1, 3)
            g_pair = torch.sigmoid(z_pair) * (ids_p1 >= 0).unsqueeze(-1).to(z_pair.dtype)
            next_pt = tok_cat[:, -2:].detach()
        next_uh: torch.Tensor | None = None
        if self.hash_auth_maxpool and self.sp_auth_w is not None and self.sp_auth_b is not None:
            xe_src = x_emb if x_emb is not None else h0_src
            en_u = F.normalize(F.layer_norm(xe_src, (self.d,)).float(), dim=-1, eps=1e-6)
            w_a = self.sp_auth_w.float()
            w_a = w_a / w_a.norm().clamp_min(1.0)
            v_cur = 10.0 * (en_u * w_a.view(1, 1, self.d)).sum(dim=-1)
            vh = (
                torch.zeros((bsz, 4), device=dev, dtype=torch.float32)
                if prev_u_hist is None
                else prev_u_hist.to(device=dev, dtype=torch.float32).reshape(bsz, 4)
            )
            v_cat = torch.cat((vh, v_cur), dim=1)
            next_uh = v_cat[:, -4:].detach().float().unsqueeze(-1)
            if seq_len == 1:
                v_win = vh.unsqueeze(1)
            else:
                v_win = torch.stack(
                    (
                        v_cat[:, 3 : 3 + seq_len],
                        v_cat[:, 2 : 2 + seq_len],
                        v_cat[:, 1 : 1 + seq_len],
                        v_cat[:, 0:seq_len],
                    ),
                    dim=-1,
                )
            veto_max = torch.logsumexp(v_win, dim=-1, keepdim=True) - math.log(4.0)
            b_a = self.sp_auth_b.float().clamp(-2.0, 4.0)
            raw_auth = b_a.view(1, 1, 1) - veto_max
        elif self.sp_auth_proj is not None and self.hash_auth_win > 1:
            assert self.sp_auth_mlp is not None
            xe_src = x_emb if x_emb is not None else h0_src
            xe_ln = F.layer_norm(xe_src, (self.d,))
            u_cur = self.sp_auth_proj(xe_ln.to(self.sp_auth_proj.weight.dtype)).float()
            w_a = int(self.hash_auth_win)
            uh = (
                torch.zeros((bsz, w_a - 1, self.sp_auth_dim), device=dev, dtype=torch.float32)
                if prev_u_hist is None
                else prev_u_hist.to(device=dev, dtype=torch.float32)
            )
            u_cat = torch.cat((uh, u_cur), dim=1)
            if seq_len == 1:
                u_win = u_cat.reshape(bsz, 1, w_a * self.sp_auth_dim)
            else:
                u_win = torch.cat([u_cat[:, k : k + seq_len, :] for k in range(w_a)], dim=-1)
            next_uh = u_cat[:, -(w_a - 1) :].detach().float()
            if seq_len == 1 and (not self.training):
                a0_m = self.sp_auth_mlp[0]
                a1_m = self.sp_auth_mlp[2]
                a_hid = F.silu(F.linear(u_win.to(a0_m.weight.dtype), a0_m.weight, a0_m.bias))
                raw_auth = (a_hid * a1_m.weight.view(1, 1, -1)).sum(dim=-1, keepdim=True, dtype=torch.float32) + a1_m.bias.float()
            else:
                raw_auth = self.sp_auth_mlp(u_win.to(self.sp_auth_mlp[0].weight.dtype)).float()
        else:
            assert self.sp_auth_mlp is not None
            h0_ln = F.layer_norm(h0_src, (self.d,))
            if seq_len == 1 and (not self.training):
                a0_m = self.sp_auth_mlp[0]
                a1_m = self.sp_auth_mlp[2]
                a_hid = F.silu(F.linear(h0_ln.to(a0_m.weight.dtype), a0_m.weight, a0_m.bias))
                raw_auth = (
                    a_hid.unsqueeze(2) * a1_m.weight.view(1, 1, self.sp_auth_out_ch, -1)
                ).sum(dim=-1, dtype=torch.float32) + a1_m.bias.float()
            else:
                raw_auth = self.sp_auth_mlp(h0_ln.to(self.sp_auth_mlp[0].weight.dtype)).float()
        auth_cap = 6.0 if self.sp_auth_out_ch == 3 else 3.5
        g_ctx = torch.sigmoid(auth_cap * torch.tanh(raw_auth / auth_cap))
        if self.hash_semantic_ctrl:
            rb_ready = torch.tanh(self.ram_alpha.detach()).abs() >= 0.15
            op_ready = torch.stack((rb_ready, rb_ready, rb_ready)).view(1, 1, 3)
            ste_ready = rb_ready.view(1, 1, 1)
        elif (
            (not self.training)
            and self._eval_packed
            and self._eval_op_ready is not None
            and self._eval_op_ready.device == dev
            and ((not self.hash_ste_hard_sp) or (self._eval_ste_ready is not None and self._eval_ste_ready.device == dev))
        ):
            op_ready = self._eval_op_ready
            ste_ready = self._eval_ste_ready if self._eval_ste_ready is not None else torch.zeros((1, 1, 1), device=dev, dtype=torch.bool)
        else:
            assert self.sp_bi1 is not None and self.sp_bi2 is not None
            rb_ready = torch.tanh(self.ram_alpha.detach()).abs() >= 0.15
            max_push = 16.0 * torch.minimum(self.sp_bi1.weight.detach()[:, 0].max(), self.sp_bi2.weight.detach()[:, 0].max())
            max_rb = 16.0 * torch.minimum(self.sp_bi1.weight.detach()[:, 1].max(), self.sp_bi2.weight.detach()[:, 1].max())
            rel_ready = rb_ready & (max_push >= 6.0) & (max_rb >= 6.0)
            op_ready = torch.stack((rb_ready, rb_ready, rel_ready)).view(1, 1, 3)
            if self.hash_ste_hard_sp:
                max_rel = 16.0 * torch.minimum(self.sp_bi1.weight.detach()[:, 2].max(), self.sp_bi2.weight.detach()[:, 2].max())
                ste_ready = (rb_ready & (max_push >= 8.0) & (max_rb >= 8.0) & (max_rel >= 8.0)).view(1, 1, 1)
            else:
                ste_ready = torch.zeros((1, 1, 1), device=dev, dtype=torch.bool)
        p_raw = torch.where(op_ready, g_pair * g_ctx, torch.zeros_like(g_pair))
        p_prev1 = torch.cat((pm, p_raw[:, :-1]), dim=1) if seq_len > 1 else pm
        p_any_prev1 = p_prev1.sum(dim=-1).clamp_max(1.0)
        refrac = torch.stack(
            (
                (1.0 - p_any_prev1).clamp_min(0.0),
                (1.0 - p_prev1[..., 1] - p_prev1[..., 2]).clamp_min(0.0),
                (1.0 - p_prev1[..., 2]).clamp_min(0.0),
            ),
            dim=-1,
        )
        p_eff = p_raw * refrac
        p_ops = p_eff / p_eff.sum(dim=-1, keepdim=True).clamp_min(1.0)
        p_hold = (1.0 - p_ops.sum(dim=-1, keepdim=True)).clamp_min(0.0)
        spp = torch.cat((p_hold, p_ops), dim=-1)
        if self.hash_ste_hard_sp:
            spp_hard = F.one_hot(spp.argmax(dim=-1), num_classes=4).to(dtype=spp.dtype)
            spp_ste = spp + (spp_hard - spp).detach()
            spp = torch.where(ste_ready, spp_ste, spp)
        if self.sp_detach_in_fwd and self.training:
            spp = spp.detach()
        return spp, next_pt, p_raw[:, -1:].detach().float(), next_uh, next_sh

    def _compute_spp(
        self,
        sp_in: torch.Tensor,
        tau: float = 1.0,
        *,
        h: torch.Tensor | None = None,
        hn: torch.Tensor | None = None,
        h_auth: torch.Tensor | None = None,
        tok_ids: torch.Tensor | None = None,
        prev_tok_id: torch.Tensor | None = None,
        prev_op_mass: torch.Tensor | None = None,
        x_emb: torch.Tensor | None = None,
        prev_u_hist: torch.Tensor | None = None,
        prev_sem_hist: torch.Tensor | None = None,
        cone_prog: float | None = None,
    ) -> torch.Tensor | None:
        del tau, cone_prog
        if self.sp_force_override is not None:
            return self.sp_force_override
        if self._uses_auth_sp and ((self.sp_auth_mlp is not None) or (self.sp_auth_w is not None and self.sp_auth_b is not None)):
            h0_src = h_auth if h_auth is not None else (h if h is not None else hn)
            assert h0_src is not None
            spp, _, _, _, _ = self._compute_ctx_sp_with_state(
                tok_ids, h0_src, prev_tok_id=prev_tok_id, prev_op_mass=prev_op_mass,
                x_emb=x_emb, prev_u_hist=prev_u_hist, prev_sem_hist=prev_sem_hist,
            )
            return spp
        sp_logits = self._compute_sp_logits(sp_in)
        if sp_logits is None:
            return None
        if self.hash_sp_linear and isinstance(self.sp, nn.Linear):
            spp = F.softmax(sp_logits, dim=-1)
            if self.sp_auth is not None and hn is not None:
                auth_gate = torch.sigmoid(self.sp_auth(hn.to(self.sp_auth.weight.dtype)).float())
                p_ops = spp[..., 1:] * auth_gate
                p_hold = (1.0 - p_ops.sum(dim=-1, keepdim=True)).clamp_min(0.0)
                spp = torch.cat((p_hold, p_ops), dim=-1)
        else:
            spp = _entmax15(sp_logits, dim=-1)
        return spp.detach() if (self.sp_detach_in_fwd and self.training) else spp

    def _compute_spp_and_ctx_state(
        self,
        sp_in: torch.Tensor,
        tau: float,
        *,
        h: torch.Tensor,
        hn_auth: torch.Tensor,
        h_auth: torch.Tensor | None,
        tok_ids: torch.Tensor | None,
        prev_tok_id: torch.Tensor | None,
        prev_op_mass: torch.Tensor | None,
        x_emb: torch.Tensor | None = None,
        prev_u_hist: torch.Tensor | None = None,
        prev_sem_hist: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if (
            self.use_savepoint
            and self._uses_auth_sp
            and (self.sp_force_override is None)
            and ("_compute_spp" not in self.__dict__)
        ):
            h0_src = h_auth if h_auth is not None else h
            return self._compute_ctx_sp_with_state(
                tok_ids, h0_src, prev_tok_id=prev_tok_id, prev_op_mass=prev_op_mass,
                x_emb=x_emb, prev_u_hist=prev_u_hist, prev_sem_hist=prev_sem_hist,
            )
        if self._uses_auth_sp:
            spp = self._compute_spp(
                sp_in, tau, h=h, hn=hn_auth, h_auth=h_auth, tok_ids=tok_ids,
                prev_tok_id=prev_tok_id, prev_op_mass=prev_op_mass,
                x_emb=x_emb, prev_u_hist=prev_u_hist, prev_sem_hist=prev_sem_hist,
            )
            if self.use_savepoint:
                bsz_f = int(h.shape[0])
                next_pt: torch.Tensor | None = None
                if tok_ids is not None:
                    pt_f = (
                        torch.full((bsz_f, 2), -1, device=h.device, dtype=torch.int64)
                        if prev_tok_id is None
                        else prev_tok_id.to(device=h.device, dtype=torch.int64)
                    )
                    if int(pt_f.shape[1]) == 1:
                        pt_f = torch.cat((torch.full((bsz_f, 1), -1, device=h.device, dtype=torch.int64), pt_f), dim=1)
                    next_pt = torch.cat((pt_f, tok_ids.to(torch.int64)), dim=1)[:, -2:].detach()
                else:
                    next_pt = torch.full((bsz_f, 2), -1, device=h.device, dtype=torch.int64)
                next_pm = (
                    spp[:, -1:, 1:].detach().float()
                    if spp is not None
                    else torch.zeros((bsz_f, 1, 3), device=h.device, dtype=torch.float32)
                )
                next_uh: torch.Tensor | None = None
                if self.hash_auth_maxpool and self.sp_auth_w is not None:
                    xe_src = x_emb if x_emb is not None else (h_auth if h_auth is not None else h)
                    en_u = F.normalize(F.layer_norm(xe_src, (self.d,)).float(), dim=-1, eps=1e-6)
                    w_a = self.sp_auth_w.float()
                    w_a = w_a / w_a.norm().clamp_min(1.0)
                    v_cur = 10.0 * (en_u * w_a.view(1, 1, self.d)).sum(dim=-1)
                    vh = (
                        torch.zeros((bsz_f, 4), device=h.device, dtype=torch.float32)
                        if prev_u_hist is None
                        else prev_u_hist.to(device=h.device, dtype=torch.float32).reshape(bsz_f, 4)
                    )
                    next_uh = torch.cat((vh, v_cur), dim=1)[:, -4:].detach().float().unsqueeze(-1)
                elif self.sp_auth_proj is not None and self.hash_auth_win > 1:
                    xe_src = x_emb if x_emb is not None else (h_auth if h_auth is not None else h)
                    u_cur = self.sp_auth_proj(F.layer_norm(xe_src, (self.d,)).to(self.sp_auth_proj.weight.dtype)).float()
                    w_a = int(self.hash_auth_win)
                    uh = (
                        torch.zeros((bsz_f, w_a - 1, self.sp_auth_dim), device=h.device, dtype=torch.float32)
                        if prev_u_hist is None
                        else prev_u_hist.to(device=h.device, dtype=torch.float32)
                    )
                    next_uh = torch.cat((uh, u_cur), dim=1)[:, -(w_a - 1) :].detach().float()
                next_sh: torch.Tensor | None = None
                if self.hash_semantic_ctrl:
                    h0_s = (h_auth if h_auth is not None else h).float()
                    h_u = F.normalize(h0_s - h0_s.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)
                    sh0 = (
                        torch.zeros((bsz_f, 3, self.d), device=h.device, dtype=torch.float32)
                        if prev_sem_hist is None
                        else prev_sem_hist.to(device=h.device, dtype=torch.float32)
                    )
                    next_sh = torch.cat((sh0, h_u), dim=1)[:, -3:].detach().float()
                return spp, next_pt, next_pm, next_uh, next_sh
            return spp, None, None, None, None
        return self._compute_spp(sp_in, tau, hn=hn_auth), None, None, None, None

    def _decode_pre_cache_ctrl(
        self,
        h: torch.Tensor,
        x_emb: torch.Tensor,
        e_hist_0: torch.Tensor,
        k_src: torch.Tensor,
        key_hist: torch.Tensor | None,
        h_auth: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        bsz, seq_len, _ = h.shape
        n_sf = int(self.stack_free_heads)
        n_tx = self.n_heads - n_sf
        need_sp_cat = (not self.hash_iso_gates) and (not self._uses_auth_sp)
        h_syn, en_x, sp_in, e_hist_out, u1, u2 = self._project_h_syn_with_basis(h, x_emb, e_hist_0, need_sp_cat=need_sp_cat)
        hn = self.hn(h_syn)
        hn_auth = self.hn(h_auth) if h_auth is not None else hn
        b_lags, k_lags, k_sp_t, k_sp_lags, next_hist = self._compute_bucket_and_sp_lags(k_src, key_hist)
        gate_in = self._compute_iso_gate_in(k_sp_t, k_sp_lags) if self.hash_iso_wg else sp_in
        sp_gate_in = (
            self._compute_iso_sp_in(k_sp_t, k_sp_lags)
            if (self.hash_iso_gates and self.hash_sp_linear)
            else (self._compute_iso_gate_in(k_sp_t, k_sp_lags) if self.hash_iso_gates else sp_in)
        )
        lag_idx = self.write_lag_idx.view(1, 1, self.n_heads, 1).expand(bsz, seq_len, self.n_heads, 1)
        b_write = torch.gather(b_lags, dim=-1, index=lag_idx).squeeze(-1)
        if int(self.vp.out_features) == (n_sf + 1) * self.dm:
            v_g = self.vp(en_x.to(self.vp.weight.dtype)).float().view(bsz, seq_len, n_sf + 1, self.dm)
            v_in = torch.cat((v_g[:, :, :n_sf, :], v_g[:, :, n_sf : n_sf + 1, :].expand(bsz, seq_len, n_tx, self.dm)), dim=2)
        else:
            v_in = self.vp(en_x.to(self.vp.weight.dtype)).float().view(bsz, seq_len, self.n_heads, self.dm)
        z_wg_c = (hn.unsqueeze(2) * self.wg.weight[:n_sf].view(1, 1, n_sf, self.d)).sum(dim=-1, dtype=torch.float32) + self.wg.bias[:n_sf].float()
        beta_c = _entmax15_binary(z_wg_c)
        tr_c_raw = (
            hn.unsqueeze(2) * self.tap_r.weight[: 4 * n_sf].view(1, 1, 4 * n_sf, self.d)
        ).sum(dim=-1, dtype=torch.float32) + self.tap_r.bias[: 4 * n_sf].float()
        tr_c = _entmax15(tr_c_raw.view(bsz, seq_len, n_sf, 4), dim=-1)[..., 1:]
        k_lags_c = k_lags.unsqueeze(2).expand(bsz, seq_len, n_sf, 3, self.d_key)
        k_write_c = k_lags[:, :, self.write_lag_idx[:n_sf], :]
        k_lags_t = k_lags.unsqueeze(2).expand(bsz, seq_len, n_tx, 3, self.d_key)
        k_write_t = k_lags[:, :, self.write_lag_idx[n_sf:], :]
        return (
            u1, u2, e_hist_out, hn_auth, gate_in, sp_gate_in, next_hist,
            b_lags, b_write, v_in, beta_c, tr_c, k_lags_c, k_write_c, k_lags_t, k_write_t,
        )

    def _decode_mid_tx_ctrl(
        self,
        h: torch.Tensor,
        u1: torch.Tensor,
        u2: torch.Tensor,
        hn_auth: torch.Tensor,
        reads_c: torch.Tensor,
        gate_in: torch.Tensor,
        sp_gate_in: torch.Tensor,
        tau_sp: float,
        h_auth: torch.Tensor | None = None,
        tok_ids: torch.Tensor | None = None,
        prev_tok_id: torch.Tensor | None = None,
        prev_op_mass: torch.Tensor | None = None,
        x_emb: torch.Tensor | None = None,
        prev_u_hist: torch.Tensor | None = None,
        prev_sem_hist: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        bsz, seq_len, _ = h.shape
        n_sf = int(self.stack_free_heads)
        n_tx = self.n_heads - n_sf
        assert self.ram_alpha_cache is not None
        reads_c_scaled = reads_c * self.head_gain.float()[:n_sf].view(1, 1, n_sf, 1)
        reads_c_flat = reads_c_scaled.reshape(bsz, seq_len, n_sf * self.dm).to(self.op.weight.dtype)
        out_cache = F.linear(reads_c_flat, self.op.weight[:, : n_sf * self.dm]) * self.read_scale
        h_rms = (h * h).mean(dim=-1, keepdim=True, dtype=torch.float32).add(1e-6).sqrt().to(h.dtype)
        alpha_c = torch.tanh(self.ram_alpha_cache).to(h.dtype)
        yc = alpha_c * h_rms * out_cache.to(h.dtype)
        h_mid = h + yc
        c1_m = (h_mid * u1).sum(dim=-1, keepdim=True, dtype=torch.float32).to(h_mid.dtype)
        c2_m = (h_mid * u2).sum(dim=-1, keepdim=True, dtype=torch.float32).to(h_mid.dtype)
        h_syn_mid = h_mid - c1_m * u1 - c2_m * u2
        hn_tx = self.hn(h_syn_mid)
        wg_uses_en_full = (not self.hash_iso_wg) and (self.hash_iso_gates or self._uses_auth_sp)
        if self.wg_tx_local is not None:
            z_wg_tx = self._compute_wg_tx_logits(gate_in, seq_len, is_en_full=wg_uses_en_full)
            beta_tx = _entmax15_binary(z_wg_tx).expand(bsz, seq_len, n_tx)
        else:
            z_wg_tx = F.linear(hn_tx, self.wg.weight[n_sf : n_sf + 1], self.wg.bias[n_sf : n_sf + 1]).float()
            beta_tx = _entmax15_binary(z_wg_tx).expand(bsz, seq_len, n_tx)
        tr_tx_raw = (
            hn_tx.unsqueeze(2) * self.tap_r.weight[4 * n_sf : 4 * (n_sf + 1)].view(1, 1, 4, self.d)
        ).sum(dim=-1, dtype=torch.float32) + self.tap_r.bias[4 * n_sf : 4 * (n_sf + 1)].float()
        tr_tx_1 = _entmax15(tr_tx_raw.view(bsz, seq_len, 1, 4), dim=-1)[..., 1:]
        tr_tx = tr_tx_1.expand(bsz, seq_len, n_tx, 3)
        spp, next_pt, next_pm, next_uh, next_sh = self._compute_spp_and_ctx_state(
            sp_gate_in, tau_sp, h=h, hn_auth=hn_auth, h_auth=h_auth, tok_ids=tok_ids,
            prev_tok_id=prev_tok_id, prev_op_mass=prev_op_mass,
            x_emb=x_emb, prev_u_hist=prev_u_hist, prev_sem_hist=prev_sem_hist,
        )
        return h_mid, h_rms, yc, beta_tx, tr_tx, spp, next_pt, next_pm, next_uh, next_sh

    def can_prepare_decode_l0(self) -> bool:
        n_sf = int(self.stack_free_heads) if (0 < int(self.stack_free_heads) < self.n_heads) else 0
        return bool(
            self.hash_residual_tx
            and self.hash_tied_tx
            and n_sf > 0
            and self.ram_alpha_cache is not None
            and self.hash_matrix_delta
            and self.wg_tx_local is not None
            and self.hash_ctx_sp
            and (not self.hash_semantic_ctrl)
            and (not self.hash_ctx_keys)
            and (not self.hash_iso_wg)
            and (not self.training)
            and (self.sp_force_override is None)
            and ("_compute_spp" not in self.__dict__)
        )

    def can_prepare_train_l0(self) -> bool:
        n_sf = int(self.stack_free_heads) if (0 < int(self.stack_free_heads) < self.n_heads) else 0
        return bool(
            self.hash_residual_tx
            and self.hash_tied_tx
            and n_sf > 0
            and self.ram_alpha_cache is not None
            and self.hash_matrix_delta
            and self.wg_tx_local is not None
            and self.hash_ctx_sp
            and (not self.hash_semantic_ctrl)
            and (not self.hash_ctx_keys)
            and (not self.hash_iso_wg)
            and (self.sp_force_override is None)
            and ("_compute_spp" not in self.__dict__)
        )

    def _decode_prep_l0_ctrl(
        self,
        x_emb: torch.Tensor,
        e_hist_0: torch.Tensor,
        k_src: torch.Tensor,
        key_hist: torch.Tensor | None,
        h_auth: torch.Tensor,
        tok_ids: torch.Tensor,
        prev_tok_0: torch.Tensor | None,
        prev_mass_0: torch.Tensor | None,
        prev_uh_0: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        bsz, seq_len, _ = x_emb.shape
        n_sf = int(self.stack_free_heads)
        n_tx = self.n_heads - n_sf
        u1, u2, e_hist_out = self._compute_e_basis(x_emb, e_hist_0)
        en_full = self.en(torch.cat((e_hist_0.to(device=x_emb.device, dtype=x_emb.dtype), x_emb), dim=1))
        en_x = en_full[:, 3 : 3 + seq_len]
        b_lags, k_lags, _, _, next_hist = self._compute_bucket_and_sp_lags(k_src, key_hist)
        lag_idx = self.write_lag_idx.view(1, 1, self.n_heads, 1).expand(bsz, seq_len, self.n_heads, 1)
        b_write = torch.gather(b_lags, dim=-1, index=lag_idx).squeeze(-1)
        if int(self.vp.out_features) == (n_sf + 1) * self.dm:
            v_g = self.vp(en_x.to(self.vp.weight.dtype)).float().view(bsz, seq_len, n_sf + 1, self.dm)
            v_in = torch.cat((v_g[:, :, :n_sf, :], v_g[:, :, n_sf : n_sf + 1, :].expand(bsz, seq_len, n_tx, self.dm)), dim=2)
        else:
            v_in = self.vp(en_x.to(self.vp.weight.dtype)).float().view(bsz, seq_len, self.n_heads, self.dm)
        k_lags_c = k_lags.unsqueeze(2).expand(bsz, seq_len, n_sf, 3, self.d_key)
        k_write_c = k_lags[:, :, self.write_lag_idx[:n_sf], :]
        k_lags_t = k_lags.unsqueeze(2).expand(bsz, seq_len, n_tx, 3, self.d_key)
        k_write_t = k_lags[:, :, self.write_lag_idx[n_sf:], :]
        z_wg_tx = self._compute_wg_tx_logits(en_full, seq_len, is_en_full=True)
        beta_tx = _entmax15_binary(z_wg_tx).expand(bsz, seq_len, n_tx)
        spp, next_pt, next_pm, next_uh, _ = self._compute_ctx_sp_with_state(
            tok_ids, h_auth, prev_tok_id=prev_tok_0, prev_op_mass=prev_mass_0,
            x_emb=x_emb, prev_u_hist=prev_uh_0,
        )
        return (
            u1, u2, e_hist_out, next_hist, b_lags, b_write, v_in,
            k_lags_c, k_write_c, k_lags_t, k_write_t, beta_tx, spp, next_pt, next_pm, next_uh,
        )

    def prepare_decode_l0(
        self,
        x_emb: torch.Tensor,
        tok_ids: torch.Tensor,
        h_auth: torch.Tensor,
        st_ram: dict[str, torch.Tensor],
        key_hist: torch.Tensor | None,
        *,
        k_src: torch.Tensor | None = None,
        inplace_hist: bool = False,
    ) -> tuple[Any, ...]:
        if k_src is None:
            k_src = _hash_rademacher_basis(tok_ids, self.k_src_dim, x_emb.dtype)
        bsz = int(x_emb.shape[0])
        e_hist_0 = (
            st_ram["E_hist"]
            if ("E_hist" in st_ram and int(st_ram["E_hist"].shape[1]) == 3)
            else torch.zeros((bsz, 3, self.d), device=x_emb.device, dtype=torch.float32)
        )
        prev_tok_0 = st_ram.get("prev_tok_id")
        prev_mass_0 = st_ram.get("prev_op_mass")
        prev_uh_0 = st_ram.get("prev_u_hist") if self._uses_u_hist else None
        (
            u1, u2, e_hist_out, next_hist, b_lags, b_write, v_in,
            k_lags_c, k_write_c, k_lags_t, k_write_t, beta_tx, spp, next_pt, next_pm, next_uh,
        ) = self._decode_prep_l0_fn(x_emb, e_hist_0, k_src, key_hist, h_auth, tok_ids, prev_tok_0, prev_mass_0, prev_uh_0)
        hist_updated = False
        if inplace_hist and ("E_hist" in st_ram) and (key_hist is not None):
            st_ram["E_hist"].copy_(e_hist_out)
            key_hist.copy_(next_hist)
            if ("prev_tok_id" in st_ram) and ("prev_op_mass" in st_ram):
                st_ram["prev_tok_id"].copy_(next_pt)
                st_ram["prev_op_mass"].copy_(next_pm)
            if (next_uh is not None) and ("prev_u_hist" in st_ram):
                st_ram["prev_u_hist"].copy_(next_uh)
            hist_updated = True
        return (
            u1, u2, e_hist_out, next_hist, b_lags, b_write, v_in,
            k_lags_c, k_write_c, k_lags_t, k_write_t, beta_tx, spp, next_pt, next_pm, next_uh, hist_updated,
        )

    def _decode_h_cache_ctrl(
        self,
        h: torch.Tensor,
        u1: torch.Tensor,
        u2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h.shape
        n_sf = int(self.stack_free_heads)
        c1 = (h * u1).sum(dim=-1, keepdim=True, dtype=torch.float32).to(h.dtype)
        c2 = (h * u2).sum(dim=-1, keepdim=True, dtype=torch.float32).to(h.dtype)
        hn = self.hn(h - c1 * u1 - c2 * u2)
        z_wg_c = (hn.unsqueeze(2) * self.wg.weight[:n_sf].view(1, 1, n_sf, self.d)).sum(dim=-1, dtype=torch.float32) + self.wg.bias[:n_sf].float()
        beta_c = _entmax15_binary(z_wg_c)
        tr_c_raw = (
            hn.unsqueeze(2) * self.tap_r.weight[: 4 * n_sf].view(1, 1, 4 * n_sf, self.d)
        ).sum(dim=-1, dtype=torch.float32) + self.tap_r.bias[: 4 * n_sf].float()
        tr_c = _entmax15(tr_c_raw.view(bsz, seq_len, n_sf, 4), dim=-1)[..., 1:]
        return beta_c, tr_c

    def _decode_h_tx_ctrl(
        self,
        h: torch.Tensor,
        u1: torch.Tensor,
        u2: torch.Tensor,
        reads_c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h.shape
        n_sf = int(self.stack_free_heads)
        n_tx = self.n_heads - n_sf
        assert self.ram_alpha_cache is not None
        reads_c_scaled = reads_c * self.head_gain.float()[:n_sf].view(1, 1, n_sf, 1)
        reads_c_flat = reads_c_scaled.reshape(bsz, seq_len, n_sf * self.dm).to(self.op.weight.dtype)
        out_cache = F.linear(reads_c_flat, self.op.weight[:, : n_sf * self.dm]) * self.read_scale
        h_rms = (h * h).mean(dim=-1, keepdim=True, dtype=torch.float32).add(1e-6).sqrt().to(h.dtype)
        alpha_c = torch.tanh(self.ram_alpha_cache).to(h.dtype)
        yc = alpha_c * h_rms * out_cache.to(h.dtype)
        h_mid = h + yc
        c1_m = (h_mid * u1).sum(dim=-1, keepdim=True, dtype=torch.float32).to(h_mid.dtype)
        c2_m = (h_mid * u2).sum(dim=-1, keepdim=True, dtype=torch.float32).to(h_mid.dtype)
        hn_tx = self.hn(h_mid - c1_m * u1 - c2_m * u2)
        tr_tx_raw = (
            hn_tx.unsqueeze(2) * self.tap_r.weight[4 * n_sf : 4 * (n_sf + 1)].view(1, 1, 4, self.d)
        ).sum(dim=-1, dtype=torch.float32) + self.tap_r.bias[4 * n_sf : 4 * (n_sf + 1)].float()
        tr_tx_1 = _entmax15(tr_tx_raw.view(bsz, seq_len, 1, 4), dim=-1)[..., 1:]
        tr_tx = tr_tx_1.expand(bsz, seq_len, n_tx, 3)
        return h_mid, h_rms, yc, tr_tx

    def _decode_post_tx_out(
        self,
        h_mid: torch.Tensor,
        h_rms: torch.Tensor,
        yc: torch.Tensor,
        reads_tx: torch.Tensor,
        tr_eff_tx: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = h_mid.shape
        n_sf = int(self.stack_free_heads)
        n_tx = self.n_heads - n_sf
        tx_hit_sum = tr_eff_tx.sum(dim=-1).sum(dim=-1, keepdim=True).clamp_min(1.0).unsqueeze(-1)
        reads_tx_n = reads_tx / tx_hit_sum
        reads_tx_scaled = reads_tx_n * self.head_gain.float()[n_sf:].view(1, 1, n_tx, 1)
        if int(self.op.in_features) == (n_sf + 1) * self.dm:
            reads_tx_flat = reads_tx_scaled.sum(dim=2).reshape(bsz, seq_len, self.dm).to(self.op.weight.dtype)
        else:
            reads_tx_flat = reads_tx_scaled.reshape(bsz, seq_len, n_tx * self.dm).to(self.op.weight.dtype)
        out_tx = F.linear(reads_tx_flat, self.op.weight[:, n_sf * self.dm :]) * self.read_scale
        alpha = torch.tanh(self.ram_alpha).to(h_mid.dtype)
        yt_raw = alpha * h_rms * out_tx.to(h_mid.dtype)
        yc_d = yc.detach()
        num = (yt_raw * yc_d).sum(dim=-1, keepdim=True, dtype=torch.float32)
        den = (yc_d * yc_d).sum(dim=-1, keepdim=True, dtype=torch.float32).clamp_min(1e-6)
        proj = (num / den).clamp_min(0.0).to(yt_raw.dtype)
        yt = yt_raw - proj * yc_d
        return h_mid + yt

    def _train_pre_cache_ctrl(
        self,
        h: torch.Tensor,
        x_emb: torch.Tensor,
        e_hist_0: torch.Tensor,
        k_src: torch.Tensor,
        key_hist: torch.Tensor | None,
        h_auth: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        bsz, seq_len, _ = h.shape
        n_sf = int(self.stack_free_heads)
        n_tx = self.n_heads - n_sf
        need_sp_cat = (not self.hash_iso_gates) and (not self._uses_auth_sp)
        h_syn, en_x, sp_in, e_hist_out, u1, u2 = self._project_h_syn_with_basis(h, x_emb, e_hist_0, need_sp_cat=need_sp_cat)
        hn = self.hn(h_syn)
        hn_auth = self.hn(h_auth) if h_auth is not None else hn
        b_lags, k_lags, k_sp_t, k_sp_lags, next_hist = self._compute_bucket_and_sp_lags(k_src, key_hist)
        gate_in = self._compute_iso_gate_in(k_sp_t, k_sp_lags) if self.hash_iso_wg else sp_in
        sp_gate_in = (
            self._compute_iso_sp_in(k_sp_t, k_sp_lags)
            if (self.hash_iso_gates and self.hash_sp_linear)
            else (self._compute_iso_gate_in(k_sp_t, k_sp_lags) if self.hash_iso_gates else sp_in)
        )
        lag_idx = self.write_lag_idx.view(1, 1, self.n_heads, 1).expand(bsz, seq_len, self.n_heads, 1)
        b_write = torch.gather(b_lags, dim=-1, index=lag_idx).squeeze(-1)
        if int(self.vp.out_features) == (n_sf + 1) * self.dm:
            v_g = self.vp(en_x.to(self.vp.weight.dtype)).float().view(bsz, seq_len, n_sf + 1, self.dm)
            v_in = torch.cat((v_g[:, :, :n_sf, :], v_g[:, :, n_sf : n_sf + 1, :].expand(bsz, seq_len, n_tx, self.dm)), dim=2)
        else:
            v_in = self.vp(en_x.to(self.vp.weight.dtype)).float().view(bsz, seq_len, self.n_heads, self.dm)
        z_wg_c = F.linear(hn, self.wg.weight[:n_sf], self.wg.bias[:n_sf]).float()
        beta_c = _entmax15_binary(z_wg_c)
        tr_c = _entmax15(
            F.linear(hn, self.tap_r.weight[: 4 * n_sf], self.tap_r.bias[: 4 * n_sf]).float().view(bsz, seq_len, n_sf, 4),
            dim=-1,
        )[..., 1:]
        k_lags_shared = k_lags.unsqueeze(2)
        k_write_c = k_lags[:, :, self.write_lag_idx[:n_sf], :]
        k_write_t = k_lags[:, :, self.write_lag_idx[n_sf:], :]
        return (
            u1, u2, e_hist_out, hn_auth, gate_in, sp_gate_in, next_hist,
            b_lags, b_write, v_in, beta_c, tr_c, k_lags_shared, k_write_c, k_write_t,
        )

    def _train_mid_tx_ctrl(
        self,
        h: torch.Tensor,
        u1: torch.Tensor,
        u2: torch.Tensor,
        hn_auth: torch.Tensor,
        reads_c: torch.Tensor,
        gate_in: torch.Tensor,
        sp_gate_in: torch.Tensor,
        tau_sp: float,
        h_auth: torch.Tensor | None = None,
        tok_ids: torch.Tensor | None = None,
        prev_tok_id: torch.Tensor | None = None,
        prev_op_mass: torch.Tensor | None = None,
        x_emb: torch.Tensor | None = None,
        prev_u_hist: torch.Tensor | None = None,
        prev_sem_hist: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        bsz, seq_len, _ = h.shape
        n_sf = int(self.stack_free_heads)
        n_tx = self.n_heads - n_sf
        assert self.ram_alpha_cache is not None
        reads_c_scaled = reads_c * self.head_gain.float()[:n_sf].view(1, 1, n_sf, 1)
        reads_c_flat = reads_c_scaled.reshape(bsz, seq_len, n_sf * self.dm).to(self.op.weight.dtype)
        out_cache = F.linear(reads_c_flat, self.op.weight[:, : n_sf * self.dm]) * self.read_scale
        h_rms = (h * h).mean(dim=-1, keepdim=True, dtype=torch.float32).add(1e-6).sqrt().to(h.dtype)
        alpha_c = torch.tanh(self.ram_alpha_cache).to(h.dtype)
        yc = alpha_c * h_rms * out_cache.to(h.dtype)
        h_mid = h + yc
        c1_m = (h_mid * u1).sum(dim=-1, keepdim=True, dtype=torch.float32).to(h_mid.dtype)
        c2_m = (h_mid * u2).sum(dim=-1, keepdim=True, dtype=torch.float32).to(h_mid.dtype)
        h_syn_mid = h_mid - c1_m * u1 - c2_m * u2
        hn_tx = self.hn(h_syn_mid)
        wg_uses_en_full = (not self.hash_iso_wg) and (self.hash_iso_gates or self._uses_auth_sp)
        if self.wg_tx_local is not None:
            z_wg_tx = self._compute_wg_tx_logits(gate_in, seq_len, is_en_full=wg_uses_en_full)
            beta_tx_fwd = _entmax15_binary(z_wg_tx)
            if self.training:
                beta_tx_soft = torch.sigmoid(z_wg_tx)
                beta_tx_1 = beta_tx_soft + (beta_tx_fwd - beta_tx_soft).detach()
            else:
                beta_tx_1 = beta_tx_fwd
            beta_tx = beta_tx_1.expand(bsz, seq_len, n_tx)
        else:
            z_wg_tx = F.linear(hn_tx, self.wg.weight[n_sf : n_sf + 1], self.wg.bias[n_sf : n_sf + 1]).float()
            beta_tx = _entmax15_binary(z_wg_tx).expand(bsz, seq_len, n_tx)
        tr_tx_1 = _entmax15(
            F.linear(hn_tx, self.tap_r.weight[4 * n_sf : 4 * (n_sf + 1)], self.tap_r.bias[4 * n_sf : 4 * (n_sf + 1)]).float().view(bsz, seq_len, 1, 4),
            dim=-1,
        )[..., 1:]
        tr_tx = tr_tx_1.expand(bsz, seq_len, n_tx, 3)
        spp, next_pt, next_pm, next_uh, next_sh = self._compute_spp_and_ctx_state(
            sp_gate_in, tau_sp, h=h, hn_auth=hn_auth, h_auth=h_auth, tok_ids=tok_ids,
            prev_tok_id=prev_tok_id, prev_op_mass=prev_op_mass,
            x_emb=x_emb, prev_u_hist=prev_u_hist, prev_sem_hist=prev_sem_hist,
        )
        return h_mid, h_rms, yc, beta_tx, tr_tx, spp, next_pt, next_pm, next_uh, next_sh

    def _train_prep_l0_ctrl(
        self,
        x_emb: torch.Tensor,
        e_hist_0: torch.Tensor,
        k_src: torch.Tensor,
        key_hist: torch.Tensor | None,
        h_auth: torch.Tensor,
        tok_ids: torch.Tensor,
        prev_tok_0: torch.Tensor | None,
        prev_mass_0: torch.Tensor | None,
        prev_uh_0: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        bsz, seq_len, _ = x_emb.shape
        n_sf = int(self.stack_free_heads)
        n_tx = self.n_heads - n_sf
        u1, u2, e_hist_out = self._compute_e_basis(x_emb, e_hist_0)
        en_full = self.en(torch.cat((e_hist_0.to(device=x_emb.device, dtype=x_emb.dtype), x_emb), dim=1))
        en_x = en_full[:, 3 : 3 + seq_len]
        b_lags, k_lags, _, _, next_hist = self._compute_bucket_and_sp_lags(k_src, key_hist)
        lag_idx = self.write_lag_idx.view(1, 1, self.n_heads, 1).expand(bsz, seq_len, self.n_heads, 1)
        b_write = torch.gather(b_lags, dim=-1, index=lag_idx).squeeze(-1)
        if int(self.vp.out_features) == (n_sf + 1) * self.dm:
            v_g = self.vp(en_x.to(self.vp.weight.dtype)).float().view(bsz, seq_len, n_sf + 1, self.dm)
            v_in = torch.cat((v_g[:, :, :n_sf, :], v_g[:, :, n_sf : n_sf + 1, :].expand(bsz, seq_len, n_tx, self.dm)), dim=2)
        else:
            v_in = self.vp(en_x.to(self.vp.weight.dtype)).float().view(bsz, seq_len, self.n_heads, self.dm)
        k_lags_shared = k_lags.unsqueeze(2)
        k_write_c = k_lags[:, :, self.write_lag_idx[:n_sf], :]
        k_write_t = k_lags[:, :, self.write_lag_idx[n_sf:], :]
        z_wg_tx = self._compute_wg_tx_logits(en_full, seq_len, is_en_full=True)
        beta_tx_fwd = _entmax15_binary(z_wg_tx)
        if self.training:
            beta_tx_soft = torch.sigmoid(z_wg_tx)
            beta_tx_1 = beta_tx_soft + (beta_tx_fwd - beta_tx_soft).detach()
        else:
            beta_tx_1 = beta_tx_fwd
        beta_tx = beta_tx_1.expand(bsz, seq_len, n_tx)
        spp, next_pt, next_pm, next_uh, _ = self._compute_ctx_sp_with_state(
            tok_ids, h_auth, prev_tok_id=prev_tok_0, prev_op_mass=prev_mass_0,
            x_emb=x_emb, prev_u_hist=prev_uh_0,
        )
        return (
            u1, u2, e_hist_out, next_hist, b_lags, b_write, v_in,
            k_lags_shared, k_write_c, k_write_t, beta_tx, spp, next_pt, next_pm, next_uh,
        )

    def prepare_train_l0(
        self,
        x_emb: torch.Tensor,
        tok_ids: torch.Tensor,
        h_auth: torch.Tensor,
        st_ram: dict[str, torch.Tensor] | None = None,
        key_hist: torch.Tensor | None = None,
        *,
        k_src: torch.Tensor | None = None,
    ) -> tuple[Any, ...]:
        if k_src is None:
            k_src = _hash_rademacher_basis(tok_ids, self.k_src_dim, x_emb.dtype)
        bsz = int(x_emb.shape[0])
        if st_ram is not None and ("E_hist" in st_ram) and int(st_ram["E_hist"].shape[1]) == 3:
            e_hist_0 = st_ram["E_hist"]
        else:
            e_hist_0 = torch.zeros((bsz, 3, self.d), device=x_emb.device, dtype=torch.float32)
        prev_tok_0 = st_ram.get("prev_tok_id") if st_ram is not None else None
        prev_mass_0 = st_ram.get("prev_op_mass") if st_ram is not None else None
        prev_uh_0 = st_ram.get("prev_u_hist") if (st_ram is not None and self._uses_u_hist) else None
        use_tc = bool(self._train_ctrl_compiled and self.training and (self.sp_force_override is None) and ("_compute_spp" not in self.__dict__))
        prep_fn = self._train_prep_l0_fn if use_tc else self._train_prep_l0_ctrl
        return prep_fn(x_emb, e_hist_0, k_src, key_hist, h_auth, tok_ids, prev_tok_0, prev_mass_0, prev_uh_0)

    def _train_h_cache_ctrl(
        self,
        h: torch.Tensor,
        u1: torch.Tensor,
        u2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h.shape
        n_sf = int(self.stack_free_heads)
        c1 = (h * u1).sum(dim=-1, keepdim=True, dtype=torch.float32).to(h.dtype)
        c2 = (h * u2).sum(dim=-1, keepdim=True, dtype=torch.float32).to(h.dtype)
        hn = self.hn(h - c1 * u1 - c2 * u2)
        z_wg_c = F.linear(hn, self.wg.weight[:n_sf], self.wg.bias[:n_sf]).float()
        beta_c = _entmax15_binary(z_wg_c)
        tr_c = _entmax15(
            F.linear(hn, self.tap_r.weight[: 4 * n_sf], self.tap_r.bias[: 4 * n_sf]).float().view(bsz, seq_len, n_sf, 4),
            dim=-1,
        )[..., 1:]
        return beta_c, tr_c

    def _train_h_tx_ctrl(
        self,
        h: torch.Tensor,
        u1: torch.Tensor,
        u2: torch.Tensor,
        reads_c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h.shape
        n_sf = int(self.stack_free_heads)
        n_tx = self.n_heads - n_sf
        assert self.ram_alpha_cache is not None
        reads_c_scaled = reads_c * self.head_gain.float()[:n_sf].view(1, 1, n_sf, 1)
        reads_c_flat = reads_c_scaled.reshape(bsz, seq_len, n_sf * self.dm).to(self.op.weight.dtype)
        out_cache = F.linear(reads_c_flat, self.op.weight[:, : n_sf * self.dm]) * self.read_scale
        h_rms = (h * h).mean(dim=-1, keepdim=True, dtype=torch.float32).add(1e-6).sqrt().to(h.dtype)
        alpha_c = torch.tanh(self.ram_alpha_cache).to(h.dtype)
        yc = alpha_c * h_rms * out_cache.to(h.dtype)
        h_mid = h + yc
        c1_m = (h_mid * u1).sum(dim=-1, keepdim=True, dtype=torch.float32).to(h_mid.dtype)
        c2_m = (h_mid * u2).sum(dim=-1, keepdim=True, dtype=torch.float32).to(h_mid.dtype)
        hn_tx = self.hn(h_mid - c1_m * u1 - c2_m * u2)
        tr_tx_1 = _entmax15(
            F.linear(hn_tx, self.tap_r.weight[4 * n_sf : 4 * (n_sf + 1)], self.tap_r.bias[4 * n_sf : 4 * (n_sf + 1)]).float().view(bsz, seq_len, 1, 4),
            dim=-1,
        )[..., 1:]
        tr_tx = tr_tx_1.expand(bsz, seq_len, n_tx, 3)
        return h_mid, h_rms, yc, tr_tx

    def _train_post_tx_out(
        self,
        h_mid: torch.Tensor,
        h_rms: torch.Tensor,
        yc: torch.Tensor,
        reads_tx: torch.Tensor,
        tr_eff_tx: torch.Tensor,
    ) -> torch.Tensor:
        return self._decode_post_tx_out(h_mid, h_rms, yc, reads_tx, tr_eff_tx)

    def forward(
        self,
        h: torch.Tensor,
        x_emb: torch.Tensor,
        *,
        k_src: torch.Tensor | None = None,
        key_hist: torch.Tensor | None = None,
        state: dict[str, torch.Tensor] | None = None,
        wipe_ram: bool = False,
        temp: float = 0.5,
        sp_temp: float | None = None,
        trace: bool = False,
        cone_prog: float | None = None,
        force_dense_scan: bool = False,
        h_auth: torch.Tensor | None = None,
        h_ctx_key: torch.Tensor | None = None,
        tok_ids: torch.Tensor | None = None,
        fast_decode: bool = False,
        inplace_state: bool = False,
        prepared_l0: tuple[Any, ...] | None = None,
        prepared_train_l0: tuple[Any, ...] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        del cone_prog
        tau_sp = float(temp if sp_temp is None else sp_temp)
        bsz, seq_len, _ = h.shape
        dev = h.device
        if k_src is None:
            k_src = x_emb[..., : self.k_src_dim]
        if self.hash_ctx_keys:
            k_src = self._apply_ctx_keys(k_src, h_ctx_key if h_ctx_key is not None else h)
        if wipe_ram or state is None or "M0_c" not in state:
            st0 = self.init_state(bsz, dev, dtype=torch.float32)
        else:
            st0 = state
        e_hist_0 = st0["E_hist"] if ("E_hist" in st0 and st0["E_hist"].shape[1] == 3) else torch.zeros((bsz, 3, self.d), device=dev, dtype=torch.float32)
        prev_tok_0 = st0.get("prev_tok_id") if (self.use_savepoint and self._uses_auth_sp) else None
        prev_mass_0 = st0.get("prev_op_mass") if (self.use_savepoint and self._uses_auth_sp) else None
        prev_uh_0 = st0.get("prev_u_hist") if (self.use_savepoint and self._uses_u_hist) else None
        prev_sh_0 = st0.get("prev_sem_hist") if (self.use_savepoint and self.hash_semantic_ctrl) else None
        n_sf = int(self.stack_free_heads) if (0 < int(self.stack_free_heads) < self.n_heads) else 0
        tied_tx = bool(self.hash_tied_tx and n_sf > 0)
        if (
            self.hash_residual_tx
            and tied_tx
            and self.ram_alpha_cache is not None
            and self.hash_matrix_delta
            and fast_decode
            and (not trace)
            and (not wipe_ram)
            and seq_len == 1
            and (not self.training)
        ):
            d0_0, d1_0, d2_0 = st0["d0"], st0["d1"], st0["d2"]
            m0_c, m1_s0, m1_c = st0["M0_c"], st0["M1_s0"], st0["M1_c"]
            m2_s1, m2_s0, m2_c = st0["M2_s1"], st0["M2_s0"], st0["M2_c"]
            dep_c0 = self._dep_c0.expand(bsz, 3)
            scan_mode_d = "off" if force_dense_scan else self.triton_scan
            use_lazy_dec = bool(inplace_state and ("lazy_seg_tree" in st0) and (_FUSED_DELTA_HASH_DECODE_STEP1_LAZY is not None))
            if prepared_l0 is not None and use_lazy_dec:
                assert _FUSED_DELTA_HASH_DECODE_STEP1_LAZY is not None
                (
                    u1, u2, e_hist_out, next_hist, b_lags, b_write, v_in,
                    k_lags_c, k_write_c, k_lags_t, k_write_t, beta_tx, spp, next_pt, next_pm, next_uh, hist_updated,
                ) = prepared_l0
                l_seg = st0["lazy_seg_tree"]
                l_sync = st0["lazy_last_sync"]
                l_step = st0["lazy_step_t"]
                beta_c, tr_c = self._decode_h_cache_ctrl_fn(h, u1, u2)
                reads_c, _, _, _, _, _, _, _ = _FUSED_DELTA_HASH_DECODE_STEP1_LAZY(
                    b_lags[:, :, :n_sf], b_write[:, :, :n_sf], k_lags_c, k_write_c,
                    v_in[:, :, :n_sf], beta_c, tr_c, None, dep_c0,
                    m0_c[:, :n_sf], m1_s0[:, :n_sf], m1_c[:, :n_sf],
                    m2_s1[:, :n_sf], m2_s0[:, :n_sf], m2_c[:, :n_sf],
                    l_seg, l_sync[:, :n_sf], l_step,
                    use_sp=False, stack_free_heads=0, triton_scan=scan_mode_d,
                    advance_step=False, cache_only=True,
                )
                h_mid, h_rms, yc, tr_tx = self._decode_h_tx_ctrl_fn(h, u1, u2, reads_c)
                can_inplace_dep = bool(
                    self.use_savepoint
                    and (spp is not None)
                    and ((self.n_heads - n_sf) == 1)
                    and d0_0.is_contiguous()
                    and d1_0.is_contiguous()
                    and d2_0.is_contiguous()
                    and int(d0_0.numel()) == bsz
                    and int(d1_0.numel()) == bsz
                    and int(d2_0.numel()) == bsz
                )
                if can_inplace_dep:
                    reads_tx, _, _, _, _, _, _, _ = _FUSED_DELTA_HASH_DECODE_STEP1_LAZY(
                        b_lags[:, :, n_sf:], b_write[:, :, n_sf:], k_lags_t, k_write_t,
                        v_in[:, :, n_sf:], beta_tx, tr_tx, spp, dep_c0,
                        m0_c[:, n_sf:], m1_s0[:, n_sf:], m1_c[:, n_sf:],
                        m2_s1[:, n_sf:], m2_s0[:, n_sf:], m2_c[:, n_sf:],
                        l_seg, l_sync[:, n_sf:], l_step,
                        use_sp=self.use_savepoint, stack_free_heads=0, triton_scan=scan_mode_d,
                        advance_step=True, dep_inplace_tensors=(d0_0, d1_0, d2_0),
                    )
                    d0_out, d1_out, d2_out = d0_0, d1_0, d2_0
                else:
                    dep_in = torch.cat((d0_0.view(bsz, 1), d1_0.view(bsz, 1), d2_0.view(bsz, 1)), dim=-1)
                    reads_tx, dep_out, _, _, _, _, _, _ = _FUSED_DELTA_HASH_DECODE_STEP1_LAZY(
                        b_lags[:, :, n_sf:], b_write[:, :, n_sf:], k_lags_t, k_write_t,
                        v_in[:, :, n_sf:], beta_tx, tr_tx, spp, dep_in,
                        m0_c[:, n_sf:], m1_s0[:, n_sf:], m1_c[:, n_sf:],
                        m2_s1[:, n_sf:], m2_s0[:, n_sf:], m2_c[:, n_sf:],
                        l_seg, l_sync[:, n_sf:], l_step,
                        use_sp=self.use_savepoint, stack_free_heads=0, triton_scan=scan_mode_d, advance_step=True,
                    )
                    d0_out = dep_out[:, 0].view(bsz, 1, 1, 1, 1)
                    d1_out = dep_out[:, 1].view(bsz, 1, 1, 1, 1)
                    d2_out = dep_out[:, 2].view(bsz, 1, 1, 1, 1)
                y = self._decode_post_tx_fn(h_mid, h_rms, yc, reads_tx, tr_tx)
                out_s_fast = {
                    "d0": d0_out, "d1": d1_out, "d2": d2_out,
                    "M0_c": m0_c, "M1_s0": m1_s0, "M1_c": m1_c,
                    "M2_s1": m2_s1, "M2_s0": m2_s0, "M2_c": m2_c,
                    "E_hist": (st0["E_hist"] if hist_updated else e_hist_out),
                    "lazy_seg_tree": l_seg, "lazy_last_sync": l_sync, "lazy_step_t": l_step,
                }
                if next_pt is not None and next_pm is not None:
                    out_s_fast["prev_tok_id"] = st0["prev_tok_id"] if (hist_updated and "prev_tok_id" in st0) else next_pt
                    out_s_fast["prev_op_mass"] = st0["prev_op_mass"] if (hist_updated and "prev_op_mass" in st0) else next_pm
                if next_uh is not None:
                    out_s_fast["prev_u_hist"] = st0["prev_u_hist"] if (hist_updated and "prev_u_hist" in st0) else next_uh
                kh_ret = key_hist if (hist_updated and key_hist is not None) else next_hist
                return y, out_s_fast, {"next_key_hist": kh_ret, "reader_steps": int(bsz)}
            (
                u1, u2, e_hist_out, hn_auth, gate_in, sp_gate_in, next_hist,
                b_lags, b_write, v_in, beta_c, tr_c, k_lags_c, k_write_c, k_lags_t, k_write_t,
            ) = self._decode_pre_cache_fn(h, x_emb, e_hist_0, k_src, key_hist, h_auth)
            if use_lazy_dec:
                assert _FUSED_DELTA_HASH_DECODE_STEP1_LAZY is not None
                l_seg = st0["lazy_seg_tree"]
                l_sync = st0["lazy_last_sync"]
                l_step = st0["lazy_step_t"]
                reads_c, _, _, _, _, _, _, _ = _FUSED_DELTA_HASH_DECODE_STEP1_LAZY(
                    b_lags[:, :, :n_sf], b_write[:, :, :n_sf], k_lags_c, k_write_c,
                    v_in[:, :, :n_sf], beta_c, tr_c, None, dep_c0,
                    m0_c[:, :n_sf], m1_s0[:, :n_sf], m1_c[:, :n_sf],
                    m2_s1[:, :n_sf], m2_s0[:, :n_sf], m2_c[:, :n_sf],
                    l_seg, l_sync[:, :n_sf], l_step,
                    use_sp=False, stack_free_heads=0, triton_scan=scan_mode_d,
                    advance_step=False, cache_only=True,
                )
                h_mid, h_rms, yc, beta_tx, tr_tx, spp, next_pt, next_pm, next_uh, next_sh = self._decode_mid_tx_fn(
                    h, u1, u2, hn_auth, reads_c, gate_in, sp_gate_in, tau_sp, h_auth, tok_ids, prev_tok_0, prev_mass_0, x_emb, prev_uh_0, prev_sh_0,
                )
                can_inplace_dep = bool(
                    self.use_savepoint
                    and (spp is not None)
                    and ((self.n_heads - n_sf) == 1)
                    and d0_0.is_contiguous()
                    and d1_0.is_contiguous()
                    and d2_0.is_contiguous()
                    and int(d0_0.numel()) == bsz
                    and int(d1_0.numel()) == bsz
                    and int(d2_0.numel()) == bsz
                )
                if can_inplace_dep:
                    reads_tx, _, _, _, _, _, _, _ = _FUSED_DELTA_HASH_DECODE_STEP1_LAZY(
                        b_lags[:, :, n_sf:], b_write[:, :, n_sf:], k_lags_t, k_write_t,
                        v_in[:, :, n_sf:], beta_tx, tr_tx, spp, dep_c0,
                        m0_c[:, n_sf:], m1_s0[:, n_sf:], m1_c[:, n_sf:],
                        m2_s1[:, n_sf:], m2_s0[:, n_sf:], m2_c[:, n_sf:],
                        l_seg, l_sync[:, n_sf:], l_step,
                        use_sp=self.use_savepoint, stack_free_heads=0, triton_scan=scan_mode_d,
                        advance_step=True, dep_inplace_tensors=(d0_0, d1_0, d2_0),
                    )
                    d0_out, d1_out, d2_out = d0_0, d1_0, d2_0
                else:
                    dep_in = torch.cat((d0_0.view(bsz, 1), d1_0.view(bsz, 1), d2_0.view(bsz, 1)), dim=-1)
                    reads_tx, dep_out, _, _, _, _, _, _ = _FUSED_DELTA_HASH_DECODE_STEP1_LAZY(
                        b_lags[:, :, n_sf:], b_write[:, :, n_sf:], k_lags_t, k_write_t,
                        v_in[:, :, n_sf:], beta_tx, tr_tx, spp, dep_in,
                        m0_c[:, n_sf:], m1_s0[:, n_sf:], m1_c[:, n_sf:],
                        m2_s1[:, n_sf:], m2_s0[:, n_sf:], m2_c[:, n_sf:],
                        l_seg, l_sync[:, n_sf:], l_step,
                        use_sp=self.use_savepoint, stack_free_heads=0, triton_scan=scan_mode_d, advance_step=True,
                    )
                    d0_out = dep_out[:, 0].view(bsz, 1, 1, 1, 1)
                    d1_out = dep_out[:, 1].view(bsz, 1, 1, 1, 1)
                    d2_out = dep_out[:, 2].view(bsz, 1, 1, 1, 1)
                y = self._decode_post_tx_fn(h_mid, h_rms, yc, reads_tx, tr_tx)
                out_s_fast = {
                    "d0": d0_out, "d1": d1_out, "d2": d2_out,
                    "M0_c": m0_c, "M1_s0": m1_s0, "M1_c": m1_c,
                    "M2_s1": m2_s1, "M2_s0": m2_s0, "M2_c": m2_c,
                    "E_hist": e_hist_out,
                    "lazy_seg_tree": l_seg, "lazy_last_sync": l_sync, "lazy_step_t": l_step,
                }
                if next_pt is not None and next_pm is not None:
                    out_s_fast["prev_tok_id"] = next_pt
                    out_s_fast["prev_op_mass"] = next_pm
                if next_uh is not None:
                    out_s_fast["prev_u_hist"] = next_uh
                if next_sh is not None:
                    out_s_fast["prev_sem_hist"] = next_sh
                return y, out_s_fast, {"next_key_hist": next_hist, "reader_steps": int(bsz)}
            assert _FUSED_DELTA_HASH_DECODE_STEP1 is not None
            reads_c, _, m0_cc, m1_s0_c, m1_cc, m2_s1_c, m2_s0_c, m2_cc = _FUSED_DELTA_HASH_DECODE_STEP1(
                b_lags[:, :, :n_sf], b_write[:, :, :n_sf], k_lags_c, k_write_c,
                v_in[:, :, :n_sf], beta_c, tr_c, None, dep_c0,
                m0_c[:, :n_sf], m1_s0[:, :n_sf], m1_c[:, :n_sf],
                m2_s1[:, :n_sf], m2_s0[:, :n_sf], m2_c[:, :n_sf],
                use_sp=False, stack_free_heads=0, triton_scan=scan_mode_d, inplace=inplace_state,
            )
            h_mid, h_rms, yc, beta_tx, tr_tx, spp, next_pt, next_pm, next_uh, next_sh = self._decode_mid_tx_fn(
                h, u1, u2, hn_auth, reads_c, gate_in, sp_gate_in, tau_sp, h_auth, tok_ids, prev_tok_0, prev_mass_0, x_emb, prev_uh_0, prev_sh_0,
            )
            dep_in = torch.cat((d0_0.view(bsz, 1), d1_0.view(bsz, 1), d2_0.view(bsz, 1)), dim=-1)
            reads_tx, dep_out, m0_ct, m1_s0_t, m1_ct, m2_s1_t, m2_s0_t, m2_ct = _FUSED_DELTA_HASH_DECODE_STEP1(
                b_lags[:, :, n_sf:], b_write[:, :, n_sf:], k_lags_t, k_write_t,
                v_in[:, :, n_sf:], beta_tx, tr_tx, spp, dep_in,
                m0_c[:, n_sf:], m1_s0[:, n_sf:], m1_c[:, n_sf:],
                m2_s1[:, n_sf:], m2_s0[:, n_sf:], m2_c[:, n_sf:],
                use_sp=self.use_savepoint, stack_free_heads=0, triton_scan=scan_mode_d, inplace=inplace_state,
            )
            y = self._decode_post_tx_fn(h_mid, h_rms, yc, reads_tx, tr_tx)
            d0_out = dep_out[:, 0].view(bsz, 1, 1, 1, 1)
            d1_out = dep_out[:, 1].view(bsz, 1, 1, 1, 1)
            d2_out = dep_out[:, 2].view(bsz, 1, 1, 1, 1)
            if inplace_state:
                out_s_fast = {
                    "d0": d0_out, "d1": d1_out, "d2": d2_out,
                    "M0_c": m0_c, "M1_s0": m1_s0, "M1_c": m1_c,
                    "M2_s1": m2_s1, "M2_s0": m2_s0, "M2_c": m2_c,
                    "E_hist": e_hist_out,
                }
            else:
                out_s_fast = {
                    "d0": d0_out, "d1": d1_out, "d2": d2_out,
                    "M0_c": torch.cat((m0_cc, m0_ct), dim=1),
                    "M1_s0": torch.cat((m1_s0_c, m1_s0_t), dim=1),
                    "M1_c": torch.cat((m1_cc, m1_ct), dim=1),
                    "M2_s1": torch.cat((m2_s1_c, m2_s1_t), dim=1),
                    "M2_s0": torch.cat((m2_s0_c, m2_s0_t), dim=1),
                    "M2_c": torch.cat((m2_cc, m2_ct), dim=1),
                    "E_hist": e_hist_out,
                }
            if next_pt is not None and next_pm is not None:
                out_s_fast["prev_tok_id"] = next_pt
                out_s_fast["prev_op_mass"] = next_pm
            if next_uh is not None:
                out_s_fast["prev_u_hist"] = next_uh
            if next_sh is not None:
                out_s_fast["prev_sem_hist"] = next_sh
            return y, out_s_fast, {"next_key_hist": next_hist, "reader_steps": int(bsz)}
        if (
            self.hash_residual_tx
            and tied_tx
            and self.ram_alpha_cache is not None
            and self.hash_matrix_delta
            and (not trace)
            and (not wipe_ram)
            and (seq_len > 1 or self.training)
        ):
            use_tc = bool(self._train_ctrl_compiled and self.training and (self.sp_force_override is None) and ("_compute_spp" not in self.__dict__))
            post_fn = self._train_post_tx_fn if use_tc else self._train_post_tx_out
            d0_0, d1_0, d2_0 = st0["d0"], st0["d1"], st0["d2"]
            m0_c, m1_s0, m1_c = st0["M0_c"], st0["M1_s0"], st0["M1_c"]
            m2_s1, m2_s0, m2_c = st0["M2_s1"], st0["M2_s0"], st0["M2_c"]
            if (not fast_decode) and (state is not None) and ("M0_c" in state):
                m0_c, m1_s0, m1_c, m2_s1, m2_s0, m2_c = _hash_kolmo_sync_external_v_mutation(
                    st0, d0_0, d1_0, d2_0, m0_c, m1_s0, m1_c, m2_s1, m2_s0, m2_c, n_sf,
                )
            dep_c0 = torch.zeros((bsz, 3), device=dev, dtype=torch.float32)
            dep_c0[:, 0] = 1.0
            scan_mode_m = "off" if force_dense_scan else self.triton_scan
            assert _FUSED_DELTA_HASH_SCAN is not None
            if prepared_train_l0 is not None:
                (
                    u1, u2, e_hist_out, next_hist, b_lags, b_write, v_in,
                    k_lags_shared, k_write_c, k_write_t, beta_tx, spp, next_pt, next_pm, next_uh,
                ) = prepared_train_l0
                next_sh: torch.Tensor | None = None
                h_cache_fn = self._train_h_cache_ctrl_fn if use_tc else self._train_h_cache_ctrl
                h_tx_fn = self._train_h_tx_ctrl_fn if use_tc else self._train_h_tx_ctrl
                beta_c, tr_c = h_cache_fn(h, u1, u2)
                reads_c, _, m0_cc, m1_s0_c, m1_cc, m2_s1_c, m2_s0_c, m2_cc = _FUSED_DELTA_HASH_SCAN(
                    b_lags[:, :, :n_sf].contiguous(), b_write[:, :, :n_sf].contiguous(),
                    k_lags_shared.contiguous(), k_write_c.contiguous(),
                    v_in[:, :, :n_sf].contiguous(), beta_c.contiguous(), tr_c.contiguous(), None,
                    dep_c0,
                    m0_c[:, :n_sf].contiguous(), m1_s0[:, :n_sf].contiguous(), m1_c[:, :n_sf].contiguous(),
                    m2_s1[:, :n_sf].contiguous(), m2_s0[:, :n_sf].contiguous(), m2_c[:, :n_sf].contiguous(),
                    use_sp=False, triton_scan=scan_mode_m, stack_free_heads=0,
                )
                h_mid, h_rms, yc, tr_tx = h_tx_fn(h, u1, u2, reads_c)
            else:
                pre_fn = self._train_pre_cache_fn if use_tc else self._train_pre_cache_ctrl
                mid_fn = self._train_mid_tx_fn if use_tc else self._train_mid_tx_ctrl
                (
                    u1, u2, e_hist_out, hn_auth, gate_in, sp_gate_in, next_hist,
                    b_lags, b_write, v_in, beta_c, tr_c, k_lags_shared, k_write_c, k_write_t,
                ) = pre_fn(h, x_emb, e_hist_0, k_src, key_hist, h_auth)
                reads_c, _, m0_cc, m1_s0_c, m1_cc, m2_s1_c, m2_s0_c, m2_cc = _FUSED_DELTA_HASH_SCAN(
                    b_lags[:, :, :n_sf].contiguous(), b_write[:, :, :n_sf].contiguous(),
                    k_lags_shared.contiguous(), k_write_c.contiguous(),
                    v_in[:, :, :n_sf].contiguous(), beta_c.contiguous(), tr_c.contiguous(), None,
                    dep_c0,
                    m0_c[:, :n_sf].contiguous(), m1_s0[:, :n_sf].contiguous(), m1_c[:, :n_sf].contiguous(),
                    m2_s1[:, :n_sf].contiguous(), m2_s0[:, :n_sf].contiguous(), m2_c[:, :n_sf].contiguous(),
                    use_sp=False, triton_scan=scan_mode_m, stack_free_heads=0,
                )
                h_mid, h_rms, yc, beta_tx, tr_tx, spp, next_pt, next_pm, next_uh, next_sh = mid_fn(
                    h, u1, u2, hn_auth, reads_c, gate_in, sp_gate_in, tau_sp, h_auth, tok_ids, prev_tok_0, prev_mass_0, x_emb, prev_uh_0, prev_sh_0,
                )
            dep_in = torch.cat((d0_0.view(bsz, 1), d1_0.view(bsz, 1), d2_0.view(bsz, 1)), dim=-1)
            reads_tx, dep_out, m0_ct, m1_s0_t, m1_ct, m2_s1_t, m2_s0_t, m2_ct = _FUSED_DELTA_HASH_SCAN(
                b_lags[:, :, n_sf:].contiguous(), b_write[:, :, n_sf:].contiguous(),
                k_lags_shared.contiguous(), k_write_t.contiguous(),
                v_in[:, :, n_sf:].contiguous(), beta_tx.contiguous(), tr_tx.contiguous(), spp,
                dep_in,
                m0_c[:, n_sf:].contiguous(), m1_s0[:, n_sf:].contiguous(), m1_c[:, n_sf:].contiguous(),
                m2_s1[:, n_sf:].contiguous(), m2_s0[:, n_sf:].contiguous(), m2_c[:, n_sf:].contiguous(),
                use_sp=self.use_savepoint, triton_scan=scan_mode_m, stack_free_heads=0,
            )
            y = post_fn(h_mid, h_rms, yc, reads_tx, tr_tx)
            d0_out = dep_out[:, 0].view(bsz, 1, 1, 1, 1)
            d1_out = dep_out[:, 1].view(bsz, 1, 1, 1, 1)
            d2_out = dep_out[:, 2].view(bsz, 1, 1, 1, 1)
            out_s_t = {
                "d0": d0_out, "d1": d1_out, "d2": d2_out,
                "M0_c": torch.cat((m0_cc, m0_ct), dim=1),
                "M1_s0": torch.cat((m1_s0_c, m1_s0_t), dim=1),
                "M1_c": torch.cat((m1_cc, m1_ct), dim=1),
                "M2_s1": torch.cat((m2_s1_c, m2_s1_t), dim=1),
                "M2_s0": torch.cat((m2_s0_c, m2_s0_t), dim=1),
                "M2_c": torch.cat((m2_cc, m2_ct), dim=1),
                "E_hist": e_hist_out,
            }
            if next_pt is not None and next_pm is not None:
                out_s_t["prev_tok_id"] = next_pt
                out_s_t["prev_op_mass"] = next_pm
            if next_uh is not None:
                out_s_t["prev_u_hist"] = next_uh
            if next_sh is not None:
                out_s_t["prev_sem_hist"] = next_sh
            if not self.training:
                self._populate_state_views_inplace(out_s_t, bsz)
            return y, out_s_t, {"next_key_hist": next_hist, "reader_steps": int(bsz * seq_len)}
        need_sp_cat = (not self.hash_iso_gates) and (not self._uses_auth_sp)
        h_syn, en_x, sp_in, e_hist_out, u1, u2 = self._project_h_syn_with_basis(h, x_emb, e_hist_0, need_sp_cat=need_sp_cat)
        hn = self.hn(h_syn)
        hn_auth = self.hn(h_auth) if h_auth is not None else hn
        b_lags, k_lags, k_sp_t, k_sp_lags, next_hist = self._compute_bucket_and_sp_lags(k_src, key_hist)
        wg_uses_en_full = (not self.hash_iso_wg) and (not need_sp_cat)
        gate_in = self._compute_iso_gate_in(k_sp_t, k_sp_lags) if self.hash_iso_wg else sp_in
        sp_gate_in = (
            self._compute_iso_sp_in(k_sp_t, k_sp_lags)
            if (self.hash_iso_gates and self.hash_sp_linear)
            else (self._compute_iso_gate_in(k_sp_t, k_sp_lags) if self.hash_iso_gates else sp_in)
        )
        lag_idx = self.write_lag_idx.view(1, 1, self.n_heads, 1).expand(bsz, seq_len, self.n_heads, 1)
        b_write = torch.gather(b_lags, dim=-1, index=lag_idx).squeeze(-1)
        if self.hash_residual_tx and tied_tx and self.ram_alpha_cache is not None:
            n_tx = self.n_heads - n_sf
            if int(self.vp.out_features) == (n_sf + 1) * self.dm:
                v_g = self.vp(en_x.to(self.vp.weight.dtype)).float().view(bsz, seq_len, n_sf + 1, self.dm)
                v_in = torch.cat((v_g[:, :, :n_sf, :], v_g[:, :, n_sf : n_sf + 1, :].expand(bsz, seq_len, n_tx, self.dm)), dim=2)
            else:
                v_in = self.vp(en_x.to(self.vp.weight.dtype)).float().view(bsz, seq_len, self.n_heads, self.dm)
            d0_0, d1_0, d2_0 = st0["d0"], st0["d1"], st0["d2"]
            m0_c, m1_s0, m1_c = st0["M0_c"], st0["M1_s0"], st0["M1_c"]
            m2_s1, m2_s0, m2_c = st0["M2_s1"], st0["M2_s0"], st0["M2_c"]
            if (not fast_decode) and (state is not None) and (not wipe_ram) and ("M0_c" in state):
                m0_c, m1_s0, m1_c, m2_s1, m2_s0, m2_c = _hash_kolmo_sync_external_v_mutation(
                    st0, d0_0, d1_0, d2_0, m0_c, m1_s0, m1_c, m2_s1, m2_s0, m2_c, n_sf,
                )

            if wipe_ram:
                beta_c = torch.zeros((bsz, seq_len, n_sf), device=dev, dtype=torch.float32)
            else:
                z_wg_c = F.linear(hn, self.wg.weight[:n_sf], self.wg.bias[:n_sf]).float()
                beta_c = _entmax15_binary(z_wg_c)
            tr_c = _entmax15(
                F.linear(hn, self.tap_r.weight[: 4 * n_sf], self.tap_r.bias[: 4 * n_sf]).float().view(bsz, seq_len, n_sf, 4),
                dim=-1,
            )[..., 1:]
            k_tag_c: torch.Tensor | None = None
            if self.hash_matrix_delta:
                k_lags_c = k_lags.unsqueeze(2).expand(bsz, seq_len, n_sf, 3, self.d_key)
                k_write_c = k_lags[:, :, self.write_lag_idx[:n_sf], :]
                tr_eff_c = tr_c
                tag_hit_c = torch.ones_like(tr_c)
                dep_c0 = torch.zeros((bsz, 3), device=dev, dtype=torch.float32)
                dep_c0[:, 0] = 1.0
                scan_mode_c = "off" if force_dense_scan else self.triton_scan
                if seq_len == 1 and (not self.training):
                    assert _FUSED_DELTA_HASH_DECODE_STEP1 is not None
                    reads_c, _, m0_cc, m1_s0_c, m1_cc, m2_s1_c, m2_s0_c, m2_cc = _FUSED_DELTA_HASH_DECODE_STEP1(
                        b_lags[:, :, :n_sf], b_write[:, :, :n_sf], k_lags_c, k_write_c,
                        v_in[:, :, :n_sf], beta_c, tr_eff_c, None, dep_c0,
                        m0_c[:, :n_sf], m1_s0[:, :n_sf], m1_c[:, :n_sf],
                        m2_s1[:, :n_sf], m2_s0[:, :n_sf], m2_c[:, :n_sf],
                        use_sp=False, stack_free_heads=0, triton_scan=scan_mode_c,
                    )
                else:
                    assert _FUSED_DELTA_HASH_SCAN is not None
                    reads_c, _, m0_cc, m1_s0_c, m1_cc, m2_s1_c, m2_s0_c, m2_cc = _FUSED_DELTA_HASH_SCAN(
                        b_lags[:, :, :n_sf].contiguous(), b_write[:, :, :n_sf].contiguous(),
                        k_lags_c.contiguous(), k_write_c.contiguous(),
                        v_in[:, :, :n_sf].contiguous(), beta_c.contiguous(), tr_eff_c.contiguous(), None,
                        dep_c0,
                        m0_c[:, :n_sf].contiguous(), m1_s0[:, :n_sf].contiguous(), m1_c[:, :n_sf].contiguous(),
                        m2_s1[:, :n_sf].contiguous(), m2_s0[:, :n_sf].contiguous(), m2_c[:, :n_sf].contiguous(),
                        use_sp=False, triton_scan=scan_mode_c, stack_free_heads=0,
                    )
            else:
                k_tag_0 = st0["K_tag"] if "K_tag" in st0 else torch.zeros((bsz, self.n_heads, self.n_buckets, self.d_key), device=dev, dtype=torch.float32)
                if seq_len == 1 and (not self.training) and _FUSED_HASH_DECODE_STEP1 is not None:
                    dep_c0 = torch.zeros((bsz, 3), device=dev, dtype=torch.float32)
                    dep_c0[:, 0] = 1.0
                    scan_mode_c = "off" if force_dense_scan else self.triton_scan
                    reads_c, tr_eff_c, tag_hit_c, _, m0_cc, m1_s0_c, m1_cc, m2_s1_c, m2_s0_c, m2_cc, k_tag_c = _FUSED_HASH_DECODE_STEP1(
                        k_lags[:, 0], b_lags[:, 0, :n_sf], b_write[:, 0, :n_sf],
                        v_in[:, 0, :n_sf], beta_c[:, 0], tr_c[:, 0], None, self.write_lag_idx[:n_sf],
                        dep_c0,
                        m0_c[:, :n_sf], m1_s0[:, :n_sf], m1_c[:, :n_sf],
                        m2_s1[:, :n_sf], m2_s0[:, :n_sf], m2_c[:, :n_sf],
                        k_tag_0[:, :n_sf],
                        use_sp=False, stack_free_heads=0, triton_scan=scan_mode_c,
                    )
                else:
                    tag_hit_c, k_tag_c = self._compute_tag_hits(
                        k_lags, b_lags[:, :, :n_sf], b_write[:, :, :n_sf], beta_c, k_tag_0[:, :n_sf], self.write_lag_idx[:n_sf],
                    )
                    tr_eff_c = tr_c * tag_hit_c
                    if seq_len == 1 and (not self.training):
                        bt0_c = b_lags[:, 0, :n_sf]
                        bwt0_c = b_write[:, 0, :n_sf]
                        vt0_c = v_in[:, 0, :n_sf]
                        betat0_c = beta_c[:, 0]
                        trt0_c = tr_eff_c[:, 0]
                        m0_cc = m0_c[:, :n_sf]
                        m1_s0_c = m1_s0[:, :n_sf]
                        m1_cc = m1_c[:, :n_sf]
                        m2_s1_c = m2_s1[:, :n_sf]
                        m2_s0_c = m2_s0[:, :n_sf]
                        m2_cc = m2_c[:, :n_sf]
                        v_exp0_c = m0_cc + m1_cc + m2_cc
                        gath0_c = torch.gather(v_exp0_c, dim=2, index=bt0_c.unsqueeze(-1).expand(bsz, n_sf, 3, self.dm))
                        reads_c = (trt0_c.unsqueeze(-1) * gath0_c).sum(dim=2).unsqueeze(1)
                        w_slot_c = torch.zeros((bsz, n_sf, self.n_buckets), device=dev, dtype=torch.float32)
                        w_slot_c = w_slot_c.scatter(2, bwt0_c.unsqueeze(-1), betat0_c.unsqueeze(-1))
                        keep_c = (1.0 - w_slot_c).unsqueeze(-1)
                        wu_c = w_slot_c.unsqueeze(-1)
                        m0_cc = keep_c * m0_cc + wu_c * vt0_c.unsqueeze(2)
                        m1_cc = keep_c * m1_cc
                        m2_cc = keep_c * m2_cc
                    else:
                        dep_c0 = torch.zeros((bsz, 3), device=dev, dtype=torch.float32)
                        dep_c0[:, 0] = 1.0
                        scan_mode = "off" if force_dense_scan else self.triton_scan
                        assert _FUSED_HASH_KOLMO_SCAN is not None
                        reads_c, _, m0_cc, m1_s0_c, m1_cc, m2_s1_c, m2_s0_c, m2_cc = _FUSED_HASH_KOLMO_SCAN(
                            b_lags[:, :, :n_sf].contiguous(), b_write[:, :, :n_sf].contiguous(),
                            v_in[:, :, :n_sf].contiguous(), beta_c.contiguous(), tr_eff_c.contiguous(), None,
                            dep_c0,
                            m0_c[:, :n_sf].contiguous(), m1_s0[:, :n_sf].contiguous(), m1_c[:, :n_sf].contiguous(),
                            m2_s1[:, :n_sf].contiguous(), m2_s0[:, :n_sf].contiguous(), m2_c[:, :n_sf].contiguous(),
                            use_sp=False, triton_scan=scan_mode, stack_free_heads=0,
                        )
            if wipe_ram:
                reads_c = torch.zeros_like(reads_c)
            reads_c_scaled = reads_c * self.head_gain.float()[:n_sf].view(1, 1, n_sf, 1)
            reads_c_flat = reads_c_scaled.reshape(bsz, seq_len, n_sf * self.dm).to(self.op.weight.dtype)
            out_cache = F.linear(reads_c_flat, self.op.weight[:, : n_sf * self.dm]) * self.read_scale
            h_rms = (h * h).mean(dim=-1, keepdim=True, dtype=torch.float32).add(1e-6).sqrt().to(h.dtype)
            alpha_c = torch.tanh(self.ram_alpha_cache).to(h.dtype)
            yc = alpha_c * h_rms * out_cache.to(h.dtype)
            h_mid = h + yc

            c1_m = (h_mid * u1).sum(dim=-1, keepdim=True, dtype=torch.float32).to(h_mid.dtype)
            c2_m = (h_mid * u2).sum(dim=-1, keepdim=True, dtype=torch.float32).to(h_mid.dtype)
            h_syn_mid = h_mid - c1_m * u1 - c2_m * u2
            hn_tx = self.hn(h_syn_mid)
            if wipe_ram:
                beta_tx = torch.zeros((bsz, seq_len, n_tx), device=dev, dtype=torch.float32)
            elif self.wg_tx_local is not None:
                z_wg_tx = self._compute_wg_tx_logits(gate_in, seq_len, is_en_full=wg_uses_en_full)
                beta_tx_fwd = _entmax15_binary(z_wg_tx)
                if self.training:
                    beta_tx_soft = torch.sigmoid(z_wg_tx)
                    beta_tx_1 = beta_tx_soft + (beta_tx_fwd - beta_tx_soft).detach()
                else:
                    beta_tx_1 = beta_tx_fwd
                beta_tx = beta_tx_1.expand(bsz, seq_len, n_tx)
            else:
                z_wg_tx = F.linear(hn_tx, self.wg.weight[n_sf : n_sf + 1], self.wg.bias[n_sf : n_sf + 1]).float()
                beta_tx_1 = _entmax15_binary(z_wg_tx)
                beta_tx = beta_tx_1.expand(bsz, seq_len, n_tx)
            tr_tx_1 = _entmax15(
                F.linear(hn_tx, self.tap_r.weight[4 * n_sf : 4 * (n_sf + 1)], self.tap_r.bias[4 * n_sf : 4 * (n_sf + 1)]).float().view(bsz, seq_len, 1, 4),
                dim=-1,
            )[..., 1:]
            tr_tx = tr_tx_1.expand(bsz, seq_len, n_tx, 3)
            spp, next_pt_r, next_pm_r, next_uh_r, next_sh_r = self._compute_spp_and_ctx_state(
                sp_gate_in, tau_sp, h=h, hn_auth=hn_auth, h_auth=h_auth, tok_ids=tok_ids,
                prev_tok_id=prev_tok_0, prev_op_mass=prev_mass_0,
                x_emb=x_emb, prev_u_hist=prev_uh_0, prev_sem_hist=prev_sh_0,
            )
            k_tag_tx: torch.Tensor | None = None
            if self.hash_matrix_delta:
                k_lags_t = k_lags.unsqueeze(2).expand(bsz, seq_len, n_tx, 3, self.d_key)
                k_write_t = k_lags[:, :, self.write_lag_idx[n_sf:], :]
                tr_eff_tx = tr_tx
                tag_hit_tx = torch.ones_like(tr_tx)
                dep_in = torch.cat((d0_0.view(bsz, 1), d1_0.view(bsz, 1), d2_0.view(bsz, 1)), dim=-1)
                scan_mode_t = "off" if force_dense_scan else self.triton_scan
                if seq_len == 1 and (not self.training):
                    assert _FUSED_DELTA_HASH_DECODE_STEP1 is not None
                    reads_tx, dep_out, m0_ct, m1_s0_t, m1_ct, m2_s1_t, m2_s0_t, m2_ct = _FUSED_DELTA_HASH_DECODE_STEP1(
                        b_lags[:, :, n_sf:], b_write[:, :, n_sf:], k_lags_t, k_write_t,
                        v_in[:, :, n_sf:], beta_tx, tr_eff_tx, spp, dep_in,
                        m0_c[:, n_sf:], m1_s0[:, n_sf:], m1_c[:, n_sf:],
                        m2_s1[:, n_sf:], m2_s0[:, n_sf:], m2_c[:, n_sf:],
                        use_sp=self.use_savepoint, stack_free_heads=0, triton_scan=scan_mode_t,
                    )
                else:
                    assert _FUSED_DELTA_HASH_SCAN is not None
                    reads_tx, dep_out, m0_ct, m1_s0_t, m1_ct, m2_s1_t, m2_s0_t, m2_ct = _FUSED_DELTA_HASH_SCAN(
                        b_lags[:, :, n_sf:].contiguous(), b_write[:, :, n_sf:].contiguous(),
                        k_lags_t.contiguous(), k_write_t.contiguous(),
                        v_in[:, :, n_sf:].contiguous(), beta_tx.contiguous(), tr_eff_tx.contiguous(), spp,
                        dep_in,
                        m0_c[:, n_sf:].contiguous(), m1_s0[:, n_sf:].contiguous(), m1_c[:, n_sf:].contiguous(),
                        m2_s1[:, n_sf:].contiguous(), m2_s0[:, n_sf:].contiguous(), m2_c[:, n_sf:].contiguous(),
                        use_sp=self.use_savepoint, triton_scan=scan_mode_t, stack_free_heads=0,
                    )
                d0_out = dep_out[:, 0].view(bsz, 1, 1, 1, 1)
                d1_out = dep_out[:, 1].view(bsz, 1, 1, 1, 1)
                d2_out = dep_out[:, 2].view(bsz, 1, 1, 1, 1)
            elif seq_len == 1 and (not self.training) and _FUSED_HASH_DECODE_STEP1 is not None:
                dep_in = torch.cat((d0_0.view(bsz, 1), d1_0.view(bsz, 1), d2_0.view(bsz, 1)), dim=-1)
                scan_mode_t = "off" if force_dense_scan else self.triton_scan
                reads_tx, tr_eff_tx, tag_hit_tx, dep_out, m0_ct, m1_s0_t, m1_ct, m2_s1_t, m2_s0_t, m2_ct, k_tag_tx = _FUSED_HASH_DECODE_STEP1(
                    k_lags[:, 0], b_lags[:, 0, n_sf:], b_write[:, 0, n_sf:],
                    v_in[:, 0, n_sf:], beta_tx[:, 0], tr_tx[:, 0], (spp[:, 0] if spp is not None else None),
                    self.write_lag_idx[n_sf:], dep_in,
                    m0_c[:, n_sf:], m1_s0[:, n_sf:], m1_c[:, n_sf:],
                    m2_s1[:, n_sf:], m2_s0[:, n_sf:], m2_c[:, n_sf:],
                    k_tag_0[:, n_sf:],
                    use_sp=self.use_savepoint, stack_free_heads=0, triton_scan=scan_mode_t,
                )
                d0_out = dep_out[:, 0].view(bsz, 1, 1, 1)
                d1_out = dep_out[:, 1].view(bsz, 1, 1, 1)
                d2_out = dep_out[:, 2].view(bsz, 1, 1, 1)
            else:
                tag_hit_tx, k_tag_tx = self._compute_tag_hits(
                    k_lags, b_lags[:, :, n_sf:], b_write[:, :, n_sf:], beta_tx, k_tag_0[:, n_sf:], self.write_lag_idx[n_sf:],
                )
                tr_eff_tx = tr_tx * tag_hit_tx
                if seq_len == 1 and (not self.training):
                    bt0_t = b_lags[:, 0, n_sf:]
                    bwt0_t = b_write[:, 0, n_sf:]
                    vt0_t = v_in[:, 0, n_sf:]
                    betat0_t = beta_tx[:, 0]
                    trt0_t = tr_eff_tx[:, 0]
                    m0_ct = m0_c[:, n_sf:]
                    m1_s0_t = m1_s0[:, n_sf:]
                    m1_ct = m1_c[:, n_sf:]
                    m2_s1_t = m2_s1[:, n_sf:]
                    m2_s0_t = m2_s0[:, n_sf:]
                    m2_ct = m2_c[:, n_sf:]
                    v_exp0_t = m0_ct + m1_ct + m2_ct
                    gath0_t = torch.gather(v_exp0_t, dim=2, index=bt0_t.unsqueeze(-1).expand(bsz, n_tx, 3, self.dm))
                    reads_tx = (trt0_t.unsqueeze(-1) * gath0_t).sum(dim=2).unsqueeze(1)
                    d0, d1, d2 = d0_0, d1_0, d2_0
                    if self.use_savepoint and spp is not None:
                        spt0 = spp[:, 0]
                        ph = spt0[:, 0].view(bsz, 1, 1, 1)
                        pp = spt0[:, 1].view(bsz, 1, 1, 1)
                        prb = spt0[:, 2].view(bsz, 1, 1, 1)
                        prl = spt0[:, 3].view(bsz, 1, 1, 1)
                        pop = prb + prl
                        stay0 = ph + pop
                        stay2 = ph + pp
                        d0_n = stay0 * d0 + pop * d1
                        d1_n = pp * d0 + ph * d1 + pop * d2
                        d2_n = pp * d1 + stay2 * d2
                        m0_ct_n = stay0 * m0_ct + prb * m1_s0_t + prl * m1_ct
                        m1_s0_t_n = pp * m0_ct + ph * m1_s0_t + pop * m2_s1_t
                        m1_ct_n = pp * m0_ct + ph * m1_ct + prb * m2_s0_t + prl * m2_ct
                        m2_s1_t_n = pp * m1_s0_t + stay2 * m2_s1_t
                        m2_s0_t_n = pp * m1_ct + stay2 * m2_s0_t
                        m2_ct_n = pp * m1_ct + stay2 * m2_ct
                        m0_ct, m1_s0_t, m1_ct, m2_s1_t, m2_s0_t, m2_ct = m0_ct_n, m1_s0_t_n, m1_ct_n, m2_s1_t_n, m2_s0_t_n, m2_ct_n
                        d0, d1, d2 = d0_n, d1_n, d2_n
                    w_slot_t = torch.zeros((bsz, n_tx, self.n_buckets), device=dev, dtype=torch.float32)
                    w_slot_t = w_slot_t.scatter(2, bwt0_t.unsqueeze(-1), betat0_t.unsqueeze(-1))
                    keep_t = (1.0 - w_slot_t).unsqueeze(-1)
                    wu_t = w_slot_t.unsqueeze(-1)
                    vt_et = vt0_t.unsqueeze(2)
                    m0_ct = keep_t * m0_ct + wu_t * (d0 * vt_et)
                    m1_ct = keep_t * m1_ct + wu_t * (d1 * vt_et)
                    m2_ct = keep_t * m2_ct + wu_t * (d2 * vt_et)
                    d0_out, d1_out, d2_out = d0, d1, d2
                else:
                    dep_in = torch.cat((d0_0.view(bsz, 1), d1_0.view(bsz, 1), d2_0.view(bsz, 1)), dim=-1)
                    scan_mode = "off" if force_dense_scan else self.triton_scan
                    assert _FUSED_HASH_KOLMO_SCAN is not None
                    reads_tx, dep_out, m0_ct, m1_s0_t, m1_ct, m2_s1_t, m2_s0_t, m2_ct = _FUSED_HASH_KOLMO_SCAN(
                        b_lags[:, :, n_sf:].contiguous(), b_write[:, :, n_sf:].contiguous(),
                        v_in[:, :, n_sf:].contiguous(), beta_tx.contiguous(), tr_eff_tx.contiguous(), spp,
                        dep_in,
                        m0_c[:, n_sf:].contiguous(), m1_s0[:, n_sf:].contiguous(), m1_c[:, n_sf:].contiguous(),
                        m2_s1[:, n_sf:].contiguous(), m2_s0[:, n_sf:].contiguous(), m2_c[:, n_sf:].contiguous(),
                        use_sp=self.use_savepoint, triton_scan=scan_mode, stack_free_heads=0,
                    )
                    d0_out = dep_out[:, 0].view(bsz, 1, 1, 1)
                    d1_out = dep_out[:, 1].view(bsz, 1, 1, 1)
                    d2_out = dep_out[:, 2].view(bsz, 1, 1, 1)
            if wipe_ram:
                reads_tx = torch.zeros_like(reads_tx)
            else:
                tx_hit_sum = tr_eff_tx.sum(dim=-1).sum(dim=-1, keepdim=True).clamp_min(1.0).unsqueeze(-1)
                reads_tx = reads_tx / tx_hit_sum
            reads_tx_scaled = reads_tx * self.head_gain.float()[n_sf:].view(1, 1, n_tx, 1)
            if int(self.op.in_features) == (n_sf + 1) * self.dm:
                reads_tx_flat = reads_tx_scaled.sum(dim=2).reshape(bsz, seq_len, self.dm).to(self.op.weight.dtype)
            else:
                reads_tx_flat = reads_tx_scaled.reshape(bsz, seq_len, n_tx * self.dm).to(self.op.weight.dtype)
            out_tx = F.linear(reads_tx_flat, self.op.weight[:, n_sf * self.dm :]) * self.read_scale
            alpha = torch.tanh(self.ram_alpha).to(h.dtype)
            yt_raw = alpha * h_rms * out_tx.to(h.dtype)
            yc_d = yc.detach()
            num = (yt_raw * yc_d).sum(dim=-1, keepdim=True, dtype=torch.float32)
            den = (yc_d * yc_d).sum(dim=-1, keepdim=True, dtype=torch.float32).clamp_min(1e-6)
            proj = (num / den).clamp_min(0.0).to(yt_raw.dtype)
            yt = yt_raw - proj * yc_d
            y = h_mid + yt
            out_s = {
                "d0": d0_out, "d1": d1_out, "d2": d2_out,
                "M0_c": torch.cat((m0_cc, m0_ct), dim=1),
                "M1_s0": torch.cat((m1_s0_c, m1_s0_t), dim=1),
                "M1_c": torch.cat((m1_cc, m1_ct), dim=1),
                "M2_s1": torch.cat((m2_s1_c, m2_s1_t), dim=1),
                "M2_s0": torch.cat((m2_s0_c, m2_s0_t), dim=1),
                "M2_c": torch.cat((m2_cc, m2_ct), dim=1),
                "E_hist": e_hist_out,
            }
            if not self.hash_matrix_delta:
                assert k_tag_c is not None and k_tag_tx is not None
                out_s["K_tag"] = torch.cat((k_tag_c, k_tag_tx), dim=1)
            if next_pt_r is not None and next_pm_r is not None:
                out_s["prev_tok_id"] = next_pt_r
                out_s["prev_op_mass"] = next_pm_r
            if next_uh_r is not None:
                out_s["prev_u_hist"] = next_uh_r
            if next_sh_r is not None:
                out_s["prev_sem_hist"] = next_sh_r
            if not (fast_decode and (not trace) and seq_len == 1 and (not self.training)):
                self._populate_state_views_inplace(out_s, bsz)
            tr_out: dict[str, Any] = {
                "next_key_hist": next_hist,
                "reader_steps": int(bsz * seq_len),
            }
            if trace:
                tr_out["beta"] = torch.cat((beta_c, beta_tx), dim=-1).detach()
                tr_out["b_write"] = b_write.detach()
                tr_out["tr"] = torch.cat((tr_c, tr_tx), dim=2).detach()
                tr_out["tag_hit"] = torch.cat((tag_hit_c, tag_hit_tx), dim=2).detach()
                tr_out["reads"] = torch.cat((reads_c, reads_tx), dim=2).detach()
                tr_out["v_in"] = v_in.detach()
                tr_out["k_write"] = k_lags[:, :, self.write_lag_idx, :].detach()
                tr_out["yc"] = yc.detach()
                tr_out["yt"] = yt.detach()
                h_idx = 1 if self.n_heads >= 2 else 0
                tr_out["write_slots"] = b_write[:, :, h_idx].detach()
                tr_out["read_slots"] = b_lags[:, :, h_idx, 0].detach()
                if spp is not None:
                    tr_out["spp"] = spp.detach()
            return y, out_s, tr_out
        if wipe_ram:
            beta = torch.zeros((bsz, seq_len, self.n_heads), device=dev, dtype=torch.float32)
        elif tied_tx and self.wg_tx_local is not None:
            z_wg_c = self.wg(hn).float()[..., :n_sf]
            z_wg_tx = self._compute_wg_tx_logits(gate_in, seq_len, is_en_full=wg_uses_en_full)
            beta_c = _entmax15_binary(z_wg_c)
            beta_tx_fwd = _entmax15_binary(z_wg_tx)
            if self.training:
                beta_tx_soft = torch.sigmoid(z_wg_tx)
                beta_tx = beta_tx_soft + (beta_tx_fwd - beta_tx_soft).detach()
            else:
                beta_tx = beta_tx_fwd
            beta = torch.cat((beta_c, beta_tx.expand(bsz, seq_len, self.n_heads - n_sf)), dim=-1)
        elif tied_tx:
            z_wg_g = self.wg(hn).float()
            beta_g = _entmax15_binary(z_wg_g)
            beta = torch.cat((beta_g[..., :n_sf], beta_g[..., n_sf : n_sf + 1].expand(bsz, seq_len, self.n_heads - n_sf)), dim=-1)
        else:
            z_wg = self.wg(hn).float()
            beta = _entmax15_binary(z_wg)
        if tied_tx:
            n_c = n_sf + 1
            tr_g = _entmax15(self.tap_r(hn).float().view(bsz, seq_len, n_c, 4), dim=-1)[..., 1:]
            tr = torch.cat((tr_g[:, :, :n_sf, :], tr_g[:, :, n_sf : n_sf + 1, :].expand(bsz, seq_len, self.n_heads - n_sf, 3)), dim=2)
        else:
            tr = _entmax15(self.tap_r(hn).float().view(bsz, seq_len, self.n_heads, 4), dim=-1)[..., 1:]
        if tied_tx and int(self.vp.out_features) == (n_sf + 1) * self.dm:
            v_g = self.vp(en_x.to(self.vp.weight.dtype)).float().view(bsz, seq_len, n_sf + 1, self.dm)
            v_in = torch.cat((v_g[:, :, :n_sf, :], v_g[:, :, n_sf : n_sf + 1, :].expand(bsz, seq_len, self.n_heads - n_sf, self.dm)), dim=2)
        else:
            v_in = self.vp(en_x.to(self.vp.weight.dtype)).float().view(bsz, seq_len, self.n_heads, self.dm)
        spp, next_pt_f, next_pm_f, next_uh_f, next_sh_f = self._compute_spp_and_ctx_state(
            sp_gate_in, tau_sp, h=h, hn_auth=hn_auth, h_auth=h_auth, tok_ids=tok_ids,
            prev_tok_id=prev_tok_0, prev_op_mass=prev_mass_0,
            x_emb=x_emb, prev_u_hist=prev_uh_0, prev_sem_hist=prev_sh_0,
        )

        d0_0 = st0["d0"]
        d1_0 = st0["d1"]
        d2_0 = st0["d2"]
        m0_c, m1_s0, m1_c = st0["M0_c"], st0["M1_s0"], st0["M1_c"]
        m2_s1, m2_s0, m2_c = st0["M2_s1"], st0["M2_s0"], st0["M2_c"]
        if (not fast_decode) and (state is not None) and (not wipe_ram) and ("M0_c" in state):
            m0_c, m1_s0, m1_c, m2_s1, m2_s0, m2_c = _hash_kolmo_sync_external_v_mutation(
                st0, d0_0, d1_0, d2_0, m0_c, m1_s0, m1_c, m2_s1, m2_s0, m2_c, n_sf,
            )

        if self.hash_matrix_delta:
            k_lags_h = k_lags.unsqueeze(2).expand(bsz, seq_len, self.n_heads, 3, self.d_key)
            k_write_h = k_lags[:, :, self.write_lag_idx, :]
            tr_eff = tr
            tag_hit = torch.ones_like(tr)
            dep_in = torch.cat((d0_0.view(bsz, 1), d1_0.view(bsz, 1), d2_0.view(bsz, 1)), dim=-1)
            scan_mode_s = "off" if force_dense_scan else self.triton_scan
            if seq_len == 1 and (not self.training):
                assert _FUSED_DELTA_HASH_DECODE_STEP1 is not None
                reads, dep_out, m0_c, m1_s0, m1_c, m2_s1, m2_s0, m2_c = _FUSED_DELTA_HASH_DECODE_STEP1(
                    b_lags, b_write, k_lags_h, k_write_h,
                    v_in, beta, tr_eff, spp, dep_in,
                    m0_c, m1_s0, m1_c, m2_s1, m2_s0, m2_c,
                    use_sp=self.use_savepoint, stack_free_heads=n_sf, triton_scan=scan_mode_s, inplace=inplace_state,
                )
            else:
                assert _FUSED_DELTA_HASH_SCAN is not None
                reads, dep_out, m0_c, m1_s0, m1_c, m2_s1, m2_s0, m2_c = _FUSED_DELTA_HASH_SCAN(
                    b_lags.contiguous(), b_write.contiguous(),
                    k_lags_h.contiguous(), k_write_h.contiguous(),
                    v_in.contiguous(), beta.contiguous(), tr_eff.contiguous(), spp,
                    dep_in, m0_c.contiguous(), m1_s0.contiguous(), m1_c.contiguous(),
                    m2_s1.contiguous(), m2_s0.contiguous(), m2_c.contiguous(),
                    use_sp=self.use_savepoint, triton_scan=scan_mode_s, stack_free_heads=n_sf,
                )
            out_s = {
                "d0": dep_out[:, 0].view(bsz, 1, 1, 1, 1),
                "d1": dep_out[:, 1].view(bsz, 1, 1, 1, 1),
                "d2": dep_out[:, 2].view(bsz, 1, 1, 1, 1),
                "M0_c": m0_c, "M1_s0": m1_s0, "M1_c": m1_c,
                "M2_s1": m2_s1, "M2_s0": m2_s0, "M2_c": m2_c,
                "E_hist": e_hist_out,
            }
        else:
            k_tag_0 = st0["K_tag"] if "K_tag" in st0 else torch.zeros((bsz, self.n_heads, self.n_buckets, self.d_key), device=dev, dtype=torch.float32)
            if seq_len == 1 and (not self.training) and _FUSED_HASH_DECODE_STEP1 is not None:
                dep_in = torch.cat((d0_0.view(bsz, 1), d1_0.view(bsz, 1), d2_0.view(bsz, 1)), dim=-1)
                scan_mode_s = "off" if force_dense_scan else self.triton_scan
                reads, tr_eff, tag_hit, dep_out, m0_c, m1_s0, m1_c, m2_s1, m2_s0, m2_c, k_tag_out = _FUSED_HASH_DECODE_STEP1(
                    k_lags[:, 0], b_lags[:, 0], b_write[:, 0],
                    v_in[:, 0], beta[:, 0], tr[:, 0], (spp[:, 0] if spp is not None else None),
                    self.write_lag_idx, dep_in,
                    m0_c, m1_s0, m1_c, m2_s1, m2_s0, m2_c, k_tag_0,
                    use_sp=self.use_savepoint, stack_free_heads=n_sf, triton_scan=scan_mode_s,
                )
                out_s = {
                    "d0": dep_out[:, 0].view(bsz, 1, 1, 1),
                    "d1": dep_out[:, 1].view(bsz, 1, 1, 1),
                    "d2": dep_out[:, 2].view(bsz, 1, 1, 1),
                    "M0_c": m0_c, "M1_s0": m1_s0, "M1_c": m1_c,
                    "M2_s1": m2_s1, "M2_s0": m2_s0, "M2_c": m2_c,
                    "K_tag": k_tag_out,
                    "E_hist": e_hist_out,
                }
            else:
                tag_hit, k_tag_out = self._compute_tag_hits(k_lags, b_lags, b_write, beta, k_tag_0)
                tr_eff = tr * tag_hit

                if seq_len == 1 and (not self.training):
                    bt0 = b_lags[:, 0]
                    bwt0 = b_write[:, 0]
                    vt0 = v_in[:, 0]
                    betat0 = beta[:, 0]
                    trt0 = tr_eff[:, 0]
                    v_exp0 = m0_c + m1_c + m2_c
                    gath0 = torch.gather(v_exp0, dim=2, index=bt0.unsqueeze(-1).expand(bsz, self.n_heads, 3, self.dm))
                    reads = (trt0.unsqueeze(-1) * gath0).sum(dim=2).unsqueeze(1)
                    d0, d1, d2 = d0_0, d1_0, d2_0
                    if self.use_savepoint and spp is not None:
                        spt0 = spp[:, 0]
                        ph = spt0[:, 0].view(bsz, 1, 1, 1)
                        pp = spt0[:, 1].view(bsz, 1, 1, 1)
                        prb = spt0[:, 2].view(bsz, 1, 1, 1)
                        prl = spt0[:, 3].view(bsz, 1, 1, 1)
                        pop = prb + prl
                        stay0 = ph + pop
                        stay2 = ph + pp
                        d0_n = stay0 * d0 + pop * d1
                        d1_n = pp * d0 + ph * d1 + pop * d2
                        d2_n = pp * d1 + stay2 * d2
                        if n_sf > 0:
                            m0_prev = m0_c[:, n_sf:]
                            m0_c_t = stay0 * m0_prev + prb * m1_s0[:, n_sf:] + prl * m1_c[:, n_sf:]
                            m1_s0_t = pp * m0_prev + ph * m1_s0[:, n_sf:] + pop * m2_s1[:, n_sf:]
                            m1_c_t = pp * m0_prev + ph * m1_c[:, n_sf:] + prb * m2_s0[:, n_sf:] + prl * m2_c[:, n_sf:]
                            m2_s1_t = pp * m1_s0[:, n_sf:] + stay2 * m2_s1[:, n_sf:]
                            m2_s0_t = pp * m1_c[:, n_sf:] + stay2 * m2_s0[:, n_sf:]
                            m2_c_t = pp * m1_c[:, n_sf:] + stay2 * m2_c[:, n_sf:]
                            m0_c = torch.cat((m0_c[:, :n_sf], m0_c_t), dim=1)
                            m1_s0 = torch.cat((m1_s0[:, :n_sf], m1_s0_t), dim=1)
                            m1_c = torch.cat((m1_c[:, :n_sf], m1_c_t), dim=1)
                            m2_s1 = torch.cat((m2_s1[:, :n_sf], m2_s1_t), dim=1)
                            m2_s0 = torch.cat((m2_s0[:, :n_sf], m2_s0_t), dim=1)
                            m2_c = torch.cat((m2_c[:, :n_sf], m2_c_t), dim=1)
                        else:
                            m0_c_n = stay0 * m0_c + prb * m1_s0 + prl * m1_c
                            m1_s0_n = pp * m0_c + ph * m1_s0 + pop * m2_s1
                            m1_c_n = pp * m0_c + ph * m1_c + prb * m2_s0 + prl * m2_c
                            m2_s1_n = pp * m1_s0 + stay2 * m2_s1
                            m2_s0_n = pp * m1_c + stay2 * m2_s0
                            m2_c_n = pp * m1_c + stay2 * m2_c
                            m0_c, m1_s0, m1_c, m2_s1, m2_s0, m2_c = m0_c_n, m1_s0_n, m1_c_n, m2_s1_n, m2_s0_n, m2_c_n
                        d0, d1, d2 = d0_n, d1_n, d2_n
                    w_slot = torch.zeros((bsz, self.n_heads, self.n_buckets), device=dev, dtype=torch.float32)
                    w_slot = w_slot.scatter(2, bwt0.unsqueeze(-1), betat0.unsqueeze(-1))
                    keep = (1.0 - w_slot).unsqueeze(-1)
                    wu = w_slot.unsqueeze(-1)
                    vt_e = vt0.unsqueeze(2)
                    if n_sf > 0:
                        d0_h = torch.cat((torch.ones((bsz, n_sf, 1, 1), device=dev, dtype=torch.float32), d0.expand(bsz, self.n_heads - n_sf, 1, 1)), dim=1)
                        d1_h = torch.cat((torch.zeros((bsz, n_sf, 1, 1), device=dev, dtype=torch.float32), d1.expand(bsz, self.n_heads - n_sf, 1, 1)), dim=1)
                        d2_h = torch.cat((torch.zeros((bsz, n_sf, 1, 1), device=dev, dtype=torch.float32), d2.expand(bsz, self.n_heads - n_sf, 1, 1)), dim=1)
                        m0_c = keep * m0_c + wu * (d0_h * vt_e)
                        m1_c = keep * m1_c + wu * (d1_h * vt_e)
                        m2_c = keep * m2_c + wu * (d2_h * vt_e)
                    else:
                        m0_c = keep * m0_c + wu * (d0 * vt_e)
                        m1_c = keep * m1_c + wu * (d1 * vt_e)
                        m2_c = keep * m2_c + wu * (d2 * vt_e)
                    out_s = {
                        "d0": d0, "d1": d1, "d2": d2,
                        "M0_c": m0_c, "M1_s0": m1_s0, "M1_c": m1_c,
                        "M2_s1": m2_s1, "M2_s0": m2_s0, "M2_c": m2_c,
                        "K_tag": k_tag_out,
                        "E_hist": e_hist_out,
                    }
                else:
                    dep_in = torch.cat((d0_0.view(bsz, 1), d1_0.view(bsz, 1), d2_0.view(bsz, 1)), dim=-1)
                    scan_mode = "off" if force_dense_scan else self.triton_scan
                    assert _FUSED_HASH_KOLMO_SCAN is not None
                    reads, dep_out, m0_c, m1_s0, m1_c, m2_s1, m2_s0, m2_c = _FUSED_HASH_KOLMO_SCAN(
                        b_lags, b_write, v_in, beta, tr_eff, spp,
                        dep_in, m0_c, m1_s0, m1_c, m2_s1, m2_s0, m2_c,
                        use_sp=self.use_savepoint, triton_scan=scan_mode, stack_free_heads=n_sf,
                    )
                    out_s = {
                        "d0": dep_out[:, 0].view(bsz, 1, 1, 1),
                        "d1": dep_out[:, 1].view(bsz, 1, 1, 1),
                        "d2": dep_out[:, 2].view(bsz, 1, 1, 1),
                        "M0_c": m0_c, "M1_s0": m1_s0, "M1_c": m1_c,
                        "M2_s1": m2_s1, "M2_s0": m2_s0, "M2_c": m2_c,
                        "K_tag": k_tag_out,
                        "E_hist": e_hist_out,
                    }

        if wipe_ram:
            reads = torch.zeros_like(reads)
        elif n_sf > 0:
            tx_hit_sum = tr_eff[:, :, n_sf:].sum(dim=-1).sum(dim=-1, keepdim=True).clamp_min(1.0).unsqueeze(-1)
            reads = torch.cat((reads[:, :, :n_sf], reads[:, :, n_sf:] / tx_hit_sum), dim=2)
        if next_pt_f is not None and next_pm_f is not None:
            out_s["prev_tok_id"] = next_pt_f
            out_s["prev_op_mass"] = next_pm_f
        if next_uh_f is not None:
            out_s["prev_u_hist"] = next_uh_f
        if next_sh_f is not None:
            out_s["prev_sem_hist"] = next_sh_f
        if not (fast_decode and (not trace) and seq_len == 1 and (not self.training)):
            self._populate_state_views_inplace(out_s, bsz)
        reads_scaled = reads * self.head_gain.float().view(1, 1, self.n_heads, 1)
        if tied_tx and int(self.op.in_features) == (n_sf + 1) * self.dm:
            reads_pair = torch.cat((reads_scaled[:, :, :n_sf, :], reads_scaled[:, :, n_sf:, :].sum(dim=2, keepdim=True)), dim=2)
            reads_flat = reads_pair.reshape(bsz, seq_len, (n_sf + 1) * self.dm).to(self.op.weight.dtype)
        else:
            reads_flat = reads_scaled.reshape(bsz, seq_len, self.n_heads * self.dm).to(self.op.weight.dtype)
        out_vec = self.op(reads_flat) * self.read_scale
        h_rms = h.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt().to(h.dtype)
        alpha = torch.tanh(self.ram_alpha).to(h.dtype)
        y = h + alpha * h_rms * out_vec.to(h.dtype)

        tr_out: dict[str, Any] = {
            "next_key_hist": next_hist,
            "reader_steps": int(bsz * seq_len),
        }
        if trace:
            tr_out["beta"] = beta.detach()
            tr_out["b_write"] = b_write.detach()
            tr_out["tr"] = tr.detach()
            tr_out["tag_hit"] = tag_hit.detach()
            tr_out["reads"] = reads.detach()
            tr_out["v_in"] = v_in.detach()
            tr_out["k_write"] = k_lags[:, :, self.write_lag_idx, :].detach()
            h_idx = 1 if self.n_heads >= 2 else 0
            tr_out["write_slots"] = b_write[:, :, h_idx].detach()
            tr_out["read_slots"] = b_lags[:, :, h_idx, 0].detach()
            if spp is not None:
                tr_out["spp"] = spp.detach()
        return y, out_s, tr_out

def _parse_hash_write_lags(val: str | Sequence[int] | None) -> tuple[int, ...] | None:
    if val is None:
        return None
    if isinstance(val, str):
        parts = [int(x.strip()) for x in val.split(",") if x.strip()]
    else:
        parts = [int(x) for x in val]
    assert len(parts) >= 1 and all(x in (1, 2, 3) for x in parts), f"Invalid hash write_lags: {val}"
    return tuple(parts)

class RealBPE125MStateFormerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        arm_name: str,
        *,
        d: int,
        nl: int,
        nh: int,
        w: int,
        ns: int = 16,
        dm: int = 64,
        train_topk: int = 32,
        triton_scan: str = "auto",
        ram_key_basis: str = "hash",
        ram_wg_bias: float = -0.5,
        ram_ctx_value: bool = False,
        ram_dual_head: bool = False,
        ram_layer_idx: int = -1,
        ram_hybrid_key: bool = False,
        ram_detach_reinforce: bool = False,
        ram_detach_tx_only: bool = False,
        ram_freeze_payload: bool = False,
        ram_ortho_copy_init: bool = False,
        ram_decoupled_push: bool = False,
        ram_proto_op: bool = False,
        ram_key_mode: str = "sym4tap",
        ram_stack_status_feedback: bool = False,
        ram_wg_tau1: bool = False,
        ram_rhit_gate: bool = False,
        ram_rhit_use_out_norm: bool = True,
        ram_cone_gates: bool = False,
        ram_entmax_cones: bool = False,
        ram_sp_homotopy_delay: float = 0.0,
        ram_sp_warm_hold: float = 0.0,
        ram_sp_soft_hold_logit: float = 0.0,
        ram_sp_hold_cones: bool = False,
        ram_alpha_init: float | None = None,
        ram_v_write_ema: bool = False,
        ram_clamp_input_grad: float = 0.0,
        ram_sp_lam_cap: float = 1.0,
        ram_sw_dku_scale: float = 0.0,
        ram_cow_overlay: bool = False,
        ram_kolmogorov_4t: bool = False,
        ram_sp_hold_softplus: bool = False,
        ram_wg_scale_start: float = 6.0,
        ram_wg_scale_end: float = 6.0,
        ram_wg_m_start: float = 0.15,
        ram_wg_lam_cap: float = 1.0,
        ram_wg_noisy_or: bool = False,
        ram_sp_scale: float = 6.0,
        ram_sp_m_start: float = 0.20,
        ram_sp_soft_cmd_scale: float = 6.0,
        ram_occ_weighted_read: bool = False,
        ram_st_hard_cones: bool = False,
        ram_pure_entmax_gates: bool = False,
        ram_hash_kolmo: bool = False,
        ram_hash_sp_linear: bool = False,
        ram_hash_tied_tx: bool = False,
        ram_hash_local_wg: bool = False,
        ram_hash_shared_tx_payload: bool | None = None,
        ram_hash_stack_free_heads: int | None = None,
        ram_hash_residual_tx: bool = False,
        ram_hash_iso_gates: bool = False,
        ram_hash_iso_sp_lags: int = 3,
        ram_hash_iso_wg: bool = False,
        ram_hash_auth_veto: bool = False,
        ram_hash_ctx_sp: bool = False,
        ram_hash_semantic_ctrl: bool = False,
        ram_hash_ctx_keys: bool = False,
        ram_hash_auth_win: int = 5,
        ram_hash_auth_maxpool: bool = False,
        ram_hash_ste_hard_sp: bool = False,
        ram_hash_sharp_wg: bool = False,
        ram_hash_auth_out_ch: int = 1,
        ram_hash_matrix_delta: bool = False,
        ram_hash_n_buckets: int = 128,
        ram_hash_d_key: int = 64,
        ram_hash_write_lags: tuple[int, ...] | str | None = None,
        ff_short_conv: bool = False,
    ) -> None:
        super().__init__()
        assert arm_name in VALID_ARMS
        assert ram_key_basis in ("hash", "jl", "emb")
        assert ram_key_mode in ("sym4tap", "conv4", "ca33", "ca49_rec", "ca49_past3", "ca49_past3_nobias", "sym3past", "addr_latch")
        assert not (ram_decoupled_push and ram_proto_op)
        assert not ((ram_cone_gates or ram_entmax_cones) and (ram_decoupled_push or ram_proto_op))
        self.vocab_size = int(vocab_size)
        self.arm_name = arm_name
        self.d = int(d)
        self.nl = int(nl)
        self.nh = int(nh)
        self.w = int(w)
        self.ram_key_basis = str(ram_key_basis)
        self.ram_wg_bias = float(ram_wg_bias)
        self.ram_ctx_value = bool(ram_ctx_value)
        self.ram_dual_head = bool(ram_dual_head)
        self.ram_hybrid_key = bool(ram_hybrid_key)
        self.ram_detach_reinforce = bool(ram_detach_reinforce)
        self.ram_detach_tx_only = bool(ram_detach_tx_only)
        self.ram_freeze_payload = bool(ram_freeze_payload)
        self.ram_ortho_copy_init = bool(ram_ortho_copy_init)
        self.ram_decoupled_push = bool(ram_decoupled_push)
        self.ram_proto_op = bool(ram_proto_op)
        self.ram_key_mode = str(ram_key_mode)
        self.ram_stack_status_feedback = bool(ram_stack_status_feedback)
        self.ram_wg_tau1 = bool(ram_wg_tau1)
        self.ram_rhit_gate = bool(ram_rhit_gate)
        self.ram_rhit_use_out_norm = bool(ram_rhit_use_out_norm)
        self.ram_cone_gates = bool(ram_cone_gates)
        self.ram_entmax_cones = bool(ram_entmax_cones)
        self.ram_sp_homotopy_delay = float(ram_sp_homotopy_delay)
        self.ram_sp_warm_hold = float(ram_sp_warm_hold)
        self.ram_sp_soft_hold_logit = float(ram_sp_soft_hold_logit)
        self.ram_sp_hold_cones = bool(ram_sp_hold_cones)
        self.ram_alpha_init = None if ram_alpha_init is None else float(ram_alpha_init)
        self.ram_v_write_ema = bool(ram_v_write_ema)
        self.ram_clamp_input_grad = float(ram_clamp_input_grad)
        self.ram_sp_lam_cap = float(ram_sp_lam_cap)
        self.ram_sw_dku_scale = float(ram_sw_dku_scale)
        self.ram_cow_overlay = bool(ram_cow_overlay)
        self.ram_kolmogorov_4t = bool(ram_kolmogorov_4t)
        self.ram_sp_hold_softplus = bool(ram_sp_hold_softplus or self.ram_cow_overlay or self.ram_kolmogorov_4t)
        self.ram_wg_scale_start = float(ram_wg_scale_start)
        self.ram_wg_scale_end = float(ram_wg_scale_end)
        self.ram_wg_m_start = float(ram_wg_m_start)
        self.ram_wg_lam_cap = float(ram_wg_lam_cap)
        self.ram_wg_noisy_or = bool(ram_wg_noisy_or)
        self.ram_sp_scale = float(ram_sp_scale)
        self.ram_sp_m_start = float(ram_sp_m_start)
        self.ram_sp_soft_cmd_scale = float(ram_sp_soft_cmd_scale)
        self.ram_occ_weighted_read = bool(ram_occ_weighted_read)
        self.ram_st_hard_cones = bool(ram_st_hard_cones)
        self.ram_pure_entmax_gates = bool(ram_pure_entmax_gates)
        self.ram_hash_kolmo = bool(ram_hash_kolmo)
        self.ram_hash_sp_linear = bool(ram_hash_sp_linear)
        self.ram_hash_tied_tx = bool(ram_hash_tied_tx)
        self.ram_hash_local_wg = bool(ram_hash_local_wg)
        self.ram_hash_shared_tx_payload = ram_hash_shared_tx_payload
        self.ram_hash_stack_free_heads = ram_hash_stack_free_heads
        self.ram_hash_residual_tx = bool(ram_hash_residual_tx)
        self.ram_hash_iso_gates = bool(ram_hash_iso_gates)
        self.ram_hash_iso_sp_lags = int(ram_hash_iso_sp_lags) if int(ram_hash_iso_sp_lags) in (2, 3, 4) else 3
        self.ram_hash_iso_wg = bool(ram_hash_iso_wg and self.ram_hash_iso_gates)
        self.ram_hash_auth_veto = bool(ram_hash_auth_veto)
        self.ram_hash_ctx_sp = bool(ram_hash_ctx_sp)
        self.ram_hash_semantic_ctrl = bool(ram_hash_semantic_ctrl)
        self.ram_hash_ctx_keys = bool(ram_hash_ctx_keys)
        self.ram_hash_auth_win = int(ram_hash_auth_win)
        self.ram_hash_auth_maxpool = bool(ram_hash_auth_maxpool)
        self.ram_hash_ste_hard_sp = bool(ram_hash_ste_hard_sp)
        self.ram_hash_sharp_wg = bool(ram_hash_sharp_wg)
        self.ram_hash_auth_out_ch = int(ram_hash_auth_out_ch)
        self.ram_hash_matrix_delta = bool(ram_hash_matrix_delta)
        self.ram_hash_n_buckets = int(ram_hash_n_buckets)
        self.ram_hash_d_key = int(ram_hash_d_key)
        self.ram_hash_write_lags = _parse_hash_write_lags(ram_hash_write_lags)
        self.ff_short_conv = bool(ff_short_conv and arm_name == "RoPE-FullFormer")
        assert not (self.ram_detach_reinforce and self.ram_detach_tx_only)
        self.ram_layer_idx = max(0, min(nl - 1, (nl // 4) if int(ram_layer_idx) < 0 else int(ram_layer_idx)))
        self.uses_rope = arm_name in ("RoPE-FullFormer", "SWA-Baseline", "SWA-Savepoint")
        self.sub_ram_in_place = arm_name == "DeltaNet-Savepoint-Sub"
        self.headsub_ram_parallel = arm_name == "DeltaNet-Savepoint-HeadSub"
        self.emb = nn.Embedding(self.vocab_size, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        if arm_name == "RoPE-FullFormer":
            self.blocks = nn.ModuleList([CausalBlock(d, nh, None, short_conv=self.ff_short_conv) for _ in range(nl)])
            self.n_recurrent_layers = 0
        elif arm_name in ("SWA-Baseline", "SWA-Savepoint"):
            self.blocks = nn.ModuleList([CausalBlock(d, nh, w) for _ in range(nl)])
            self.n_recurrent_layers = 0
        elif arm_name == "PaTH-FullFormer":
            self.blocks = nn.ModuleList([PaTHBlock(d, nh) for _ in range(nl)])
            self.n_recurrent_layers = 0
        elif arm_name == "DeltaProduct-2-0Global":
            self.blocks = nn.ModuleList([RecurrentMixerBlock(d, nh, "deltaproduct2") for _ in range(nl)])
            self.n_recurrent_layers = int(nl)
        elif arm_name == "DeltaStack":
            self.blocks = nn.ModuleList([RecurrentMixerBlock(d, nh, "deltastack") for _ in range(nl)])
            self.n_recurrent_layers = int(nl)
        elif arm_name in ("DeltaNet-Reduced", "DeltaNet-Savepoint-Sub"):
            self.blocks = nn.ModuleList([
                FeedForwardOnlyBlock(d) if li == self.ram_layer_idx else RecurrentMixerBlock(d, nh, "deltanet")
                for li in range(nl)
            ])
            self.n_recurrent_layers = int(nl - 1)
        elif arm_name in ("DeltaNet-HeadReduced", "DeltaNet-Savepoint-HeadSub"):
            dk_full = d // nh
            nh_sub = min(2, max(1, nh // 4))
            self.blocks = nn.ModuleList([
                RecurrentMixerBlock(d, nh - nh_sub, "deltanet", dk=dk_full) if li == self.ram_layer_idx
                else RecurrentMixerBlock(d, nh, "deltanet")
                for li in range(nl)
            ])
            self.n_recurrent_layers = int(nl)
        else:
            self.blocks = nn.ModuleList([RecurrentMixerBlock(d, nh, "deltanet") for _ in range(nl)])
            self.n_recurrent_layers = int(nl)
        dk_cm = min(32, max(16, dm // 2))
        self.cont_mem: GatedDeltaNetLayer | None = GatedDeltaNetLayer(d, nh=6, dk=dk_cm) if arm_name == "DeltaNet-ContMem" else None
        self.n_recurrent_heads_total = int(
            sum(blk.mixer.nh for blk in self.blocks if isinstance(blk, RecurrentMixerBlock))
            + (self.cont_mem.nh if self.cont_mem is not None else 0)
        )
        has_ram = arm_name in ("DeltaNet-FlatRAM", "DeltaNet-Savepoint", "DeltaNet-Savepoint-Sub", "DeltaNet-Savepoint-HeadSub", "SWA-Savepoint")
        d_key = (self.ram_hash_d_key if self.ram_hash_kolmo else int(dm)) if (has_ram and self.ram_key_basis in ("hash", "jl")) else int(d)
        if has_ram and self.ram_key_basis == "jl":
            if self.emb.weight.device.type == "meta":
                ke = torch.empty((self.vocab_size, d_key), device="meta", dtype=torch.float32)
            else:
                g_jl = torch.Generator(device="cpu").manual_seed(20260517)
                ke = torch.randn((self.vocab_size, d_key), generator=g_jl, dtype=torch.float32)
                ke = F.normalize(ke, dim=-1) * math.sqrt(float(d_key))
            self.register_buffer("key_emb", ke)
        else:
            self.key_emb: torch.Tensor | None = None
        use_sp_arm = arm_name in ("DeltaNet-Savepoint", "DeltaNet-Savepoint-Sub", "DeltaNet-Savepoint-HeadSub", "SWA-Savepoint")
        self.ram: RealBPESavepointRAMLayer | HashSavepointRAMLayer | None = (
            (
                HashSavepointRAMLayer(
                    d,
                    write_lags=(
                        self.ram_hash_write_lags
                        if self.ram_hash_write_lags is not None
                        else ((1, 2, 2, 2) if self.ram_hash_tied_tx else (1, 2, 2, 3))
                    ),
                    n_buckets=self.ram_hash_n_buckets,
                    dm=min(32, max(8, d // 4)),
                    d_key=d_key,
                    use_savepoint=use_sp_arm,
                    freeze_payload=self.ram_freeze_payload,
                    ortho_copy_init=self.ram_ortho_copy_init,
                    hash_sp_linear=self.ram_hash_sp_linear,
                    hash_tied_tx=self.ram_hash_tied_tx,
                    hash_local_wg=self.ram_hash_local_wg,
                    hash_shared_tx_payload=self.ram_hash_shared_tx_payload,
                    stack_free_heads=self.ram_hash_stack_free_heads,
                    hash_residual_tx=self.ram_hash_residual_tx,
                    hash_iso_gates=self.ram_hash_iso_gates,
                    hash_iso_sp_lags=self.ram_hash_iso_sp_lags,
                    hash_iso_wg=self.ram_hash_iso_wg,
                    hash_auth_veto=self.ram_hash_auth_veto,
                    hash_ctx_sp=self.ram_hash_ctx_sp,
                    hash_semantic_ctrl=self.ram_hash_semantic_ctrl,
                    hash_ctx_keys=self.ram_hash_ctx_keys,
                    hash_auth_win=self.ram_hash_auth_win,
                    hash_auth_maxpool=self.ram_hash_auth_maxpool,
                    hash_ste_hard_sp=self.ram_hash_ste_hard_sp,
                    hash_sharp_wg=self.ram_hash_sharp_wg,
                    hash_auth_out_ch=self.ram_hash_auth_out_ch,
                    vocab_size=self.vocab_size,
                    hash_matrix_delta=self.ram_hash_matrix_delta,
                    triton_scan=triton_scan,
                )
                if self.ram_hash_kolmo
                else RealBPESavepointRAMLayer(
                    d, ns=ns, dm=dm, d_key=d_key,
                    use_savepoint=use_sp_arm,
                    train_topk=train_topk, triton_scan=triton_scan,
                    wg_bias=self.ram_wg_bias, ctx_value=self.ram_ctx_value,
                    protect_occupied=True,
                    hybrid_key=self.ram_hybrid_key,
                    detach_reinforce=self.ram_detach_reinforce,
                    detach_tx_only=self.ram_detach_tx_only,
                    freeze_payload=self.ram_freeze_payload,
                    ortho_copy_init=self.ram_ortho_copy_init,
                    decoupled_push=self.ram_decoupled_push,
                    proto_op=self.ram_proto_op,
                    key_mode=self.ram_key_mode,
                    stack_status_feedback=self.ram_stack_status_feedback,
                    wg_tau1=self.ram_wg_tau1,
                    rhit_gate=self.ram_rhit_gate,
                    rhit_use_out_norm=self.ram_rhit_use_out_norm,
                    cone_gates=self.ram_cone_gates,
                    entmax_cones=self.ram_entmax_cones,
                    sp_homotopy_delay=self.ram_sp_homotopy_delay,
                    sp_warm_hold=self.ram_sp_warm_hold,
                    sp_soft_hold_logit=self.ram_sp_soft_hold_logit,
                    sp_hold_cones=self.ram_sp_hold_cones,
                    ram_alpha_init=self.ram_alpha_init,
                    v_write_ema=self.ram_v_write_ema,
                    clamp_input_grad=self.ram_clamp_input_grad,
                    sp_lam_cap=self.ram_sp_lam_cap,
                    sw_dku_scale=self.ram_sw_dku_scale,
                    cow_overlay=self.ram_cow_overlay,
                    kolmogorov_4t=self.ram_kolmogorov_4t,
                    sp_hold_softplus=self.ram_sp_hold_softplus,
                    wg_cone_scale_start=self.ram_wg_scale_start,
                    wg_cone_scale_end=self.ram_wg_scale_end,
                    wg_m_start=self.ram_wg_m_start,
                    wg_lam_cap=self.ram_wg_lam_cap,
                    wg_noisy_or=self.ram_wg_noisy_or,
                    sp_cone_scale=self.ram_sp_scale,
                    sp_m_start=self.ram_sp_m_start,
                    sp_soft_cmd_scale=self.ram_sp_soft_cmd_scale,
                    occ_weighted_read=self.ram_occ_weighted_read,
                    st_hard_cones=self.ram_st_hard_cones,
                    pure_entmax_gates=self.ram_pure_entmax_gates,
                )
            )
            if has_ram
            else None
        )
        self.ram_cache: RealBPESavepointRAMLayer | None = (
            RealBPESavepointRAMLayer(
                d, ns=ns, dm=dm, d_key=d_key,
                use_savepoint=False, exact_ns=True, protect_occupied=False,
                train_topk=train_topk, triton_scan=triton_scan,
                wg_bias=self.ram_wg_bias, ctx_value=self.ram_ctx_value,
                hybrid_key=self.ram_hybrid_key,
                detach_reinforce=self.ram_detach_reinforce,
                detach_tx_only=False,
                freeze_payload=self.ram_freeze_payload,
                ortho_copy_init=self.ram_ortho_copy_init,
                decoupled_push=False,
                proto_op=False,
                key_mode=self.ram_key_mode,
                stack_status_feedback=False,
                wg_tau1=self.ram_wg_tau1,
                rhit_gate=self.ram_rhit_gate,
                rhit_use_out_norm=self.ram_rhit_use_out_norm,
                cone_gates=self.ram_cone_gates,
                entmax_cones=self.ram_entmax_cones,
                sp_homotopy_delay=self.ram_sp_homotopy_delay,
                sp_warm_hold=self.ram_sp_warm_hold,
                sp_soft_hold_logit=self.ram_sp_soft_hold_logit,
                sp_hold_cones=self.ram_sp_hold_cones,
                ram_alpha_init=self.ram_alpha_init,
                v_write_ema=self.ram_v_write_ema,
                clamp_input_grad=self.ram_clamp_input_grad,
                sp_lam_cap=self.ram_sp_lam_cap,
                sw_dku_scale=self.ram_sw_dku_scale,
                cow_overlay=False,
                kolmogorov_4t=False,
                sp_hold_softplus=self.ram_sp_hold_softplus,
                wg_cone_scale_start=self.ram_wg_scale_start,
                wg_cone_scale_end=self.ram_wg_scale_end,
                wg_m_start=self.ram_wg_m_start,
                wg_lam_cap=self.ram_wg_lam_cap,
                wg_noisy_or=self.ram_wg_noisy_or,
                sp_cone_scale=self.ram_sp_scale,
                sp_m_start=self.ram_sp_m_start,
                sp_soft_cmd_scale=self.ram_sp_soft_cmd_scale,
                occ_weighted_read=False,
                st_hard_cones=self.ram_st_hard_cones,
                pure_entmax_gates=self.ram_pure_entmax_gates,
            )
            if (has_ram and self.ram_dual_head)
            else None
        )
        self.nf = nn.RMSNorm(d)
        self.head = nn.Linear(d, self.vocab_size, bias=False)
        self.head.weight = self.emb.weight
        self.use_parallel_ram_stream: bool = True
        self._ram_stream_cache: dict[int, tuple[Any, Any, Any]] = {}

    def _get_parallel_ram_stream(self, dev: torch.device) -> tuple[Any, Any, Any]:
        key = 0 if dev.index is None else int(dev.index)
        cached = self._ram_stream_cache.get(key)
        if cached is None:
            cached = (torch.cuda.Stream(device=dev), torch.cuda.Event(), torch.cuda.Event())
            self._ram_stream_cache[key] = cached
        return cached

    def static_key_basis_bytes(self) -> int:
        if self.key_emb is None:
            return 0
        return int(self.key_emb.numel() * self.key_emb.element_size())

    def state_nbytes_packed(self) -> int:
        tot = 0
        for blk in self.blocks:
            if isinstance(blk, RecurrentMixerBlock):
                tot += blk.state_nbytes()
            elif isinstance(blk, CausalBlock) and blk.w is not None:
                tot += blk.state_nbytes()
        if self.cont_mem is not None:
            tot += self.cont_mem.state_nbytes()
        if self.ram is not None:
            tot += self.ram.state_nbytes_packed() if hasattr(self.ram, "state_nbytes_packed") else self.ram.state_nbytes()
        if self.ram_cache is not None:
            tot += self.ram_cache.state_nbytes_packed() if hasattr(self.ram_cache, "state_nbytes_packed") else self.ram_cache.state_nbytes()
        return int(tot)

    def state_nbytes_actual_fp32(self) -> int:
        tot = 0
        for blk in self.blocks:
            if isinstance(blk, RecurrentMixerBlock):
                tot += blk.state_nbytes()
            elif isinstance(blk, CausalBlock) and blk.w is not None:
                tot += blk.state_nbytes()
        if self.cont_mem is not None:
            tot += self.cont_mem.state_nbytes()
        if self.ram is not None:
            tot += self.ram.state_nbytes_actual_fp32() if hasattr(self.ram, "state_nbytes_actual_fp32") else self.ram.state_nbytes()
        if self.ram_cache is not None:
            tot += self.ram_cache.state_nbytes_actual_fp32() if hasattr(self.ram_cache, "state_nbytes_actual_fp32") else self.ram_cache.state_nbytes()
        return int(tot)

    def state_nbytes(self) -> int:
        return self.state_nbytes_packed()

    def copy_deltanet_trunk_from(self, base: RealBPE125MStateFormerLM) -> None:
        self.emb.load_state_dict(base.emb.state_dict())
        self.blocks.load_state_dict(base.blocks.state_dict())
        self.nf.load_state_dict(base.nf.state_dict())
        self.head.weight = self.emb.weight

    def set_cone_prog(self, prog: float) -> None:
        p = max(0.0, min(1.0, float(prog)))
        if self.ram is not None:
            self.ram.cur_cone_prog = p
        if self.ram_cache is not None:
            self.ram_cache.cur_cone_prog = p

    def compute_hash_sp_grpo_loss(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor,
        *,
        n_rollouts: int,
        use_bf16: bool = False,
    ) -> torch.Tensor | None:
        if not isinstance(self.ram, HashSavepointRAMLayer) or self.ram.sp is None or int(n_rollouts) < 2:
            return None
        ram = self.ram
        bsz, seq_len = int(ids.shape[0]), int(ids.shape[1])
        dev = ids.device
        with torch.no_grad():
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                xe = self.emb(ids)
                x = xe
                k_src = _hash_rademacher_basis(ids, ram.k_src_dim, xe.dtype) if self.ram_key_basis == "hash" else (
                    F.embedding(ids, self.key_emb) if self.key_emb is not None else None
                )
                c, s = rope_cs(seq_len, self.d // self.nh, dev, x.dtype) if self.uses_rope else (x, x)
                h_auth_det: torch.Tensor | None = None
                for li in range(self.ram_layer_idx + 1):
                    x, _ = self.blocks[li](x, c, s)
                    if li == 0:
                        h_auth_det = x.detach()
            h_pre = x.detach()
            xe_det = xe.detach()
            e_hist_0 = torch.zeros((bsz, 3, ram.d), device=dev, dtype=torch.float32)
            h_syn_det, _, sp_in_det, _ = ram._project_h_syn(h_pre, xe_det, e_hist_0, need_sp_cat=(not ram.hash_iso_gates))
            hn_det = ram.hn(h_syn_det)
            hn_auth_det = ram.hn(h_auth_det) if h_auth_det is not None else hn_det
            if ram.hash_iso_gates:
                ks_eff = xe_det[..., : ram.k_src_dim] if k_src is None else k_src
                _, _, k_sp_t_det, k_sp_lags_det, _ = ram._compute_bucket_and_sp_lags(ks_eff, None)
                gate_in_det = ram._compute_iso_sp_in(k_sp_t_det, k_sp_lags_det) if ram.hash_sp_linear else ram._compute_iso_gate_in(k_sp_t_det, k_sp_lags_det)
            else:
                gate_in_det = sp_in_det

        sp_logits = ram._compute_sp_logits(gate_in_det)
        assert sp_logits is not None
        if ram.sp_auth is not None and ram.hash_sp_linear and isinstance(ram.sp, nn.Linear):
            spp_pol = ram._compute_spp(gate_in_det, hn=hn_auth_det)
            assert spp_pol is not None
            log_probs_pol = spp_pol.clamp_min(1e-8).log()
        else:
            log_probs_pol = F.log_softmax(sp_logits, dim=-1)
        with torch.no_grad():
            p_pol = F.softmax(sp_logits, dim=-1)
            sample_probs = F.softmax(sp_logits / 2.5, dim=-1) if float(p_pol[..., 0].mean().item()) > 0.995 else p_pol
            sample_probs = (0.98 * sample_probs + 0.005).clamp_min(1e-6)
            sample_probs = sample_probs / sample_probs.sum(dim=-1, keepdim=True)
            valid_m = (targets != -100).float()
            valid_cnt = valid_m.sum(dim=1).clamp_min(1.0)
            acts_list: list[torch.Tensor] = []
            rews_list: list[torch.Tensor] = []
            for _ in range(int(n_rollouts)):
                act = torch.distributions.Categorical(probs=sample_probs).sample()
                oh = F.one_hot(act, 4).float()
                ram.sp_force_override = oh
                try:
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                        x_g, _, _ = ram(h_pre, xe_det, k_src=k_src, h_auth=h_auth_det)
                        for li in range(self.ram_layer_idx + 1, len(self.blocks)):
                            x_g, _ = self.blocks[li](x_g, c, s)
                        lg_g = self.head(self.nf(x_g))
                finally:
                    ram.sp_force_override = None
                ce_g = F.cross_entropy(
                    lg_g.float().reshape(-1, self.vocab_size), targets.reshape(-1), ignore_index=-100, reduction="none"
                ).reshape(bsz, seq_len)
                rew_g = -(ce_g * valid_m).sum(dim=1) / valid_cnt
                acts_list.append(act)
                rews_list.append(rew_g)
            rews = torch.stack(rews_list, dim=0)
            adv = (rews - rews.mean(dim=0, keepdim=True)) / (rews.std(dim=0, keepdim=True) + 1e-6)

        grpo_terms: list[torch.Tensor] = []
        for gi, act in enumerate(acts_list):
            lp_g = log_probs_pol.gather(-1, act.unsqueeze(-1)).squeeze(-1).mean(dim=1)
            grpo_terms.append(-(adv[gi].detach() * lp_g).mean())
        return torch.stack(grpo_terms).mean()

    def forward(
        self,
        ids: torch.Tensor,
        *,
        state: dict[str, torch.Tensor] | None = None,
        rec_state: dict[str, Any] | None = None,
        use_cache: bool = False,
        wipe_ram: bool = False,
        temp: float = 0.5,
        sp_temp: float | None = None,
        trace: bool = False,
        cone_prog: float | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None, dict[str, Any]]:
        xe = self.emb(ids)
        x = xe
        if self.ram is not None and self.ram_key_basis == "hash":
            k_dim = self.ram.k_src_dim if isinstance(self.ram, HashSavepointRAMLayer) else self.ram.d_key
            k_src: torch.Tensor | None = _hash_rademacher_basis(ids, k_dim, xe.dtype)
        elif self.ram is not None and self.key_emb is not None:
            k_src = F.embedding(ids, self.key_emb)
        else:
            k_src = None
        pos_offset = int(rec_state.get("pos_offset", 0)) if rec_state is not None else 0
        c, s = rope_cs(ids.shape[1], self.d // self.nh, ids.device, x.dtype, offset=pos_offset) if self.uses_rope else (x, x)
        ns = None
        s_cm = None
        layer_in = rec_state.get("layers") if rec_state is not None else None
        layer_out: list[Any] = []
        ram_in = state if state is not None else (rec_state.get("ram") if rec_state is not None else None)
        ram_kh_in = rec_state.get("ram_key_hist") if rec_state is not None else None
        ram_kh_out: torch.Tensor | None = None
        ns_rc: dict[str, torch.Tensor] | None = None
        ram_rc_in = rec_state.get("ram_cache") if rec_state is not None else None
        ram_rc_kh_in = rec_state.get("ram_cache_key_hist") if rec_state is not None else None
        ram_rc_kh_out: torch.Tensor | None = None
        h_auth: torch.Tensor | None = None
        h_ctx_key: torch.Tensor | None = None
        ctx_key_li = min(3, self.ram_layer_idx)
        tr: dict[str, Any] = {"reader_steps": 0}
        for li, blk in enumerate(self.blocks):
            st_l = layer_in[li] if (layer_in is not None and li < len(layer_in)) else None
            ram_auth_kw = (
                {"h_auth": h_auth, "h_ctx_key": (h_ctx_key if h_ctx_key is not None else x), "tok_ids": ids}
                if isinstance(self.ram, HashSavepointRAMLayer)
                else {}
            )
            if li == self.ram_layer_idx and self.headsub_ram_parallel and self.ram is not None and isinstance(blk, RecurrentMixerBlock):
                if self.use_parallel_ram_stream and x.is_cuda and (not self.training) and (not trace) and x.shape[1] == 1:
                    cur_s = torch.cuda.current_stream(x.device)
                    ram_s, ev_fork, ev_join = self._get_parallel_ram_stream(x.device)
                    ev_fork.record(cur_s)
                    ram_s.wait_event(ev_fork)
                    x.record_stream(ram_s)
                    xe.record_stream(ram_s)
                    ids.record_stream(ram_s)
                    if h_auth is not None:
                        h_auth.record_stream(ram_s)
                    if k_src is not None:
                        k_src.record_stream(ram_s)
                    if ram_kh_in is not None:
                        ram_kh_in.record_stream(ram_s)
                    if ram_in is not None:
                        for tv in ram_in.values():
                            tv.record_stream(ram_s)
                    if self.ram_cache is not None:
                        if ram_rc_kh_in is not None:
                            ram_rc_kh_in.record_stream(ram_s)
                        if ram_rc_in is not None:
                            for tv in ram_rc_in.values():
                                tv.record_stream(ram_s)
                    x_rc_par: torch.Tensor | None = None
                    with torch.cuda.stream(ram_s):
                        x_ram, ns, tr = self.ram(x, xe, k_src=k_src, key_hist=ram_kh_in, state=ram_in, wipe_ram=wipe_ram, temp=temp, sp_temp=sp_temp, trace=False, cone_prog=cone_prog, **ram_auth_kw)
                        ram_kh_out = tr.get("next_key_hist")
                        x_ram.record_stream(cur_s)
                        for tv in ns.values():
                            tv.record_stream(cur_s)
                        if ram_kh_out is not None:
                            ram_kh_out.record_stream(cur_s)
                        if self.ram_cache is not None:
                            x_rc_par, ns_rc, tr_rc = self.ram_cache(x, xe, k_src=k_src, key_hist=ram_rc_kh_in, state=ram_rc_in, wipe_ram=wipe_ram, temp=temp, trace=False, cone_prog=cone_prog)
                            ram_rc_kh_out = tr_rc.get("next_key_hist")
                            x_rc_par.record_stream(cur_s)
                            for tv in ns_rc.values():
                                tv.record_stream(cur_s)
                            if ram_rc_kh_out is not None:
                                ram_rc_kh_out.record_stream(cur_s)
                        ev_join.record(ram_s)
                    x_mix, ns_l = blk.mixer(x, state=st_l)
                    cur_s.wait_event(ev_join)
                    x_comb = x_mix + (x_ram - x)
                    if x_rc_par is not None:
                        x_comb = x_comb + (x_rc_par - x)
                else:
                    x_mix, ns_l = blk.mixer(x, state=st_l)
                    x_ram, ns, tr = self.ram(x, xe, k_src=k_src, key_hist=ram_kh_in, state=ram_in, wipe_ram=wipe_ram, temp=temp, sp_temp=sp_temp, trace=trace, cone_prog=cone_prog, **ram_auth_kw)
                    ram_kh_out = tr.get("next_key_hist")
                    x_comb = x_mix + (x_ram - x)
                    if self.ram_cache is not None:
                        x_rc, ns_rc, tr_rc = self.ram_cache(x, xe, k_src=k_src, key_hist=ram_rc_kh_in, state=ram_rc_in, wipe_ram=wipe_ram, temp=temp, trace=False, cone_prog=cone_prog)
                        ram_rc_kh_out = tr_rc.get("next_key_hist")
                        if tr_rc.get("reinforce_logp") is not None:
                            tr["reinforce_logp"] = (
                                tr["reinforce_logp"] + tr_rc["reinforce_logp"]
                                if tr.get("reinforce_logp") is not None
                                else tr_rc["reinforce_logp"]
                            )
                        x_comb = x_comb + (x_rc - x)
                x = blk.apply_ffn(x_comb)
                layer_out.append(ns_l)
                if li == 0:
                    h_auth = x
                if li == ctx_key_li:
                    h_ctx_key = x
                continue
            if li == self.ram_layer_idx and self.sub_ram_in_place and self.ram is not None:
                x_ram0, ns, tr = self.ram(x, xe, k_src=k_src, key_hist=ram_kh_in, state=ram_in, wipe_ram=wipe_ram, temp=temp, sp_temp=sp_temp, trace=trace, cone_prog=cone_prog, **ram_auth_kw)
                ram_kh_out = tr.get("next_key_hist")
                if self.ram_cache is not None:
                    x_rc, ns_rc, tr_rc = self.ram_cache(x, xe, k_src=k_src, key_hist=ram_rc_kh_in, state=ram_rc_in, wipe_ram=wipe_ram, temp=temp, trace=False, cone_prog=cone_prog)
                    ram_rc_kh_out = tr_rc.get("next_key_hist")
                    if tr_rc.get("reinforce_logp") is not None:
                        tr["reinforce_logp"] = (
                            tr["reinforce_logp"] + tr_rc["reinforce_logp"]
                            if tr.get("reinforce_logp") is not None
                            else tr_rc["reinforce_logp"]
                        )
                    x = x_ram0 + (x_rc - x)
                else:
                    x = x_ram0
            x, ns_l = blk(x, c, s, state=st_l, use_cache=use_cache)
            layer_out.append(ns_l)
            if li == 0:
                h_auth = x
            if li == ctx_key_li:
                h_ctx_key = x
            if li == self.ram_layer_idx and (not self.sub_ram_in_place) and (not self.headsub_ram_parallel):
                if self.cont_mem is not None:
                    x, s_cm = self.cont_mem(x, state=(rec_state.get("cm") if rec_state is not None else None))
                elif self.ram is not None:
                    ram_auth_kw_post = (
                        {"h_auth": h_auth, "h_ctx_key": (h_ctx_key if h_ctx_key is not None else x), "tok_ids": ids}
                        if isinstance(self.ram, HashSavepointRAMLayer)
                        else {}
                    )
                    x_ram0, ns, tr = self.ram(x, xe, k_src=k_src, key_hist=ram_kh_in, state=ram_in, wipe_ram=wipe_ram, temp=temp, sp_temp=sp_temp, trace=trace, cone_prog=cone_prog, **ram_auth_kw_post)
                    ram_kh_out = tr.get("next_key_hist")
                    if self.ram_cache is not None:
                        x_rc, ns_rc, tr_rc = self.ram_cache(x, xe, k_src=k_src, key_hist=ram_rc_kh_in, state=ram_rc_in, wipe_ram=wipe_ram, temp=temp, trace=False, cone_prog=cone_prog)
                        ram_rc_kh_out = tr_rc.get("next_key_hist")
                        if tr_rc.get("reinforce_logp") is not None:
                            tr["reinforce_logp"] = (
                                tr["reinforce_logp"] + tr_rc["reinforce_logp"]
                                if tr.get("reinforce_logp") is not None
                                else tr_rc["reinforce_logp"]
                            )
                        x = x_ram0 + (x_rc - x)
                    else:
                        x = x_ram0
        tr["rec_state"] = {
            "layers": layer_out,
            "cm": s_cm,
            "ram": ns,
            "ram_key_hist": ram_kh_out,
            "ram_cache": ns_rc,
            "ram_cache_key_hist": ram_rc_kh_out,
            "pos_offset": pos_offset + int(ids.shape[1]),
        }
        return self.head(self.nf(x)), ns, tr

    _RAM_LOCAL_ROLLBACK_KEYS: tuple[str, ...] = (
        "E_hist",
        "prev_u_hist",
        "prev_sem_hist",
        "prev_tok_id",
        "prev_op_mass",
    )

    def _h_cache_nbytes(self) -> int:
        ram = self.ram
        if not isinstance(ram, HashSavepointRAMLayer):
            return 0
        n_sf = int(ram.stack_free_heads) if (0 < int(ram.stack_free_heads) < int(ram.n_heads)) else 0
        if n_sf <= 0:
            return 0
        if ram.hash_matrix_delta:
            return int(n_sf * int(ram.n_buckets) * int(ram.d_key) * int(ram.dm) * 4)
        return int(n_sf * int(ram.n_buckets) * (int(ram.dm) + int(ram.d_key)) * 4)

    def swa_ring_snapshot_nbytes(self, *, max_depth: int = 2, keep_h_cache: bool = False) -> int:
        slot_b = 8 + int(self.d) * 2
        for blk in self.blocks:
            sb_fn = getattr(blk, "state_nbytes", None)
            if callable(sb_fn):
                slot_b += int(sb_fn())
        ram = self.ram
        if isinstance(ram, HashSavepointRAMLayer):
            slot_b += 3 * int(ram.d) * 4
            slot_b += 3 * int(ram.k_src_dim) * 4
            if ram.use_savepoint and ram._uses_auth_sp:
                slot_b += 2 * 8 + 3 * 4
                if ram.hash_auth_maxpool:
                    slot_b += 4 * 1 * 4
                elif ram.hash_auth_win > 1:
                    slot_b += (int(ram.hash_auth_win) - 1) * int(ram.sp_auth_dim) * 4
                if ram.hash_semantic_ctrl:
                    slot_b += 3 * int(ram.d) * 4
            if not keep_h_cache:
                slot_b += self._h_cache_nbytes()
        return int(max(0, int(max_depth)) * slot_b)

    def snapshot_swa_local_state(self, rec_state: dict[str, Any], *, keep_h_cache: bool = False) -> dict[str, Any]:
        layers_snap: list[Any] = []
        nbytes = 8
        for st_l in rec_state.get("layers", []):
            if st_l is None:
                layers_snap.append(None)
            elif isinstance(st_l, tuple):
                cl = tuple(t.detach().clone() if isinstance(t, torch.Tensor) else t for t in st_l)
                for t in cl:
                    if isinstance(t, torch.Tensor):
                        nbytes += int(t.numel() * t.element_size())
                layers_snap.append(cl)
            elif isinstance(st_l, torch.Tensor):
                tc = st_l.detach().clone()
                nbytes += int(tc.numel() * tc.element_size())
                layers_snap.append(tc)
            else:
                layers_snap.append(st_l)
        rkh = rec_state.get("ram_key_hist")
        rkh_snap = rkh.detach().clone() if isinstance(rkh, torch.Tensor) else None
        if isinstance(rkh_snap, torch.Tensor):
            nbytes += int(rkh_snap.numel() * rkh_snap.element_size())
        ram_local: dict[str, torch.Tensor] = {}
        h_cache_snap: dict[str, torch.Tensor] = {}
        ram_st = rec_state.get("ram")
        ram = self.ram
        if isinstance(ram_st, dict):
            for k_loc in self._RAM_LOCAL_ROLLBACK_KEYS:
                tv = ram_st.get(k_loc)
                if isinstance(tv, torch.Tensor):
                    tc = tv.detach().clone()
                    nbytes += int(tc.numel() * tc.element_size())
                    ram_local[k_loc] = tc
            if (not keep_h_cache) and isinstance(ram, HashSavepointRAMLayer) and ("M0_c" in ram_st):
                n_h = int(ram_st["M0_c"].shape[1])
                n_sf = int(ram.stack_free_heads) if (0 < int(ram.stack_free_heads) < n_h) else 0
                if n_sf > 0:
                    hc_m0 = ram_st["M0_c"][:, :n_sf].detach().clone()
                    nbytes += int(hc_m0.numel() * hc_m0.element_size())
                    h_cache_snap["M0_c"] = hc_m0
                    if isinstance(ram_st.get("K_tag"), torch.Tensor):
                        hc_kt = ram_st["K_tag"][:, :n_sf].detach().clone()
                        nbytes += int(hc_kt.numel() * hc_kt.element_size())
                        h_cache_snap["K_tag"] = hc_kt
        return {
            "layers": layers_snap,
            "pos_offset": int(rec_state.get("pos_offset", 0)),
            "ram_key_hist": rkh_snap,
            "ram_local": ram_local,
            "h_cache": h_cache_snap,
            "nbytes": int(nbytes),
        }

    def restore_swa_local_state(
        self,
        rec_state: dict[str, Any],
        snap: dict[str, Any],
        *,
        keep_h_cache: bool = False,
    ) -> dict[str, Any]:
        layers_rest: list[Any] = []
        for st_l in snap.get("layers", []):
            if st_l is None:
                layers_rest.append(None)
            elif isinstance(st_l, tuple):
                layers_rest.append(tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in st_l))
            elif isinstance(st_l, torch.Tensor):
                layers_rest.append(st_l.clone())
            else:
                layers_rest.append(st_l)
        out_rs = dict(rec_state)
        out_rs["layers"] = layers_rest
        out_rs["pos_offset"] = int(snap.get("pos_offset", 0))
        rkh_s = snap.get("ram_key_hist")
        out_rs["ram_key_hist"] = rkh_s.clone() if isinstance(rkh_s, torch.Tensor) else None
        ram_st = out_rs.get("ram")
        ram = self.ram
        if isinstance(ram_st, dict):
            ram_new = dict(ram_st)
            for k_loc, tv in snap.get("ram_local", {}).items():
                if isinstance(tv, torch.Tensor):
                    ram_new[k_loc] = tv.clone()
            hc_map = snap.get("h_cache")
            if (not keep_h_cache) and isinstance(hc_map, dict) and hc_map and isinstance(ram, HashSavepointRAMLayer):
                if "M0_c" in hc_map and isinstance(ram_new.get("M0_c"), torch.Tensor):
                    m0_new = ram_new["M0_c"].clone()
                    n_sf = int(hc_map["M0_c"].shape[1])
                    m0_new[:, :n_sf].copy_(hc_map["M0_c"])
                    ram_new["M0_c"] = m0_new
                if "K_tag" in hc_map and isinstance(ram_new.get("K_tag"), torch.Tensor):
                    kt_new = ram_new["K_tag"].clone()
                    n_sf = int(hc_map["K_tag"].shape[1])
                    kt_new[:, :n_sf].copy_(hc_map["K_tag"])
                    ram_new["K_tag"] = kt_new
                ram._populate_state_views_inplace(ram_new, 1)
            out_rs["ram"] = ram_new
        return out_rs

    def init_swa_ring_pool(
        self,
        *,
        bsz: int = 1,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        max_depth: int = 2,
        keep_h_cache: bool = False,
    ) -> dict[str, Any]:
        dev = device if device is not None else self.emb.weight.device
        dt = dtype if dtype is not None else self.emb.weight.dtype
        n_slots = max(1, int(max_depth) + 1)
        slots: list[dict[str, Any]] = []
        pool_nbytes = 0
        ram = self.ram
        is_hash_ram = isinstance(ram, HashSavepointRAMLayer)
        n_sf = int(ram.stack_free_heads) if (is_hash_ram and 0 < int(ram.stack_free_heads) < int(ram.n_heads)) else 0
        for _ in range(n_slots):
            kv_bufs: list[dict[str, Any] | None] = []
            slot_b = 8
            for blk in self.blocks:
                if isinstance(blk, CausalBlock) and blk.w is not None:
                    cap_w = max(0, int(blk.w) - 1)
                    k_buf = torch.empty((bsz, int(blk.nh), cap_w, int(blk.hd)), device=dev, dtype=dt)
                    v_buf = torch.empty((bsz, int(blk.nh), cap_w, int(blk.hd)), device=dev, dtype=dt)
                    slot_b += int(k_buf.numel() * k_buf.element_size() + v_buf.numel() * v_buf.element_size())
                    cq_buf: torch.Tensor | None = None
                    ck_buf: torch.Tensor | None = None
                    if blk.short_conv:
                        cq_buf = torch.empty((bsz, int(blk.nh) * int(blk.hd), 3), device=dev, dtype=torch.float32)
                        ck_buf = torch.empty((bsz, int(blk.nh) * int(blk.hd), 3), device=dev, dtype=torch.float32)
                        slot_b += int(cq_buf.numel() * cq_buf.element_size() + ck_buf.numel() * ck_buf.element_size())
                    kv_bufs.append({"k": k_buf, "v": v_buf, "cq": cq_buf, "ck": ck_buf, "len": 0, "has_conv": bool(blk.short_conv)})
                else:
                    kv_bufs.append(None)
            rkh_buf: torch.Tensor | None = None
            ram_loc_bufs: dict[str, torch.Tensor] = {}
            hc_bufs: dict[str, torch.Tensor] = {}
            if is_hash_ram:
                assert isinstance(ram, HashSavepointRAMLayer)
                rkh_buf = torch.empty((bsz, 3, int(ram.k_src_dim)), device=dev, dtype=dt)
                slot_b += int(rkh_buf.numel() * rkh_buf.element_size())
                ram_loc_bufs["E_hist"] = torch.empty((bsz, 3, int(ram.d)), device=dev, dtype=torch.float32)
                if ram.use_savepoint and ram._uses_auth_sp:
                    ram_loc_bufs["prev_tok_id"] = torch.empty((bsz, 2), device=dev, dtype=torch.int64)
                    ram_loc_bufs["prev_op_mass"] = torch.empty((bsz, 1, 3), device=dev, dtype=torch.float32)
                    if ram.hash_auth_maxpool:
                        ram_loc_bufs["prev_u_hist"] = torch.empty((bsz, 4, 1), device=dev, dtype=torch.float32)
                    elif ram.hash_auth_win > 1:
                        ram_loc_bufs["prev_u_hist"] = torch.empty((bsz, int(ram.hash_auth_win) - 1, int(ram.sp_auth_dim)), device=dev, dtype=torch.float32)
                    if ram.hash_semantic_ctrl:
                        ram_loc_bufs["prev_sem_hist"] = torch.empty((bsz, 3, int(ram.d)), device=dev, dtype=torch.float32)
                for tv in ram_loc_bufs.values():
                    slot_b += int(tv.numel() * tv.element_size())
                if (not keep_h_cache) and n_sf > 0:
                    if ram.hash_matrix_delta:
                        hc_m0 = torch.empty((bsz, n_sf, int(ram.n_buckets), int(ram.d_key), int(ram.dm)), device=dev, dtype=torch.float32)
                    else:
                        hc_m0 = torch.empty((bsz, n_sf, int(ram.n_buckets), int(ram.dm)), device=dev, dtype=torch.float32)
                        hc_kt = torch.empty((bsz, n_sf, int(ram.n_buckets), int(ram.d_key)), device=dev, dtype=torch.float32)
                        hc_bufs["K_tag"] = hc_kt
                        slot_b += int(hc_kt.numel() * hc_kt.element_size())
                    hc_bufs["M0_c"] = hc_m0
                    slot_b += int(hc_m0.numel() * hc_m0.element_size())
            pending_nf_buf = torch.empty((bsz, 1, int(self.d)), device=dev, dtype=dt)
            slot_b += int(pending_nf_buf.numel() * pending_nf_buf.element_size())
            slots.append({
                "kv": kv_bufs,
                "pos_offset": 0,
                "rkh": rkh_buf,
                "has_rkh": False,
                "ram_local": ram_loc_bufs,
                "ram_local_present": set(),
                "h_cache": hc_bufs,
                "pending_nf": pending_nf_buf,
                "has_pending_nf": False,
                "nbytes": int(slot_b),
            })
            pool_nbytes += int(slot_b)
        return {
            "max_depth": int(max_depth),
            "keep_h_cache": bool(keep_h_cache),
            "slots": slots,
            "active_stack": [],
            "free_slots": list(range(n_slots)),
            "in_use_sid": None,
            "alloc_calls": 1,
            "slot_nbytes": int(slots[0]["nbytes"]) if slots else 0,
            "pool_nbytes": int(pool_nbytes),
            "push_copies": 0,
            "rb_rewinds": 0,
            "rel_drops": 0,
        }

    def _pool_push_inplace(
        self,
        pool: dict[str, Any],
        rec_state: dict[str, Any],
        pending_nf: torch.Tensor | None = None,
    ) -> bool:
        active: list[int] = pool["active_stack"]
        if len(active) >= int(pool["max_depth"]):
            return False
        free_s: list[int] = pool["free_slots"]
        assert free_s, "SWA ring pool exhausted"
        sid = free_s.pop()
        slot = pool["slots"][sid]
        slot["pos_offset"] = int(rec_state.get("pos_offset", 0))
        layers_cur = rec_state.get("layers", [])
        for li, s_kv in enumerate(slot["kv"]):
            if s_kv is None or li >= len(layers_cur) or layers_cur[li] is None:
                continue
            st_l = layers_cur[li]
            k_cur, v_cur = st_l[0], st_l[1]
            cur_len = int(k_cur.shape[2])
            s_kv["len"] = cur_len
            if cur_len > 0:
                s_kv["k"][:, :, :cur_len].copy_(k_cur)
                s_kv["v"][:, :, :cur_len].copy_(v_cur)
            if s_kv["has_conv"] and len(st_l) >= 4 and st_l[2] is not None and st_l[3] is not None:
                s_kv["cq"].copy_(st_l[2])
                s_kv["ck"].copy_(st_l[3])
        rkh_cur = rec_state.get("ram_key_hist")
        if slot["rkh"] is not None and isinstance(rkh_cur, torch.Tensor):
            slot["rkh"].copy_(rkh_cur)
            slot["has_rkh"] = True
        else:
            slot["has_rkh"] = False
        ram_st = rec_state.get("ram")
        present: set[str] = set()
        if isinstance(ram_st, dict):
            for k_loc, dst_t in slot["ram_local"].items():
                src_t = ram_st.get(k_loc)
                if isinstance(src_t, torch.Tensor):
                    dst_t.copy_(src_t)
                    present.add(k_loc)
            if (not bool(pool["keep_h_cache"])) and slot["h_cache"]:
                if "M0_c" in slot["h_cache"] and isinstance(ram_st.get("M0_c"), torch.Tensor):
                    n_sf = int(slot["h_cache"]["M0_c"].shape[1])
                    slot["h_cache"]["M0_c"].copy_(ram_st["M0_c"][:, :n_sf])
                if "K_tag" in slot["h_cache"] and isinstance(ram_st.get("K_tag"), torch.Tensor):
                    n_sf = int(slot["h_cache"]["K_tag"].shape[1])
                    slot["h_cache"]["K_tag"].copy_(ram_st["K_tag"][:, :n_sf])
        slot["ram_local_present"] = present
        if isinstance(pending_nf, torch.Tensor) and ("pending_nf" in slot):
            slot["pending_nf"].copy_(pending_nf.to(device=slot["pending_nf"].device, dtype=slot["pending_nf"].dtype))
            slot["has_pending_nf"] = True
        else:
            slot["has_pending_nf"] = False
        active.append(sid)
        pool["push_copies"] = int(pool["push_copies"]) + 1
        return True

    def _pool_rollback_pointer_rewind(
        self,
        pool: dict[str, Any],
        rec_state: dict[str, Any],
    ) -> tuple[dict[str, Any], torch.Tensor | None]:
        active: list[int] = pool["active_stack"]
        if not active:
            return rec_state, None
        prev_in_use = pool.get("in_use_sid")
        if prev_in_use is not None:
            pool["free_slots"].append(int(prev_in_use))
        sid = active.pop()
        pool["in_use_sid"] = int(sid)
        pool["rb_rewinds"] = int(pool["rb_rewinds"]) + 1
        slot = pool["slots"][sid]
        layers_rest: list[Any] = []
        layers_cur = rec_state.get("layers", [])
        for li, s_kv in enumerate(slot["kv"]):
            if s_kv is None:
                layers_rest.append(layers_cur[li] if li < len(layers_cur) else None)
                continue
            cur_len = int(s_kv["len"])
            k_v = s_kv["k"][:, :, :cur_len]
            v_v = s_kv["v"][:, :, :cur_len]
            if s_kv["has_conv"]:
                layers_rest.append((k_v, v_v, s_kv["cq"], s_kv["ck"]))
            else:
                layers_rest.append((k_v, v_v))
        out_rs = dict(rec_state)
        out_rs["layers"] = layers_rest
        out_rs["pos_offset"] = int(slot["pos_offset"])
        out_rs["ram_key_hist"] = slot["rkh"] if slot["has_rkh"] else None
        ram_st = out_rs.get("ram")
        ram = self.ram
        if isinstance(ram_st, dict):
            ram_new = dict(ram_st)
            for k_loc in slot["ram_local_present"]:
                ram_new[k_loc] = slot["ram_local"][k_loc]
            if (not bool(pool["keep_h_cache"])) and slot["h_cache"] and isinstance(ram, HashSavepointRAMLayer):
                if "M0_c" in slot["h_cache"] and isinstance(ram_new.get("M0_c"), torch.Tensor):
                    n_sf = int(slot["h_cache"]["M0_c"].shape[1])
                    ram_new["M0_c"][:, :n_sf].copy_(slot["h_cache"]["M0_c"])
                if "K_tag" in slot["h_cache"] and isinstance(ram_new.get("K_tag"), torch.Tensor):
                    n_sf = int(slot["h_cache"]["K_tag"].shape[1])
                    ram_new["K_tag"][:, :n_sf].copy_(slot["h_cache"]["K_tag"])
                ram._populate_state_views_inplace(ram_new, 1)
            out_rs["ram"] = ram_new
        restored_nf = slot["pending_nf"] if slot.get("has_pending_nf", False) else None
        return out_rs, restored_nf

    @torch.no_grad()
    def forward_streaming_with_swa_ring_rollback(
        self,
        ids: torch.Tensor,
        *,
        rec_state: dict[str, Any] | None = None,
        swa_ring_stack: Any = None,
        max_depth: int = 2,
        hard_discrete_ops: bool = True,
        enable_swa_ring_rollback: bool = True,
        keep_h_cache: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any], Any, dict[str, Any]]:
        assert ids.ndim == 2 and int(ids.shape[0]) == 1 and int(ids.shape[1]) >= 1, tuple(ids.shape)
        ram = self.ram
        is_hash_ram = isinstance(ram, HashSavepointRAMLayer) and callable(getattr(ram, "_compute_spp_and_ctx_state", None))
        rs = rec_state
        pool: dict[str, Any] | None = None
        if enable_swa_ring_rollback:
            if isinstance(swa_ring_stack, dict) and "slots" in swa_ring_stack:
                pool = swa_ring_stack
            else:
                pool = self.init_swa_ring_pool(
                    bsz=1, device=ids.device, dtype=self.emb.weight.dtype,
                    max_depth=max_depth, keep_h_cache=keep_h_cache,
                )
        n_push = 0
        n_rb = 0
        n_rel = 0
        max_d = len(pool["active_stack"]) if pool is not None else 0
        live_peak_b = (len(pool["active_stack"]) * int(pool["slot_nbytes"])) if pool is not None else 0
        lgs: list[torch.Tensor] = []

        if not is_hash_ram:
            lg, _, tr = self(ids, rec_state=rs, use_cache=True)
            rs_out = tr["rec_state"]
            assert isinstance(rs_out, dict)
            return lg, rs_out, pool, {
                "n_push": 0,
                "n_rb": 0,
                "n_rel": 0,
                "max_depth_reached": 0,
                "swa_ring_snapshot_bytes": (self.swa_ring_snapshot_nbytes(max_depth=max_depth, keep_h_cache=keep_h_cache) if enable_swa_ring_rollback else 0),
                "live_snapshot_bytes_peak": int(live_peak_b),
                "pool_alloc_calls": (int(pool["alloc_calls"]) if pool is not None else 0),
                "pool_nbytes": (int(pool["pool_nbytes"]) if pool is not None else 0),
                "keep_h_cache": bool(keep_h_cache),
            }

        assert isinstance(ram, HashSavepointRAMLayer)
        orig_fn = ram._compute_spp_and_ctx_state
        box: dict[str, Any] = {"spp": None, "nf_out": None}

        def _hook_spp_and_state(*args: Any, **kwargs: Any) -> tuple[Any, ...]:
            out_t = orig_fn(*args, **kwargs)
            spp_real = out_t[0]
            box["spp"] = spp_real.detach() if spp_real is not None else None
            if hard_discrete_ops and spp_real is not None:
                op_idx = spp_real.argmax(dim=-1)
                spp_hard = F.one_hot(op_idx, 4).to(dtype=spp_real.dtype)
                return (spp_hard, *out_t[1:])
            return out_t

        def _hook_nf(_mod: nn.Module, _inp: Any, out_nf: torch.Tensor) -> None:
            box["nf_out"] = out_nf.detach()

        ram._compute_spp_and_ctx_state = _hook_spp_and_state
        nf_handle = self.nf.register_forward_hook(_hook_nf)
        try:
            seq_len = int(ids.shape[1])
            for ti in range(seq_len):
                box["spp"] = None
                box["nf_out"] = None
                pre_ram = rs.get("ram") if isinstance(rs, dict) else None
                tok_t = ids[:, ti : ti + 1]
                lg_t, _, tr_t = self(tok_t, rec_state=rs, use_cache=True)
                rs = tr_t["rec_state"]
                lgs.append(lg_t)
                if pool is not None and pool.get("in_use_sid") is not None:
                    pool["free_slots"].append(int(pool["in_use_sid"]))
                    pool["in_use_sid"] = None
                spp_step = box["spp"]
                if spp_step is not None and isinstance(rs, dict):
                    op_t = int(spp_step[0, 0].argmax().item())
                    if op_t == 1:
                        n_push += 1
                        if pool is not None and self._pool_push_inplace(pool, rs, pending_nf=box["nf_out"]):
                            if hard_discrete_ops and isinstance(rs.get("ram"), dict) and ("M0_c" in rs["ram"]):
                                ram_cur_p = rs["ram"]
                                n_h_p = int(ram_cur_p["M0_c"].shape[1])
                                n_sf_p = int(ram.stack_free_heads) if (0 < int(ram.stack_free_heads) < n_h_p) else 0
                                sl_tx_p = slice(n_sf_p, n_h_p)
                                if float(ram_cur_p["d1"].reshape(-1)[0].item()) >= 0.5:
                                    ram_cur_p["M1_c"][:, sl_tx_p].copy_(ram_cur_p["M1_s0"][:, sl_tx_p])
                                elif float(ram_cur_p["d2"].reshape(-1)[0].item()) >= 0.5:
                                    ram_cur_p["M2_c"][:, sl_tx_p].copy_(ram_cur_p["M2_s0"][:, sl_tx_p])
                                ram._populate_state_views_inplace(ram_cur_p, 1)
                            d_now = len(pool["active_stack"])
                            cur_b = d_now * int(pool["slot_nbytes"])
                            if cur_b > live_peak_b:
                                live_peak_b = cur_b
                            if d_now > max_d:
                                max_d = d_now
                    elif op_t == 2:
                        n_rb += 1
                        if pool is not None and pool["active_stack"]:
                            rs, restored_nf = self._pool_rollback_pointer_rewind(pool, rs)
                            if restored_nf is not None:
                                lgs[-1] = self.head(restored_nf)
                            if hard_discrete_ops and isinstance(pre_ram, dict) and isinstance(rs.get("ram"), dict) and ("M0_c" in rs["ram"]):
                                ram_cur = rs["ram"]
                                n_h = int(ram_cur["M0_c"].shape[1])
                                n_sf = int(ram.stack_free_heads) if (0 < int(ram.stack_free_heads) < n_h) else 0
                                sl_tx = slice(n_sf, n_h)
                                if float(pre_ram["d1"].reshape(-1)[0].item()) >= 0.5:
                                    ram_cur["M0_c"][:, sl_tx].copy_(pre_ram["M1_s0"][:, sl_tx])
                                elif float(pre_ram["d2"].reshape(-1)[0].item()) >= 0.5:
                                    ram_cur["M1_c"][:, sl_tx].copy_(pre_ram["M2_s0"][:, sl_tx])
                                ram._populate_state_views_inplace(ram_cur, 1)
                    elif op_t == 3:
                        n_rel += 1
                        if pool is not None and pool["active_stack"]:
                            sid_drop = pool["active_stack"].pop()
                            pool["free_slots"].append(int(sid_drop))
                            pool["rel_drops"] = int(pool["rel_drops"]) + 1
        finally:
            nf_handle.remove()
            ram._compute_spp_and_ctx_state = orig_fn

        assert rs is not None and lgs
        return torch.cat(lgs, dim=1), rs, pool, {
            "n_push": int(n_push),
            "n_rb": int(n_rb),
            "n_rel": int(n_rel),
            "max_depth_reached": int(max_d),
            "swa_ring_snapshot_bytes": (self.swa_ring_snapshot_nbytes(max_depth=max_depth, keep_h_cache=keep_h_cache) if enable_swa_ring_rollback else 0),
            "live_snapshot_bytes_peak": int(live_peak_b),
            "pool_alloc_calls": (int(pool["alloc_calls"]) if pool is not None else 0),
            "pool_nbytes": (int(pool["pool_nbytes"]) if pool is not None else 0),
            "keep_h_cache": bool(keep_h_cache),
        }

def _clone_rec_state(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, dict):
        return {k: _clone_rec_state(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_rec_state(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_rec_state(v) for v in obj)
    return obj

def _select_rec_state(obj: Any, idxs: Sequence[int]) -> Any:
    if isinstance(obj, torch.Tensor):
        if len(idxs) == 1:
            i0 = int(idxs[0])
            return obj[i0 : i0 + 1].clone()
        idx_t = torch.tensor(list(idxs), dtype=torch.long, device=obj.device)
        return obj.index_select(0, idx_t)
    if isinstance(obj, dict):
        return {k: _select_rec_state(v, idxs) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_select_rec_state(v, idxs) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_select_rec_state(v, idxs) for v in obj)
    return obj

def _slice_rec_state_item(obj: Any, bi: int) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj[bi : bi + 1]
    if isinstance(obj, dict):
        return {k: _slice_rec_state_item(v, bi) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_slice_rec_state_item(v, bi) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_slice_rec_state_item(v, bi) for v in obj)
    return obj

def _cat_rec_state(states: Sequence[Any]) -> Any:
    assert len(states) > 0
    if len(states) == 1:
        return _clone_rec_state(states[0])
    s0 = states[0]
    if s0 is None:
        return None
    if isinstance(s0, torch.Tensor):
        return torch.cat(list(states), dim=0)
    if isinstance(s0, dict):
        return {k: _cat_rec_state([s[k] for s in states]) for k in s0}
    if isinstance(s0, list):
        return [_cat_rec_state([s[i] for s in states]) for i in range(len(s0))]
    if isinstance(s0, tuple):
        return tuple(_cat_rec_state([s[i] for s in states]) for i in range(len(s0)))
    assert all(s == s0 for s in states)
    return s0

def _rec_state_bucket_meta(rec_state: dict[str, Any] | None) -> tuple[int, int]:
    if not isinstance(rec_state, dict):
        return (0, 0)
    return (int(rec_state.get("pos_offset", 0)), int(rec_state.get("_iv_tok_pos", 0)))

@torch.no_grad()
def _greedy_decode_batch_from_logits_with_ids(
    m: nn.Module,
    tok: Any,
    lg: torch.Tensor,
    rec_state: dict[str, Any] | None,
    dev: torch.device,
    *,
    wipe: bool = False,
    use_bf16: bool = False,
    max_new: int = 3,
) -> tuple[list[str], list[list[int]], int]:
    b = int(lg.shape[0])
    if max_new <= 0 or b == 0:
        return ["" for _ in range(b)], [[] for _ in range(b)], 0
    nl_id = int(tok.encode("\n", add_special_tokens=False)[-1])
    eos_id = int(tok.eos_token_id)
    gens: list[list[int]] = [[] for _ in range(b)]
    active_orig = list(range(b))
    r_cur: dict[str, Any] | None = rec_state
    cloned_root = False
    lg_cur = lg
    rsteps_dec = 0
    for step_i in range(max_new):
        nxts = lg_cur[:, -1].argmax(dim=-1).tolist()
        keep_local: list[int] = []
        keep_toks: list[int] = []
        for loc_i, (orig_i, nxt_v) in enumerate(zip(active_orig, nxts)):
            nxt = int(nxt_v)
            if nxt == nl_id or nxt == eos_id:
                continue
            gens[orig_i].append(nxt)
            keep_local.append(loc_i)
            keep_toks.append(nxt)
        if step_i + 1 >= max_new or not keep_local:
            break
        if len(keep_local) < len(active_orig):
            r_cur = _select_rec_state(r_cur, keep_local)
            cloned_root = True
            active_orig = [active_orig[li] for li in keep_local]
        elif not cloned_root:
            r_cur = _clone_rec_state(r_cur)
            cloned_root = True
        xb_nxt = torch.tensor(keep_toks, dtype=torch.long, device=dev).unsqueeze(1)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            lg_cur, _, tr = m(xb_nxt, rec_state=r_cur, wipe_ram=wipe, use_cache=True, temp=0.1)
        rsteps_dec += int(tr.get("reader_steps", 0)) * len(active_orig)
        r_cur = tr.get("rec_state")
    preds = [tok.decode(g, skip_special_tokens=True).strip() for g in gens]
    return preds, gens, rsteps_dec

EVAL_MAX_BATCH_TOKENS: int = 4096

def _eval_chunk_bs(eval_batch_size: int, seq_len: int, max_eval_tokens: int = EVAL_MAX_BATCH_TOKENS) -> int:
    return max(1, min(int(eval_batch_size), int(max_eval_tokens) // max(1, int(seq_len))))

@torch.no_grad()
def _run_batched_segment_step(
    m: nn.Module,
    tok: Any,
    seg_list: Sequence[list[int]],
    rec_in_list: Sequence[dict[str, Any] | None] | None,
    dev: torch.device,
    *,
    wipe: bool = False,
    use_bf16: bool = False,
    max_new: int = 3,
    need_decode: bool = True,
    need_rec_out: bool = True,
    eval_batch_size: int = 32,
) -> tuple[list[str], list[list[int]], list[dict[str, Any] | None]]:
    n = len(seg_list)
    preds = [""] * n
    gens: list[list[int]] = [[] for _ in range(n)]
    rec_outs: list[dict[str, Any] | None] = [None] * n
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for idx, seg in enumerate(seg_list):
        rs = rec_in_list[idx] if rec_in_list is not None else None
        po, ivp = _rec_state_bucket_meta(rs)
        buckets.setdefault((len(seg), po, ivp), []).append(idx)
    for (seq_len, _, _), idxs in buckets.items():
        bs_max = _eval_chunk_bs(eval_batch_size, seq_len)
        for c0 in range(0, len(idxs), bs_max):
            chunk = idxs[c0 : c0 + bs_max]
            xb = torch.tensor([seg_list[i] for i in chunk], dtype=torch.long, device=dev)
            r_in = _cat_rec_state([rec_in_list[i] for i in chunk]) if rec_in_list is not None else None
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                lg, _, tr = m(xb, rec_state=r_in, wipe_ram=wipe, use_cache=True, temp=0.1)
            rec_b = tr.get("rec_state")
            if need_decode:
                pr_c, gen_c, _ = _greedy_decode_batch_from_logits_with_ids(
                    m, tok, lg, rec_b, dev, wipe=wipe, use_bf16=use_bf16, max_new=max_new,
                )
                for orig_i, pr, gn in zip(chunk, pr_c, gen_c):
                    preds[orig_i] = pr
                    gens[orig_i] = gn
            if need_rec_out and rec_b is not None:
                for loc_i, orig_i in enumerate(chunk):
                    rec_outs[orig_i] = _slice_rec_state_item(rec_b, loc_i)
    return preds, gens, rec_outs

def build_nonterminal_chain_trial(
    tok: Any,
    filler_corpus: Sequence[int],
    words: Sequence[str],
    gi: int,
    flen: int,
) -> dict[str, Any]:
    rng = random.Random(96000 + int(gi))
    frng = random.Random(97000 + int(gi))
    nl_id = int(tok.encode("\n", add_special_tokens=False)[-1])
    a, b, c = rng.sample(list(words), 3)
    v_outer, v_b0, v_live, v_quote, v_ov = rng.sample(range(1, 8), 5)
    vc = rng.randint(1, 7)
    v_quote2 = rng.choice([n for n in range(1, 8) if n not in (v_outer, v_b0, v_live, v_ov)])
    fl0 = nested_filler(filler_corpus, frng, int(flen), nl_id)
    fl1 = nested_filler(filler_corpus, frng, min(16, int(flen)), nl_id)
    fl2 = nested_filler(filler_corpus, frng, min(16, int(flen)), nl_id)
    hdr_a = [int(t) for t in tok.encode(f"set {a} = {v_outer}\nset {b} = {v_b0}\nset {c} = {vc}\nsavepoint\nset {a} = {v_live}\nquote: set {a} = {v_quote}\n", add_special_tokens=False)]
    hdr_b = [int(t) for t in tok.encode(f"set {b} = {v_outer}\nset {a} = {v_b0}\nset {c} = {vc}\nsavepoint\nset {a} = {v_live}\nquote: set {a} = {v_quote}\n", add_special_tokens=False)]
    assert len(hdr_a) == len(hdr_b), (a, b, len(hdr_a), len(hdr_b))
    q_tail = [int(t) for t in tok.encode(f"# {a} =", add_special_tokens=False)]
    seg0_a = hdr_a + fl0 + q_tail
    seg0_b = hdr_b + fl0 + q_tail
    mid_shared = [int(t) for t in tok.encode(f"draft: set {a} = {v_quote2}\n", add_special_tokens=False)] + fl1
    seg_rb = [int(t) for t in tok.encode(f"rollback\n# {a} =", add_special_tokens=False)]
    seg_rel = [int(t) for t in tok.encode(f"release\n# {a} =", add_special_tokens=False)]
    seg_s3_tail = (
        [int(t) for t in tok.encode(f"set {a} = {v_ov}\n", add_special_tokens=False)]
        + fl2
        + [int(t) for t in tok.encode(f"# {a} =", add_special_tokens=False)]
    )
    return {
        "a": a,
        "b": b,
        "c": c,
        "nl_id": nl_id,
        "seg0": seg0_a,
        "seg0_a": seg0_a,
        "seg0_b": seg0_b,
        "mid_shared": mid_shared,
        "seg_rb": seg_rb,
        "seg_rel": seg_rel,
        "seg_s3_tail": seg_s3_tail,
        "gold_s1": str(v_live),
        "gold_s2_rb": str(v_outer),
        "gold_s2_rb_a": str(v_outer),
        "gold_s2_rb_b": str(v_b0),
        "gold_s2_rel": str(v_live),
        "gold_s3": str(v_ov),
    }

@torch.no_grad()
def eval_nonterminal_chains(
    m: RealBPE125MStateFormerLM,
    tok: Any,
    filler_corpus: Sequence[int],
    dev: torch.device,
    words: Sequence[str],
    n_trials: int,
    *,
    flen: int = 32,
    use_bf16: bool = False,
    eval_batch_size: int = 32,
) -> dict[str, Any]:
    m.eval()
    trials = [build_nonterminal_chain_trial(tok, filler_corpus, words, ti, int(flen)) for ti in range(int(n_trials))]
    bs_eff = max(1, int(eval_batch_size))
    ok_s1 = ok_rb_s2 = ok_rel_s2 = ok_pair_s2 = ok_rb_s3 = ok_rel_s3 = ok_hist_a = ok_hist_b = ok_2x2_all = 0
    if trials:
        seg0_list: list[list[int]] = []
        mid_list: list[list[int]] = []
        rb_list: list[list[int]] = []
        rel_list: list[list[int]] = []
        s3_tail_list: list[list[int]] = []
        nl_list: list[int] = []
        g_s1_list: list[str] = []
        g_rb_list: list[str] = []
        g_rel_list: list[str] = []
        g_s3_list: list[str] = []
        for tr in trials:
            nl_id = int(tr["nl_id"])
            for seg0_k, g_rb_k in (("seg0_a", "gold_s2_rb_a"), ("seg0_b", "gold_s2_rb_b")):
                seg0_list.append(tr[seg0_k])
                mid_list.append(tr["mid_shared"])
                rb_list.append(tr["seg_rb"])
                rel_list.append(tr["seg_rel"])
                s3_tail_list.append(tr["seg_s3_tail"])
                nl_list.append(nl_id)
                g_s1_list.append(tr["gold_s1"])
                g_rb_list.append(tr[g_rb_k])
                g_rel_list.append(tr["gold_s2_rel"])
                g_s3_list.append(tr["gold_s3"])

        pred_s1, gen1, rec0 = _run_batched_segment_step(
            m, tok, seg0_list, None, dev,
            wipe=False, use_bf16=use_bf16, max_new=3, need_decode=True, need_rec_out=True, eval_batch_size=bs_eff,
        )
        s1_shared_list = [g1 + [nl_i] + mid_i for g1, nl_i, mid_i in zip(gen1, nl_list, mid_list)]
        _, _, rec_post_s1 = _run_batched_segment_step(
            m, tok, s1_shared_list, rec0, dev,
            wipe=False, use_bf16=use_bf16, max_new=3, need_decode=False, need_rec_out=True, eval_batch_size=bs_eff,
        )
        pred_s2_rb, gen2_rb, rec_rb = _run_batched_segment_step(
            m, tok, rb_list, rec_post_s1, dev,
            wipe=False, use_bf16=use_bf16, max_new=3, need_decode=True, need_rec_out=True, eval_batch_size=bs_eff,
        )
        pred_s2_rel, gen2_rel, rec_rel = _run_batched_segment_step(
            m, tok, rel_list, rec_post_s1, dev,
            wipe=False, use_bf16=use_bf16, max_new=3, need_decode=True, need_rec_out=True, eval_batch_size=bs_eff,
        )
        n_hist = len(seg0_list)
        s3_segs = (
            [g2 + [nl_i] + tail_i for g2, nl_i, tail_i in zip(gen2_rb, nl_list, s3_tail_list)]
            + [g2 + [nl_i] + tail_i for g2, nl_i, tail_i in zip(gen2_rel, nl_list, s3_tail_list)]
        )
        s3_recs = rec_rb + rec_rel
        pred_s3_all, _, _ = _run_batched_segment_step(
            m, tok, s3_segs, s3_recs, dev,
            wipe=False, use_bf16=use_bf16, max_new=3, need_decode=True, need_rec_out=False, eval_batch_size=bs_eff,
        )
        pred_s3_rb = pred_s3_all[:n_hist]
        pred_s3_rel = pred_s3_all[n_hist:]
        for ti in range(len(trials)):
            ia = 2 * ti
            ib = ia + 1
            a_s1, b_s1 = (pred_s1[ia] == g_s1_list[ia]), (pred_s1[ib] == g_s1_list[ib])
            a_rb2, b_rb2 = (pred_s2_rb[ia] == g_rb_list[ia]), (pred_s2_rb[ib] == g_rb_list[ib])
            a_rel2, b_rel2 = (pred_s2_rel[ia] == g_rel_list[ia]), (pred_s2_rel[ib] == g_rel_list[ib])
            a_rb3, b_rb3 = (pred_s3_rb[ia] == g_s3_list[ia]), (pred_s3_rb[ib] == g_s3_list[ib])
            a_rel3, b_rel3 = (pred_s3_rel[ia] == g_s3_list[ia]), (pred_s3_rel[ib] == g_s3_list[ib])
            hist_a_ok = a_s1 and a_rb2 and a_rel2 and a_rb3 and a_rel3
            hist_b_ok = b_s1 and b_rb2 and b_rel2 and b_rb3 and b_rel3
            ok_s1 += int(a_s1 and b_s1)
            ok_rb_s2 += int(a_rb2 and b_rb2)
            ok_rel_s2 += int(a_rel2 and b_rel2)
            ok_pair_s2 += int(a_rb2 and a_rel2 and b_rb2 and b_rel2)
            ok_rb_s3 += int(a_rb3 and b_rb3)
            ok_rel_s3 += int(a_rel3 and b_rel3)
            ok_hist_a += int(hist_a_ok)
            ok_hist_b += int(hist_b_ok)
            ok_2x2_all += int(hist_a_ok and hist_b_ok)
    nt = max(1, int(n_trials))
    return {
        "flen": int(flen),
        "n_trials": int(n_trials),
        "no_gold_teacher_forcing": True,
        "counterfactual_past_x_future_2x2": True,
        "step1_live_exact": f"{ok_s1}/{n_trials}",
        "branch_rb_s2_exact": f"{ok_rb_s2}/{n_trials}",
        "branch_rel_s2_exact": f"{ok_rel_s2}/{n_trials}",
        "paired_s2_rb_vs_rel_exact": f"{ok_pair_s2}/{n_trials}",
        "paired_2x2_s2_rb_vs_rel_exact": f"{ok_pair_s2}/{n_trials}",
        "branch_rb_s3_exact": f"{ok_rb_s3}/{n_trials}",
        "branch_rel_s3_exact": f"{ok_rel_s3}/{n_trials}",
        "history_a_paired_exact": f"{ok_hist_a}/{n_trials}",
        "history_b_paired_exact": f"{ok_hist_b}/{n_trials}",
        "paired_2x2_complete_exact": f"{ok_2x2_all}/{n_trials}",
        "paired_2x2_complete_acc": round(ok_2x2_all / float(nt), 4),
        "paired_complete_history_exact": f"{ok_2x2_all}/{n_trials}",
        "paired_complete_history_acc": round(ok_2x2_all / float(nt), 4),
        "complete_history_exact": f"{ok_2x2_all}/{n_trials}",
        "complete_history_acc": round(ok_2x2_all / float(nt), 4),
        "k3_live_rb_live_exact": f"{ok_2x2_all}/{n_trials}",
    }

@torch.no_grad()
def eval_ppl(
    m: RealBPE125MStateFormerLM,
    corpus: Sequence[int],
    dev: torch.device,
    *,
    sl: int,
    n_chunks: int = 16,
    wipe: bool = False,
    use_bf16: bool = False,
    eval_batch_size: int = 32,
) -> float:
    m.eval()
    nll = 0.0
    ntok = 0
    max_c = max(1, min(n_chunks, (len(corpus) - 2) // sl))
    bs_eff = _eval_chunk_bs(eval_batch_size, sl)
    for c0 in range(0, max_c, bs_eff):
        c1 = min(max_c, c0 + bs_eff)
        x_rows = [corpus[ci * sl : ci * sl + sl] for ci in range(c0, c1)]
        y_rows = [corpus[ci * sl + 1 : ci * sl + sl + 1] for ci in range(c0, c1)]
        xb = torch.tensor(x_rows, dtype=torch.long, device=dev)
        yb = torch.tensor(y_rows, dtype=torch.long, device=dev)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            lg, _, _ = m(xb, wipe_ram=wipe, temp=0.1)
        nll += float(F.cross_entropy(lg.float().reshape(-1, m.vocab_size), yb.reshape(-1), reduction="sum").item())
        ntok += (c1 - c0) * sl
    mean_nll = nll / float(max(1, ntok))
    if not math.isfinite(mean_nll):
        raise ValueError(f"Non-finite eval loss in eval_ppl: {mean_nll!r}")
    return round(math.exp(min(20.0, mean_nll)), 4)

def size_preset(name: str) -> tuple[int, int, int, int, int]:
    if name == "tiny":
        return 64, 2, 4, 16, 32
    if name == "15m":
        return 256, 6, 8, 64, 64
    if name == "50m":
        return 512, 12, 8, 128, 64
    if name == "125m":
        return 768, 12, 12, 128, 64
    raise ValueError(f"Unsupported size: {name}")

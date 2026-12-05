"""Evaluation & calibration suite for Voltron 1.1 Mini ternary quantization.

Provides:
1. Strictly disjoint calibration and held-out evaluation text datasets:
   - Downloads WikiText-2 (raw train for calibration + raw test for held-out PPL/KL/Top-1).
   - Augments calibration with diverse reasoning/code/instruction samples (zero overlap with eval prompts).
2. Verifiable 16-task capability benchmark (greedy temp=0):
   - 5 Math & Algebra tasks (exact numeric verification)
   - 5 Python Coding tasks (executed against real unit tests in isolated subprocess)
   - 3 Logical Reasoning tasks (exact answer verification)
   - 3 Scientific Knowledge & Strict Formatting tasks (JSON/fact verification)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable

DATA_DIR = os.path.abspath("data")


def ensure_wikitext2() -> tuple[str, str]:
    """Download WikiText-2 raw train & test splits into data/ if not present.

    Returns (train_text, test_text).
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    train_path = os.path.join(DATA_DIR, "wikitext2_train.txt")
    test_path = os.path.join(DATA_DIR, "wikitext2_test.txt")

    if os.path.exists(train_path) and os.path.exists(test_path):
        with open(train_path, "r", encoding="utf-8") as f:
            tr = f.read()
        with open(test_path, "r", encoding="utf-8") as f:
            te = f.read()
        if len(tr) > 100_000 and len(te) > 50_000:
            return tr, te

    from huggingface_hub import hf_hub_download
    import pandas as pd

    tr_pq = hf_hub_download(
        repo_id="Salesforce/wikitext",
        filename="wikitext-2-raw-v1/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    te_pq = hf_hub_download(
        repo_id="Salesforce/wikitext",
        filename="wikitext-2-raw-v1/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    tr_df = pd.read_parquet(tr_pq)
    te_df = pd.read_parquet(te_pq)
    tr_text = "\n".join(str(x) for x in tr_df["text"].tolist() if str(x).strip())
    te_text = "\n".join(str(x) for x in te_df["text"].tolist() if str(x).strip())
    with open(train_path, "w", encoding="utf-8") as f:
        f.write(tr_text)
    with open(test_path, "w", encoding="utf-8") as f:
        f.write(te_text)
    return tr_text, te_text


CALIB_DOMAIN_SNIPPETS = [
    """<|im_start|>user
Write a Python function to compute the greatest common divisor using Euclid's algorithm and explain its time complexity.<|im_end|>
<|im_start|>assistant
<think></think>```python
def gcd(a: int, b: int) -> int:
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a
```
Euclid's algorithm runs in O(log(min(a, b))) time because each pair of steps reduces the larger number by at least half.<|im_end|>""",
    """<|im_start|>user
Solve the quadratic equation 2x^2 - 7x + 3 = 0 step by step.<|im_end|>
<|im_start|>assistant
<think></think>Using the quadratic formula x = (7 +/- sqrt(49 - 24)) / 4 = (7 +/- 5) / 4. Thus x = 3 or x = 0.5.<|im_end|>""",
    """<|im_start|>user
Implement depth-first search (DFS) iteratively on an adjacency list graph in Python.<|im_end|>
<|im_start|>assistant
<think></think>```python
def dfs_iterative(graph: dict, start):
    visited = set()
    order = []
    stack = [start]
    while stack:
        node = stack.pop()
        if node not in visited:
            visited.add(node)
            order.append(node)
            for nxt in reversed(graph.get(node, [])):
                if nxt not in visited:
                    stack.append(nxt)
    return order
```<|im_end|>""",
    """<|im_start|>user
What is the derivative of f(x) = x^3 * exp(2x)?<|im_end|>
<|im_start|>assistant
<think></think>By the product rule: f'(x) = 3x^2 * exp(2x) + x^3 * 2 * exp(2x) = x^2 * (3 + 2x) * exp(2x).<|im_end|>""",
    """<|im_start|>user
Return a JSON object with keys "city", "country", and "population_millions" for Tokyo.<|im_end|>
<|im_start|>assistant
<think></think>{"city": "Tokyo", "country": "Japan", "population_millions": 14.0}<|im_end|>""",
    """<|im_start|>user
Prove that the sum of two orthogonal matrices need not be orthogonal, and give a counterexample.<|im_end|>
<|im_start|>assistant
<think></think>Take A = I and B = I. Both are orthogonal since I^T I = I, yet (A + B)^T (A + B) = (2I)^T (2I) = 4I != I. Hence the orthogonal group O(n) is closed under multiplication, not addition.<|im_end|>""",
    """<|im_start|>user
Write a Python function to merge two sorted lists into a single sorted list without calling sort().<|im_end|>
<|im_start|>assistant
<think></think>```python
def merge_sorted(a: list, b: list) -> list:
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i]); i += 1
        else:
            out.append(b[j]); j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out
```<|im_end|>""",
    """<|im_start|>user
A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?<|im_end|>
<|im_start|>assistant
<think></think>2 hours 15 minutes equals 2.25 hours. Average speed = 180 / 2.25 = 80 km/h.<|im_end|>""",
]


def build_calib_and_eval_tokens(
    tokenizer,
    n_calib_seqs: int = 48,
    calib_seq_len: int = 256,
    n_eval_seqs: int = 32,
    eval_seq_len: int = 256,
):
    """Build strictly disjoint calibration [n_calib, L] and WikiText-2 test [n_eval, L] token tensors."""
    import torch

    tr_text, te_text = ensure_wikitext2()

    eval_ids = tokenizer(te_text, add_special_tokens=False)["input_ids"]
    eval_chunks = []
    for i in range(n_eval_seqs):
        s = i * eval_seq_len
        chunk = eval_ids[s : s + eval_seq_len]
        if len(chunk) == eval_seq_len:
            eval_chunks.append(chunk)
    eval_tensor = torch.tensor(eval_chunks, dtype=torch.long)

    tr_ids = tokenizer(tr_text, add_special_tokens=False)["input_ids"]
    domain_text = "\n\n".join(CALIB_DOMAIN_SNIPPETS * 6)
    dom_ids = tokenizer(domain_text, add_special_tokens=False)["input_ids"]

    n_wiki_calib = int(n_calib_seqs * 0.75)
    n_dom_calib = n_calib_seqs - n_wiki_calib
    calib_chunks = []
    stride_tr = max(calib_seq_len, (len(tr_ids) - calib_seq_len) // max(n_wiki_calib, 1))
    for i in range(n_wiki_calib):
        s = i * stride_tr
        chunk = tr_ids[s : s + calib_seq_len]
        if len(chunk) == calib_seq_len:
            calib_chunks.append(chunk)
    for i in range(n_dom_calib):
        s = (i * calib_seq_len) % max(len(dom_ids) - calib_seq_len, 1)
        chunk = dom_ids[s : s + calib_seq_len]
        if len(chunk) == calib_seq_len:
            calib_chunks.append(chunk)

    calib_tensor = torch.tensor(calib_chunks, dtype=torch.long)
    return calib_tensor, eval_tensor


def _check_number(expected: float, tol: float = 1e-3) -> Callable[[str], bool]:
    def _fn(out: str) -> bool:
        nums = re.findall(r"-?\d+(?:\.\d+)?", out.replace(",", ""))
        for n in reversed(nums):
            try:
                if abs(float(n) - expected) <= tol:
                    return True
            except ValueError:
                pass
        return False
    return _fn


def _check_contains_any(options: list[str]) -> Callable[[str], bool]:
    def _fn(out: str) -> bool:
        low = out.lower()
        return any(opt.lower() in low for opt in options)
    return _fn


def _check_no_answer(out: str) -> bool:
    low = out.strip().lower()
    if low.startswith("yes"):
        return False
    return bool(re.search(r"\bno\b", low))


def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    idx = text.find("def ")
    return text[idx:] if idx >= 0 else text


def _check_python_tests(test_code: str) -> Callable[[str], bool]:
    def _fn(out: str) -> bool:
        code = _extract_python_code(out)
        full = code + "\n\n" + test_code
        try:
            res = subprocess.run(
                [sys.executable, "-c", full],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return res.returncode == 0
        except Exception:
            return False
    return _fn


def _check_json_fields(expected_kv: dict) -> Callable[[str], bool]:
    def _fn(out: str) -> bool:
        m = re.search(r"\{.*?\}", out, re.DOTALL)
        if not m:
            return False
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return False
        for k, v in expected_kv.items():
            if k not in obj:
                return False
            if isinstance(v, (int, float)):
                if abs(float(obj[k]) - float(v)) > 1e-3:
                    return False
            elif str(obj[k]).strip().lower() != str(v).strip().lower():
                return False
        return True
    return _fn


@dataclass
class CapabilityTask:
    task_id: str
    category: str
    prompt: str
    checker: Callable[[str], bool]
    max_new_tokens: int = 160


def get_capability_tasks() -> list[CapabilityTask]:
    return [
        CapabilityTask(
            "math_1_arith",
            "math",
            "Compute 37 * 24 - 118. Show one brief step and end with the final integer.",
            _check_number(770),
            96,
        ),
        CapabilityTask(
            "math_2_linear",
            "math",
            "Solve for x: 5x - 14 = 3x + 22. Give the final numeric value of x.",
            _check_number(18),
            96,
        ),
        CapabilityTask(
            "math_3_system",
            "math",
            "If a + b = 25 and a - b = 7, what is the value of a * b? Give the final number.",
            _check_number(144),
            120,
        ),
        CapabilityTask(
            "math_4_percent",
            "math",
            "A jacket costs $120. Its price increases by 25% and then decreases by 20%. What is the final price in dollars?",
            _check_number(120),
            120,
        ),
        CapabilityTask(
            "math_5_combo",
            "math",
            "How many distinct 3-element subsets can be chosen from a set of 6 elements (6 choose 3)? Give the integer.",
            _check_number(20),
            96,
        ),
        CapabilityTask(
            "code_1_palindrome",
            "code",
            "Write a Python function `is_palindrome(s: str) -> bool` that ignores case and non-alphanumeric characters and returns True if `s` is a palindrome. Output only a Python code block.",
            _check_python_tests(
                "assert is_palindrome('A man, a plan, a canal: Panama') is True\n"
                "assert is_palindrome('race a car') is False\n"
                "assert is_palindrome('') is True\n"
                "assert is_palindrome('12321') is True\n"
            ),
            160,
        ),
        CapabilityTask(
            "code_2_fib",
            "code",
            "Write a Python function `fib(n: int) -> int` returning the n-th Fibonacci number where fib(0)=0, fib(1)=1, fib(6)=8. Output only a Python code block.",
            _check_python_tests(
                "assert fib(0) == 0\nassert fib(1) == 1\nassert fib(6) == 8\nassert fib(10) == 55\n"
            ),
            140,
        ),
        CapabilityTask(
            "code_3_primes",
            "code",
            "Write a Python function `count_primes(n: int) -> int` that returns the number of prime numbers strictly less than n. Output only a Python code block.",
            _check_python_tests(
                "assert count_primes(0) == 0\nassert count_primes(2) == 0\nassert count_primes(10) == 4\nassert count_primes(20) == 8\n"
            ),
            180,
        ),
        CapabilityTask(
            "code_4_twosum",
            "code",
            "Write a Python function `two_sum(nums: list[int], target: int) -> list[int]` that returns the two distinct indices whose elements sum to target. Output only a Python code block.",
            _check_python_tests(
                "r = two_sum([2, 7, 11, 15], 9); assert sorted(r) == [0, 1]\n"
                "r2 = two_sum([3, 2, 4], 6); assert sorted(r2) == [1, 2]\n"
            ),
            160,
        ),
        CapabilityTask(
            "code_5_rle",
            "code",
            "Write a Python function `run_length_encode(s: str) -> list[tuple[str, int]]` that compresses consecutive identical characters, e.g. 'aaabbc' -> [('a', 3), ('b', 2), ('c', 1)] and '' -> []. Output only a Python code block.",
            _check_python_tests(
                "assert run_length_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]\n"
                "assert run_length_encode('') == []\n"
                "assert run_length_encode('x') == [('x', 1)]\n"
            ),
            180,
        ),
        CapabilityTask(
            "logic_1_order",
            "logic",
            "Alice is taller than Bob. Charlie is shorter than Bob. Dana is taller than Alice. Who is the shortest? Answer with just the name.",
            _check_contains_any(["charlie"]),
            64,
        ),
        CapabilityTask(
            "logic_2_syllogism",
            "logic",
            "All blorps are zigs. No zigs are kels. Therefore, can any blorp be a kel? Answer Yes or No and explain in one sentence.",
            _check_no_answer,
            80,
        ),
        CapabilityTask(
            "logic_3_race",
            "logic",
            "In a race, you overtake the person currently in second place. What place are you in now? Answer concisely.",
            _check_contains_any(["second", "2nd"]),
            80,
        ),
        CapabilityTask(
            "fmt_1_json",
            "format",
            'Return ONLY a valid JSON object (no extra text) with keys "element", "symbol", and "atomic_number" for carbon.',
            _check_json_fields({"element": "Carbon", "symbol": "C", "atomic_number": 6}),
            80,
        ),
        CapabilityTask(
            "sci_2_orthog",
            "science",
            "If Q is a real orthogonal matrix (Q^T Q = I) and x is a vector in R^n, what is ||Qx||_2 in terms of ||x||_2? Answer in one short sentence.",
            _check_contains_any(["||x||", "equal", "same", "preserved", "invariant", "norm"]),
            80,
        ),
        CapabilityTask(
            "sci_3_newton",
            "science",
            "In classical mechanics, how is conservative force F related to potential energy E(r)? Give the exact formula.",
            _check_contains_any(["-\u2207e", "-grad", "negative gradient", "-de/dr", "-\\nabla", "-\u2202e", "- \u2202e", "-de/d"]),
            80,
        ),
    ]


CALIB_DOMAIN_SNIPPETS_V2 = CALIB_DOMAIN_SNIPPETS + [
    """<|im_start|>user
Write a Python function `quicksort(arr: list[int]) -> list[int]` that returns a sorted copy.<|im_end|>
<|im_start|>assistant
<think></think>```python
def quicksort(arr: list[int]) -> list[int]:
    if len(arr) <= 1:
        return list(arr)
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    mid = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + mid + quicksort(right)
```<|im_end|>""",
    """<|im_start|>user
Compute the eigenvalues of the 2x2 symmetric matrix [[4, 1], [1, 4]].<|im_end|>
<|im_start|>assistant
<think></think>The characteristic polynomial is (4 - lambda)^2 - 1 = 0, giving 4 - lambda = +/- 1, so the eigenvalues are lambda = 5 and lambda = 3.<|im_end|>""",
    """<|im_start|>user
Explain why the Shannon entropy of a uniform distribution over N outcomes equals log2(N) bits.<|im_end|>
<|im_start|>assistant
<think></think>When every outcome has probability p_i = 1/N, H(p) = -sum_{i=1}^N (1/N) log2(1/N) = N * (1/N) * log2(N) = log2(N) bits.<|im_end|>""",
    """<|im_start|>user
Write a Python function to transpose a rectangular matrix represented as a list of lists.<|im_end|>
<|im_start|>assistant
<think></think>```python
def transpose(mat: list[list]) -> list[list]:
    if not mat:
        return []
    return [list(col) for col in zip(*mat)]
```<|im_end|>""",
    """<|im_start|>user
If a fair six-sided die is rolled twice, what is the probability that the sum is 7?<|im_end|>
<|im_start|>assistant
<think></think>There are 36 equally likely pairs and 6 pairs summing to 7: (1,6), (2,5), (3,4), (4,3), (5,2), (6,1). Thus the probability is 6/36 = 1/6.<|im_end|>""",
    """<|im_start|>user
Return a JSON object describing water with keys "formula", "molar_mass_g_mol", and "phase_at_25c".<|im_end|>
<|im_start|>assistant
<think></think>{"formula": "H2O", "molar_mass_g_mol": 18.015, "phase_at_25c": "liquid"}<|im_end|>""",
    """<|im_start|>user
What is the sum of the first 20 positive integers?<|im_end|>
<|im_start|>assistant
<think></think>Using Gauss's formula n(n+1)/2 with n = 20 gives 20 * 21 / 2 = 210.<|im_end|>""",
    """<|im_start|>user
Write a Python function `word_freq(text: str) -> dict[str, int]` counting lowercase alphabetic words.<|im_end|>
<|im_start|>assistant
<think></think>```python
import re
def word_freq(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for w in re.findall(r"[a-z]+", text.lower()):
        counts[w] = counts.get(w, 0) + 1
    return counts
```<|im_end|>""",
]


def build_calib_val_eval_tokens_v2(
    tokenizer,
    n_calib_seqs: int = 128,
    calib_seq_len: int = 512,
    n_val_seqs: int = 16,
    val_seq_len: int = 256,
    n_eval_seqs: int = 32,
    eval_seq_len: int = 256,
):
    """Build strictly disjoint train-calib [128, 512], validation [16, 256], and WikiText-2 test [32, 256].

    Calibration uses the first 85% of WikiText-2 train + domain snippets; validation uses the final 10%
    of WikiText-2 train; held-out test uses WikiText-2 test (identical to artifacts/tokens_calib_eval.pt).
    """
    import torch

    tr_text, te_text = ensure_wikitext2()
    eval_ids = tokenizer(te_text, add_special_tokens=False)["input_ids"]
    eval_chunks = [eval_ids[i * eval_seq_len : (i + 1) * eval_seq_len] for i in range(n_eval_seqs)]
    eval_tensor = torch.tensor([c for c in eval_chunks if len(c) == eval_seq_len], dtype=torch.long)

    tr_ids = tokenizer(tr_text, add_special_tokens=False)["input_ids"]
    n_tr = len(tr_ids)
    train_cut = int(n_tr * 0.85)
    val_start = int(n_tr * 0.90)
    tr_calib_ids = tr_ids[:train_cut]
    tr_val_ids = tr_ids[val_start:]

    # Disjoint validation chunks from the final 10% of WikiText-2 train
    val_stride = max(val_seq_len, (len(tr_val_ids) - val_seq_len) // max(n_val_seqs, 1))
    val_chunks = []
    for i in range(n_val_seqs):
        s = i * val_stride
        chunk = tr_val_ids[s : s + val_seq_len]
        if len(chunk) == val_seq_len:
            val_chunks.append(chunk)
    val_tensor = torch.tensor(val_chunks, dtype=torch.long)

    # Disjoint calibration chunks: 75% WikiText-2 train[:85%] + 25% domain chat/code/math snippets
    n_wiki_calib = int(n_calib_seqs * 0.75)
    n_dom_calib = n_calib_seqs - n_wiki_calib
    stride_tr = max(calib_seq_len, (len(tr_calib_ids) - calib_seq_len) // max(n_wiki_calib, 1))
    calib_chunks = []
    for i in range(n_wiki_calib):
        s = i * stride_tr
        chunk = tr_calib_ids[s : s + calib_seq_len]
        if len(chunk) == calib_seq_len:
            calib_chunks.append(chunk)

    domain_text = "\n\n".join(CALIB_DOMAIN_SNIPPETS_V2 * 16)
    dom_ids = tokenizer(domain_text, add_special_tokens=False)["input_ids"]
    dom_stride = max(calib_seq_len // 2, (len(dom_ids) - calib_seq_len) // max(n_dom_calib, 1))
    for i in range(n_dom_calib):
        s = (i * dom_stride) % max(len(dom_ids) - calib_seq_len, 1)
        chunk = dom_ids[s : s + calib_seq_len]
        if len(chunk) == calib_seq_len:
            calib_chunks.append(chunk)

    calib_tensor = torch.tensor(calib_chunks, dtype=torch.long)
    return calib_tensor, val_tensor, eval_tensor


def get_expanded_capability_tasks() -> list[CapabilityTask]:
    """Return all 16 original tasks plus 8 additional verifiable tasks (24 total, greedy temp=0)."""
    extra = [
        CapabilityTask(
            "math_6_arith_series",
            "math",
            "An arithmetic sequence starts at 7 and increases by 5 each term. What is the sum of the first 10 terms? Give the final integer.",
            _check_number(295),
            120,
        ),
        CapabilityTask(
            "math_7_modpow",
            "math",
            "Compute the remainder when 3^7 is divided by 10 (i.e. 3^7 mod 10). Give the final integer.",
            _check_number(7),
            96,
        ),
        CapabilityTask(
            "math_8_work_rate",
            "math",
            "Pipe A fills a tank in 6 hours and Pipe B fills the same tank in 3 hours. Working together, how many hours do they take to fill the tank? Give the final number.",
            _check_number(2),
            120,
        ),
        CapabilityTask(
            "code_6_bsearch",
            "code",
            "Write a Python function `binary_search(nums: list[int], target: int) -> int` returning the index of target in a sorted list or -1 if absent. Output only a Python code block.",
            _check_python_tests(
                "assert binary_search([1, 3, 5, 7, 9], 7) == 3\n"
                "assert binary_search([1, 3, 5, 7, 9], 2) == -1\n"
                "assert binary_search([], 1) == -1\n"
                "assert binary_search([42], 42) == 0\n"
            ),
            180,
        ),
        CapabilityTask(
            "code_7_anagram",
            "code",
            "Write a Python function `is_anagram(a: str, b: str) -> bool` that returns True if `a` and `b` are anagrams ignoring case and spaces. Output only a Python code block.",
            _check_python_tests(
                "assert is_anagram('Listen', 'Silent') is True\n"
                "assert is_anagram('Astronomer', 'Moon starer') is True\n"
                "assert is_anagram('hello', 'world') is False\n"
                "assert is_anagram('aab', 'abb') is False\n"
            ),
            160,
        ),
        CapabilityTask(
            "code_8_flatten",
            "code",
            "Write a Python function `flatten(nested: list) -> list` that recursively flattens arbitrarily nested lists of integers into a single flat list. Output only a Python code block.",
            _check_python_tests(
                "assert flatten([1, [2, [3, 4], 5], [], 6]) == [1, 2, 3, 4, 5, 6]\n"
                "assert flatten([]) == []\n"
                "assert flatten([[[7]]]) == [7]\n"
            ),
            180,
        ),
        CapabilityTask(
            "logic_4_switches",
            "logic",
            "If it rains, the street gets wet. The street is not wet. Can we conclude that it did not rain? Answer Yes or No and explain in one sentence.",
            _check_contains_any(["yes"]),
            80,
        ),
        CapabilityTask(
            "fmt_2_json_list",
            "format",
            'Return ONLY a valid JSON object (no extra text) with keys "planet", "order_from_sun", and "moons" for Mars (order 4, moons 2).',
            _check_json_fields({"planet": "Mars", "order_from_sun": 4, "moons": 2}),
            80,
        ),
    ]
    return get_capability_tasks() + extra

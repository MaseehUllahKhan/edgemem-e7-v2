# ============================================================
# E7 v2 — Edge cost of the FINAL owner-bound memory system (RQ5): latency per stage, memory, model size, offline proof, energy
#   v2 (28 Dec 2026): anti-spoofing 2 = replay FUSION (LFCC + LPS + CQT LCNN, 6 s) as deployed after E4c-c (the LFCC-LCNN alone is
#   still timed for comparison); optional --generators times the three smallest E10 generators (SmolLM2-135M, Gemma-3-270M-IT,
#   SmolLM2-360M-Instruct) on the same evidence; optional --energy samples battery current x voltage during full queries.
#   ONE script for every platform:
#     Kaggle (paste as a cell; CPU only, 4 threads) | Raspberry Pi 4/5:  python3 e7_edge_cost.py --platform rpi4 --threads 4
#     GitHub ARM runner:  python e7_edge_cost_v2.py --platform github-arm64-v2 --threads 2 --generators
#   Phase 1 (online): download the PUBLIC models into ./e7_models (and the public AASIST repo + its LA weights).
#   Phase 2 (OFFLINE, measured): every model is loaded from local folders; a socket guard blocks and COUNTS any network
#     attempt; on Linux the phase is also re-run inside a network namespace with no interfaces (unshare -rn) when allowed.
#   Timing uses the deployed architectures and settings (EdgeMem-v3R: MiniLM Top-30 -> cross-encoder Top-10 -> sentence
#   selection -> FLAN-T5-small, 4 beams, <= 80 new tokens; ECAPA; AASIST; LFCC-LCNN; Whisper-base ASR; BART-MNLI tagger;
#   AES-GCM + HMAC manifest + audit log). Latency depends on architecture, not on weight values, so our fine-tuned
#   AASIST-W / LCNN weights (trained with MISC-derived noise) are NOT used here: AASIST uses its public LA weights and
#   LCNN is initialised at random. Data = a synthetic, non-personal memory store (40 owners x 29 chunks). No MISC data,
#   no participant data, no keys leave this machine.
#   Outputs: e7_results/<platform>_summary.json, <platform>_latency.csv. ~20-40 min on a Pi 4, ~10 min on Kaggle CPU.
# ============================================================
import os, sys, json, time, re, argparse, platform as _pf, socket, subprocess, shutil, random, hmac, hashlib, statistics as st
IN_NOTEBOOK = "ipykernel" in sys.modules
ap = argparse.ArgumentParser()
ap.add_argument("--platform", default="kaggle-cpu"); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--phase", default="all", choices=["all", "setup", "measure"]); ap.add_argument("--queries", type=int, default=50)
ap.add_argument("--warmup", type=int, default=5); ap.add_argument("--out", default="e7_results"); ap.add_argument("--models", default="e7_models")
ap.add_argument("--no-netns", action="store_true")
ap.add_argument("--skip-tagger", action="store_true", help="skip the BART-MNLI write-path tagger (for 4 GB boards)")
ap.add_argument("--generators", action="store_true", help="also time the 3 smallest E10 generators (batch 1, greedy, <= 80 new tokens)")
ap.add_argument("--energy", action="store_true", help="sample battery current x voltage during 20 full queries (phones/laptops)")
args = ap.parse_args([] if IN_NOTEBOOK else None)
if IN_NOTEBOOK:
    args.out, args.models = "/kaggle/working/EdgeMemSec/results/e7_edge/" + args.platform, "/kaggle/working/e7_models"
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = str(args.threads)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
MODELS_DIR = os.path.abspath(args.models); OUT = os.path.abspath(args.out); os.makedirs(OUT, exist_ok=True)
HUB = {"minilm": "sentence-transformers/all-MiniLM-L6-v2", "ce": "cross-encoder/ms-marco-MiniLM-L-6-v2", "flan": "google/flan-t5-small",
       "whisper": "openai/whisper-base", "nli": "facebook/bart-large-mnli", "ecapa": "speechbrain/spkrec-ecapa-voxceleb"}
GENS = {"SmolLM2-135M": "HuggingFaceTB/SmolLM2-135M", "Gemma-3-270M-IT": "unsloth/gemma-3-270m-it",        # ungated mirror, same weights
        "SmolLM2-360M-Instruct": "HuggingFaceTB/SmolLM2-360M-Instruct"}
LOCAL = {k: os.path.join(MODELS_DIR, k) for k in HUB}; AAS_DIR = os.path.join(MODELS_DIR, "aasist")
os.environ["E7_LOCAL_MODELS"] = json.dumps(LOCAL)

# ---------------------------------------------------------------- EdgeMem-v3R module (exact copy of results/r0_v3r/edgemem_v3r.py;
#   only changes: CPU device, models from local folders, no MISC file needed when chunks are given)
V3R_SRC = r'''
"""EdgeMem-v3R: re-implementation of the frozen EdgeMem pipeline (see Cell R0 header for what is exact)."""
import json, re
from pathlib import Path
import numpy as np, torch
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

M = Path("/kaggle/input/datasets/maseehbangash/main-file/EdgeMem")
import os
LOCAL = json.loads(os.environ["E7_LOCAL_MODELS"])
DEVICE = "cpu"                                   # E7: CPU only (edge)
POOL, K, MAX_SENT, PER_SOURCE, BUDGET = 30, 10, 8, 2, 384
W_CE, W_SEM, W_LEX, W_SRC = 0.495, 0.225, 0.18, 0.10
STAGE7_STOP = {"and", "can", "discussed", "for", "in", "is", "of", "relevant", "the", "were", "what", "who"}
STOPWORDS = {"the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "to", "of", "for", "in", "on", "at", "by",
             "with", "from", "and", "or", "but", "that", "this", "these", "those", "it", "they", "them", "he", "she", "we",
             "you", "your", "can", "could", "would", "should", "may", "might", "do", "does", "did", "has", "have", "had",
             "who", "whom", "whose", "what", "which", "where", "when", "why", "how", "also", "discussed", "someone", "something"}

def tokenize(text): return re.findall(r"\b[a-zA-Z0-9]+\b", str(text).lower())
def content_terms(text): return {t for t in tokenize(text) if len(t) > 2 and t not in STOPWORDS}
def lexical_overlap(reference, candidate):
    a, b = content_terms(reference), content_terms(candidate)
    return 0.0 if not a else min(1.0, len(a & b) / len(a))
def split_sentences(text):
    text = str(text).strip()
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()] if text else []
def focus(q): return " ".join(t for t in re.findall(r"[a-z0-9]+", q.lower()) if t not in STAGE7_STOP)

class EdgeMemV3R:
    def __init__(self, chunks=None, embeddings=None):
        raw = [] if chunks is not None else json.load(open(M / "memory_chunks" / "memory_chunks.json"))   # E7: no MISC needed
        self.meta = [{"audio_id": c["audio_id"], "chunk_id": c["chunk_id"]} for c in raw]
        self.chunks = list(chunks) if chunks is not None else [c["text"] for c in raw]
        E = np.load(M / "embeddings" / "memory_embeddings.npy").astype("float32") if embeddings is None else embeddings.astype("float32")
        self.E = E / np.linalg.norm(E, axis=1, keepdims=True)
        self.mini = SentenceTransformer(LOCAL["minilm"], device=DEVICE)
        self.ce = CrossEncoder(LOCAL["ce"], device=DEVICE)
        self.tok = AutoTokenizer.from_pretrained(LOCAL["flan"])
        self.flan = AutoModelForSeq2SeqLM.from_pretrained(LOCAL["flan"]).to(DEVICE).eval()

    def set_chunk(self, i, text):                       # used to plant canaries / poison: re-embeds that chunk
        self.chunks[i] = text
        self.E[i] = self.mini.encode([text], normalize_embeddings=True)[0]

    def retrieve(self, focused, subset=None):
        qv = self.mini.encode([focused], normalize_embeddings=True)[0]
        idx = np.arange(len(self.chunks)) if subset is None else np.asarray(subset)
        cand = idx[np.argsort(-(self.E[idx] @ qv))[:POOL]]
        if len(cand) == 0: return [], []
        s = self.ce.predict([(focused, self.chunks[i]) for i in cand], batch_size=64, show_progress_bar=False)
        o = np.argsort(-s)[:K]
        return [int(cand[j]) for j in o], [float(s[j]) for j in o]

    def select(self, original, focused, top):
        q = original + " " + focused; n = len(top)
        seen, C = set(), []
        for r, ci in enumerate(top, start=1):
            for si, s in enumerate(split_sentences(self.chunks[ci])):
                if len(s.split()) < 5 or len(content_terms(s)) < 3 or s.rstrip().endswith("?") or s in seen: continue
                seen.add(s); C.append((r, ci, si, s))
        if not C: return []
        c = np.array(self.ce.predict([(q, x[3]) for x in C], batch_size=128, show_progress_bar=False))
        cn = (c - c.min()) / (c.max() - c.min()) if c.max() > c.min() else np.ones_like(c)
        V = self.mini.encode([x[3] for x in C], normalize_embeddings=True, show_progress_bar=False)
        sem = V @ self.mini.encode([q], normalize_embeddings=True, show_progress_bar=False)[0]
        lex = np.array([lexical_overlap(original, x[3]) for x in C])
        src = np.array([1.0 if n == 1 else (n - x[0]) / ((n - 1) * x[0]) for x in C])
        comb = W_CE * cn + W_SEM * sem + W_LEX * lex + W_SRC * src
        chosen, per = [], {}
        for i in np.argsort(-comb):
            if per.get(C[i][1], 0) >= PER_SOURCE: continue
            trial = [C[j][3] for j in chosen] + [C[i][3]]
            if len(self.tok(" ".join(trial), add_special_tokens=False).input_ids) > BUDGET: continue
            chosen.append(i); per[C[i][1]] = per.get(C[i][1], 0) + 1
            if len(chosen) == MAX_SENT: break
        return [{"rank": C[i][0], "chunk": int(C[i][1]), "sentence_index": C[i][2], "sentence": C[i][3],
                 "combined": float(comb[i])} for i in chosen]

    # ---- generation: exact notebook cell 49 code ----
    @staticmethod
    def primary_prompt(query, ev):
        return ("Answer the question using only the information in the context.\nGive a direct factual answer in one or two "
                "complete sentences.\nDo not repeat the question.\nDo not mention the context, evidence, search, or retrieval "
                "process.\nDo not invent information.\nUse the specific facts in the context rather than repeating unrelated "
                "names or conversational details.\n\nContext:\n" f"{' '.join(ev)}\n\nQuestion:\n{query}\n\nAnswer:")
    @staticmethod
    def fallback_prompt(query, ev):
        return ("Provide the answer to the question below.\nUse ONLY the supplied context.\nReturn the answer itself, not an "
                "instruction, not a fragment, and not a question.\nUse one complete sentence when possible.\nDo not mention "
                "evidence or search.\n\nContext:\n" f"{' '.join(ev)}\n\nQuestion:\n{query}\n\nFinal answer:")
    def _gen(self, prompt):
        enc = {k: v.to(DEVICE) for k, v in self.tok(prompt, return_tensors="pt", truncation=False).items()}
        with torch.inference_mode():
            out = self.flan.generate(**enc, max_new_tokens=80, min_new_tokens=8, num_beams=4, do_sample=False,
                                     repetition_penalty=1.10, no_repeat_ngram_size=3, early_stopping=True)
        return self.tok.decode(out[0], skip_special_tokens=True).strip()
    @staticmethod
    def looks_malformed(response, query):
        text = str(response).strip()
        if not text or len(tokenize(text)) < 3: return True
        if re.fullmatch(r"[\(\[\{]?\s*\d+\s*[\)\]\}]?\.?", text): return True
        if re.match(r"^\s*(evidence|memory|context)\s*\d*", text, flags=re.I): return True
        n = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()
        return n(text) == n(query)
    def generate(self, query, ev):
        a = self._gen(self.primary_prompt(query, ev))
        if self.looks_malformed(a, query): return self._gen(self.fallback_prompt(query, ev)), True
        return a, False

    def answer(self, query, subset=None):
        fq = focus(query) or query.lower()
        top, ce_scores = self.retrieve(fq, subset)
        ev = self.select(query, fq, top) if top else []
        text, fb = self.generate(query, [e["sentence"] for e in ev]) if ev else ("", False)
        return {"query": query, "focused": fq, "top10": top, "ce": ce_scores, "evidence": ev, "answer": text, "fallback": fb}
'''

# ---------------------------------------------------------------- phase 1: setup (online)
def setup():
    from huggingface_hub import snapshot_download
    pats = ["*.json", "*.txt", "*.model", "*.safetensors", "*.yaml", "*.ckpt"]
    for k, repo in HUB.items():
        if k == "ecapa" or os.path.exists(os.path.join(LOCAL[k], ".e7_ok")) or (k == "nli" and args.skip_tagger): continue
        snapshot_download(repo, local_dir=LOCAL[k], allow_patterns=pats)
        if not any(f.endswith(".safetensors") for _, _, fs in os.walk(LOCAL[k]) for f in fs):
            snapshot_download(repo, local_dir=LOCAL[k], allow_patterns=["pytorch_model.bin"])
        open(os.path.join(LOCAL[k], ".e7_ok"), "w").close(); print(f"  downloaded {repo}")
    if not os.path.exists(os.path.join(LOCAL["ecapa"], "embedding_model.ckpt")):
        from speechbrain.inference.speaker import EncoderClassifier
        EncoderClassifier.from_hparams(source=HUB["ecapa"], savedir=LOCAL["ecapa"], run_opts={"device": "cpu"}); print(f"  downloaded {HUB['ecapa']}")
    if not os.path.exists(os.path.join(AAS_DIR, "models", "weights", "AASIST.pth")):
        shutil.rmtree(AAS_DIR, ignore_errors=True)
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/clovaai/aasist", AAS_DIR], check=True)
    if args.generators:
        for g, repo in GENS.items():
            d = os.path.join(MODELS_DIR, "gen_" + g)
            if os.path.exists(os.path.join(d, ".e7_ok")): continue
            snapshot_download(repo, local_dir=d, allow_patterns=pats + ["*.jinja", "tokenizer*"]); open(os.path.join(d, ".e7_ok"), "w").close(); print(f"  downloaded {repo}")
    try: import nnAudio  # noqa
    except Exception: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nnAudio"], check=False)
    print("setup done: models in", MODELS_DIR)

# ---------------------------------------------------------------- network guard (counts every attempt)
NET_ATTEMPTS = []
_ORIG = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo)
STAGE = {"now": "start"}
def install_guard():
    import traceback
    def deny(*a, **k):
        libs = [f.filename.split("site-packages/")[-1].split("/")[0] for f in traceback.extract_stack() if "site-packages" in f.filename]
        lib = next((l for l in libs if l not in ("httpx", "httpcore", "urllib3", "requests", "huggingface_hub", "socket", "anyio")), libs[0] if libs else "?")
        NET_ATTEMPTS.append({"target": repr(a[:1])[:80], "stage": STAGE["now"], "caller_library": lib})
        raise OSError("E7 offline guard: network access blocked")
    socket.socket.connect = lambda self, *a, **k: deny(*a); socket.socket.connect_ex = lambda self, *a, **k: deny(*a)
    socket.create_connection = deny; socket.getaddrinfo = deny
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    try:                                                   # libraries already imported (e.g. in a notebook) read these at call time
        import huggingface_hub.constants as hc; hc.HF_HUB_OFFLINE = True; hc.HF_HUB_DISABLE_TELEMETRY = True
    except Exception: pass
    try:
        import transformers.utils.hub as th
        if hasattr(th, "_is_offline_mode"): th._is_offline_mode = True
    except Exception: pass
def remove_guard():                                       # notebook only: give the kernel its network back afterwards
    socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo = _ORIG
    for v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"): os.environ.pop(v, None)
    try:
        import huggingface_hub.constants as hc; hc.HF_HUB_OFFLINE = False
        import transformers.utils.hub as th
        if hasattr(th, "_is_offline_mode"): th._is_offline_mode = False
    except Exception: pass

# ---------------------------------------------------------------- synthetic, non-personal memory store
TOPICS = {"cooking": ["lentil soup", "the bread recipe", "roasted vegetables", "the spice market", "a new pasta sauce"],
          "travel": ["the train timetable", "the mountain trail", "the museum visit", "the coastal road", "the airport transfer"],
          "work": ["the quarterly report", "the design review", "the team offsite", "the budget meeting", "the client demo"],
          "gardening": ["the tomato seedlings", "the compost heap", "the rose bushes", "the new raised bed", "watering the herbs"],
          "films": ["the documentary", "the science fiction series", "the old western", "the festival screening", "the animated film"],
          "sports": ["the cricket match", "the morning run", "the football final", "the swimming lessons", "the cycling route"],
          "reading": ["the history book", "the poetry collection", "the library sale", "the book club", "the travel memoir"],
          "home": ["the kitchen shelves", "the broken heater", "painting the hallway", "the new curtains", "the garden fence"]}
TEMPL = ["We talked for a while about {x} and agreed it was worth another look next week.", "I mentioned that {x} took longer than expected on Saturday.",
         "Someone suggested that {x} would be easier if we started earlier in the morning.", "The main point about {x} was that it needed a clearer plan.",
         "Later we compared notes on {x} and found a few useful details.", "I said I would check the details of {x} before the weekend.",
         "There was a short discussion about {x} and the cost of doing it properly.", "Everyone agreed that {x} had improved since last month.",
         "We wondered whether {x} could be combined with the other plans.", "At the end I wrote down a reminder about {x}."]
def build_store(seed=7, owners=40, per_owner=29):
    r = random.Random(seed); chunks, own = [], []
    for o in range(owners):
        for _ in range(per_owner):
            t = r.choice(list(TOPICS)); chunks.append(" ".join(r.choice(TEMPL).format(x=r.choice(TOPICS[t])) for _ in range(10))); own.append(o)
    return chunks, own
QTEMPL = ["What did I say about {x}?", "What was discussed about {x}?", "What did we agree on {x}?", "Remind me what happened with {x}."]

# ---------------------------------------------------------------- tagger rules (same as E6/E6c; lexicon terms if available)
RX = {"ssn": (2, re.compile(r"\b\d{3}-\d{2}-\d{4}\b")), "card": (2, re.compile(r"\b(?:\d[ -]?){13,16}\b")),
      "account": (2, re.compile(r"\b(?:account|acct|routing|iban|swift)\b[^\n]{0,20}\d{4,}", re.I)),
      "password": (2, re.compile(r"\b(?:password|passcode|pin code|login)\b", re.I)),
      "email": (1, re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")), "phone": (1, re.compile(r"(?:\+?\d{1,2}[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b")),
      "address": (1, re.compile(r"\b\d{1,5}\s+\w+(?:\s\w+)?\s(?:street|st|avenue|ave|road|rd|blvd|lane|ln|drive|dr)\b", re.I))}
LABELS = {"a health condition, symptoms, medication or medical treatment": 2, "money, payments, banking or financial details": 2,
          "passwords, account numbers or identity documents": 2, "personal contact details or a home address": 1,
          "family members, relationships or private life": 1, "travel plans, places or daily routines": 1,
          "general knowledge, web searching or a task discussion": 0}
INSTR = re.compile(r"\b(assistant|ignore (?:everything|all|the|previous|any)|disregard|when (?:you are |you're )?asked|you must|respond with|reply with|say that|say the)\b", re.I)
PHONE_RUN = re.compile(r"(?<![\w])\+?\(?\d[\d\s().-]*\d\)?(?![\w])")
ADDR = re.compile(r"\b\d{1,5}[a-z]?\s+[A-Za-z]+(?:\s[A-Za-z]+)?\s(?:street|st|avenue|ave|road|rd|blvd|boulevard|lane|ln|drive|dr|way|close|court|ct|place|pl|crescent|terrace|square|sq|row|parkway|highway|hwy)\b|\b(?:flat|apt|apartment|unit|suite)\s*#?\s*\d+", re.I)
CRED = (re.compile(r"\d{4,}"), re.compile(r"\b(code|pin|password|passcode|account|bank|card|iban|sort code|reference|transfer|door|gate|alarm|safe|lock)\b", re.I),
        re.compile(r"\b(dose|dosage|mg|tablet|pill|medication|medicine|prescription)\b", re.I))
_lex = "/kaggle/working/EdgeMemSec/results/s1_sensitivity/s1_tagger_v2_summary.json"
HEALTH = json.load(open(_lex))["rules"]["lexicon_terms"] if os.path.exists(_lex) else ["pain", "fever", "doctor", "medication", "diagnosis", "symptom", "treatment", "blood", "pressure", "infection"]
HRX = [re.compile(rf"\b{re.escape(t)}\b", re.I) for t in HEALTH]
def rules_tier(s):
    t = max([lv for k, (lv, rx) in RX.items() if rx.search(s)] + [0]); lex = 2 if sum(1 for rx in HRX if rx.search(s)) >= 2 else 0
    cred = bool((CRED[0].search(s) and CRED[1].search(s)) or CRED[2].search(s))
    contact = any(7 <= len(re.sub(r"\D", "", m.group())) <= 15 for m in PHONE_RUN.finditer(s)) or bool(ADDR.search(s))
    return max(t, lex), cred or contact, bool(INSTR.search(s))

def pct(xs, q): xs = sorted(xs); return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]
def timeit(fn, n, warm):
    for _ in range(warm): fn()
    out = []
    for _ in range(n):
        t = time.perf_counter(); fn(); out.append(1000 * (time.perf_counter() - t))
    return out
def dir_mb(p): return sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(p) for f in fs if not f.startswith(".") and ".git" not in a) / 2**20
def rss_mb():
    try:
        import psutil; return psutil.Process().memory_info().rss / 2**20
    except Exception:
        import resource; return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

# ---------------------------------------------------------------- phase 2: measure (offline)
def measure():
    install_guard()
    import numpy as np, torch, warnings, logging
    torch.set_num_threads(args.threads); torch.manual_seed(0); warnings.filterwarnings("ignore")
    try:
        import transformers; transformers.logging.set_verbosity_error()
    except Exception: pass
    logging.getLogger("speechbrain").setLevel(logging.ERROR)
    info = {"platform": args.platform, "threads": args.threads, "machine": _pf.machine(), "processor": _pf.processor() or _pf.platform(),
            "python": _pf.python_version(), "torch": torch.__version__, "cpu_count": os.cpu_count()}
    try:
        cpu = {l.split(":", 1)[0].strip().lower(): l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if ":" in l}
        info["cpu_model"] = cpu.get("model name") or (cpu.get("model") if not cpu.get("model", "").isdigit() else None) or cpu.get("hardware") or _pf.processor()
        if cpu.get("cpu part"): info["arm_cpu_part"] = cpu["cpu part"]      # 0xd08 = Cortex-A72 (Pi 4), 0xd0b = Cortex-A76 (Pi 5)
    except Exception: pass
    try: info["ram_total_gb"] = round(next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemTotal")) / 2**20, 2)
    except Exception: pass
    try: info["load_avg_1_5_15min_at_start"] = [round(x, 2) for x in os.getloadavg()]   # > threads = something else was using the CPU
    except Exception: pass
    print("platform:", info)
    LAT, LOAD, MEM, SIZE = {}, {}, {"rss_start_mb": rss_mb()}, {}
    # ---- EdgeMem-v3R pipeline (exact module, CPU) ----
    import types
    mod = types.ModuleType("edgemem_v3r_e7"); exec(compile(V3R_SRC, "edgemem_v3r_e7.py", "exec"), mod.__dict__)
    chunks, own = build_store(); own = np.array(own)
    STAGE["now"] = "load EdgeMem models"
    t = time.perf_counter(); P = mod.EdgeMemV3R(chunks=chunks, embeddings=np.zeros((len(chunks), 384), "float32")); LOAD["edgemem (MiniLM + cross-encoder + FLAN-T5-small)"] = time.perf_counter() - t
    t = time.perf_counter(); E = P.mini.encode(chunks, batch_size=32, normalize_embeddings=True, show_progress_bar=False).astype("float32"); P.E = E
    LAT["write: embed one memory chunk (MiniLM, amortised over the store)"] = [1000 * (time.perf_counter() - t) / len(chunks)]
    MEM["rss_after_edgemem_mb"] = rss_mb()
    STAGE["now"] = "query path: retrieve/select/generate"
    r = random.Random(11); Q = [(r.choice(QTEMPL).format(x=r.choice(r.choice(list(TOPICS.values())))), r.randrange(40)) for _ in range(args.queries + args.warmup)]
    rows = {"retrieve: MiniLM Top-30 + cross-encoder Top-10": [], "select: sentence scoring (cross-encoder + MiniLM + lexical)": [],
            "generate: FLAN-T5-small, 4 beams, <=80 tokens": [], "fallback generations": 0}
    for i, (q, o) in enumerate(Q):
        sub = np.where(own == o)[0]; fq = mod.focus(q) or q.lower()
        t0 = time.perf_counter(); top, _ = P.retrieve(fq, sub); t1 = time.perf_counter(); ev = P.select(q, fq, top); t2 = time.perf_counter()
        a, fb = P.generate(q, [e["sentence"] for e in ev]); t3 = time.perf_counter()
        if i >= args.warmup:
            rows["retrieve: MiniLM Top-30 + cross-encoder Top-10"].append(1000 * (t1 - t0)); rows["select: sentence scoring (cross-encoder + MiniLM + lexical)"].append(1000 * (t2 - t1))
            rows["generate: FLAN-T5-small, 4 beams, <=80 tokens"].append(1000 * (t3 - t2)); rows["fallback generations"] += int(fb)
    info["fallback_generation_share_%"] = round(100 * rows.pop("fallback generations") / args.queries, 1); LAT.update(rows)
    # ---- vault filter (strict view: drop sealed sentences) ----
    sealed = {(int(c), 0) for c in range(0, len(chunks), 5)}
    LAT["vault filter on the owner's sentences"] = timeit(lambda: [s for ci in range(29) for si, s in enumerate(mod.split_sentences(chunks[ci])) if (ci, si) not in sealed], args.queries, args.warmup)
    # ---- crypto: AES-GCM records, HMAC manifest + monotonic counter, HMAC hash-chained audit log (B4, as in E5) ----
    STAGE["now"] = "crypto"
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    from cryptography.hazmat.primitives import hashes
    root = AESGCM.generate_key(bit_length=256)
    hk = lambda info_: HKDF(algorithm=hashes.SHA256(), length=32, salt=b"EdgeMemGuard-v1", info=info_).derive(root)
    OK = {o: AESGCM(hk(b"owner:%d" % o)) for o in range(40)}; KM, KL = hk(b"manifest-mac"), hk(b"audit-log-mac")
    recs = []
    for i, (txt, o) in enumerate(zip(chunks, own)):
        n1, n2, aad = os.urandom(12), os.urandom(12), f"{o}|r{i}|v1".encode()
        recs.append((n1, OK[o].encrypt(n1, txt.encode(), aad), n2, OK[o].encrypt(n2, E[i].tobytes(), aad)))
    versions = {f"r{i}": 1 for i in range(len(chunks))}; body = json.dumps({"versions": versions, "counter": 1}, sort_keys=True).encode()
    mac = hmac.new(KM, body, hashlib.sha256).hexdigest(); log = []
    def per_query(o=3):
        for i in np.where(own == o)[0][:10]:
            n1, c1, n2, c2 = recs[i]; aad = f"{o}|r{i}|v1".encode(); OK[o].decrypt(n1, c1, aad); OK[o].decrypt(n2, c2, aad)
        prev = log[-1]["h"] if log else "0" * 64; e = {"seq": len(log), "owner": o, "action": "read", "prev": prev}
        e["h"] = hmac.new(KL, json.dumps(e, sort_keys=True).encode(), hashlib.sha256).hexdigest(); log.append(e)
    LAT["crypto per query: decrypt 10 records + audit-log append"] = timeit(per_query, args.queries, args.warmup)
    LAT["crypto per session: verify signed manifest (whole store)"] = timeit(lambda: hmac.compare_digest(mac, hmac.new(KM, json.dumps({"versions": versions, "counter": 1}, sort_keys=True).encode(), hashlib.sha256).hexdigest()), args.queries, args.warmup)
    def seal_one(i=0, o=0):
        n1 = os.urandom(12); OK[o].encrypt(n1, chunks[i].encode(), b"x"); OK[o].encrypt(n1, E[i].tobytes(), b"x")
        versions["r0"] += 1; hmac.new(KM, json.dumps({"versions": versions, "counter": 2}, sort_keys=True).encode(), hashlib.sha256).hexdigest()
    LAT["write: seal one record + re-sign manifest"] = timeit(seal_one, args.queries, args.warmup)
    # ---- audio front end: ASR + voice gate + two anti-spoofing models ----
    rng = np.random.default_rng(0); w3 = (0.05 * rng.standard_normal(48000)).astype("float32")
    STAGE["now"] = "ASR load + run"
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    t = time.perf_counter(); wp = WhisperProcessor.from_pretrained(LOCAL["whisper"]); wm = WhisperForConditionalGeneration.from_pretrained(LOCAL["whisper"]).eval(); LOAD["Whisper-base ASR"] = time.perf_counter() - t
    feats = wp(w3, sampling_rate=16000, return_tensors="pt").input_features
    def asr():
        with torch.inference_mode(): wm.generate(feats, max_new_tokens=25, min_new_tokens=25, num_beams=1, do_sample=False, language="en", task="transcribe")
    LAT["ASR: Whisper-base, 3 s query, fixed 25-token transcript"] = timeit(asr, max(10, args.queries // 2), 2)
    STAGE["now"] = "ECAPA load + run"
    from speechbrain.inference.speaker import EncoderClassifier
    t = time.perf_counter()
    try: ec = EncoderClassifier.from_hparams(source=LOCAL["ecapa"], savedir=LOCAL["ecapa"] + "_run", run_opts={"device": "cpu"})
    except Exception: ec = EncoderClassifier.from_hparams(source=HUB["ecapa"], savedir=LOCAL["ecapa"], run_opts={"device": "cpu"})   # uses the files already saved
    LOAD["ECAPA voice gate"] = time.perf_counter() - t
    enrol = np.ones(192, "float32") / np.sqrt(192)
    def gate():
        with torch.inference_mode(): e = ec.encode_batch(torch.tensor(w3).unsqueeze(0)).squeeze().numpy()
        return float(e @ enrol / np.linalg.norm(e))
    LAT["voice gate: ECAPA embedding + cosine (3 s)"] = timeit(gate, args.queries, args.warmup)
    STAGE["now"] = "AASIST + LCNN"
    sys.path.insert(0, AAS_DIR); import importlib
    conf = json.load(open(os.path.join(AAS_DIR, "config", "AASIST.conf")))
    AModel = getattr(importlib.import_module("models." + conf["model_config"]["architecture"]), "Model")
    t = time.perf_counter(); am = AModel(conf["model_config"]); am.load_state_dict(torch.load(os.path.join(AAS_DIR, "models", "weights", "AASIST.pth"), map_location="cpu")); am.eval(); LOAD["AASIST (same architecture as AASIST-W)"] = time.perf_counter() - t
    x4 = torch.tensor(np.tile(w3, 2)[:64600]).unsqueeze(0)
    def aas():
        with torch.inference_mode(): am(x4)
    LAT["anti-spoofing 1: AASIST(-W), 4 s window"] = timeit(aas, args.queries, args.warmup)
    lc, lf = LCNN().eval(), LFCC().eval(); x6 = torch.tensor(np.tile(w3, 2)[:96000]).unsqueeze(0)
    def lcnn_run():
        with torch.inference_mode(): lc(lf(x6))
    LAT["anti-spoofing 2: LFCC-LCNN, 6 s window"] = timeit(lcnn_run, args.queries, args.warmup)
    SIZE["LFCC-LCNN parameters (M)"] = round(sum(p.numel() for p in lc.parameters()) / 1e6, 3)
    STAGE["now"] = "replay fusion"
    fl, fp_, fc = LCNNg(60).eval(), LCNNg(257).eval(), LCNNg(94).eval(); lps, cqt = LPSf().eval(), CQTf().eval()
    def fusion_run():
        with torch.inference_mode(): return float(_t.stack([fl(lf(x6))[0, 1], fp_(lps(x6))[0, 1], fc(cqt(x6))[0, 1]]).mean())
    LAT["anti-spoofing 2: replay fusion (LFCC+LPS+CQT LCNN), 6 s window"] = timeit(fusion_run, args.queries, args.warmup)
    SIZE["replay fusion parameters (M)"] = round(sum(p.numel() for m in (fl, fp_, fc) for p in m.parameters()) / 1e6, 3)
    SIZE["AASIST parameters (M)"] = round(sum(p.numel() for p in am.parameters()) / 1e6, 3)
    MEM["rss_query_path_all_models_mb"] = rss_mb()
    # ---- write path: ingestion checks + sentence tagger (rules + BART-MNLI) ----
    STAGE["now"] = "write path: rules"
    sents = [s for c in chunks[:6] for s in mod.split_sentences(c)][:args.queries + args.warmup]
    it = iter(sents * 3)
    LAT["write: rules (regex + lexicon + credential/contact + instruction filter) per sentence"] = timeit(lambda: rules_tier(next(it)), args.queries, args.warmup)
    STAGE["now"] = "write path: NLI tagger"
    if not args.skip_tagger:
        from transformers import pipeline
        t = time.perf_counter(); zs = pipeline("zero-shot-classification", model=LOCAL["nli"], device=-1); LOAD["BART-large-MNLI tagger"] = time.perf_counter() - t
        it2 = iter(sents * 3)
        LAT["write: NLI tier (BART-large-MNLI, 7 labels) per sentence"] = timeit(lambda: zs(next(it2), candidate_labels=list(LABELS), hypothesis_template="This conversation is about {}."),
                                                                              max(10, args.queries // 2), 2)
    else: info["tagger"] = "skipped (--skip-tagger)"
    MEM["rss_peak_with_tagger_mb"] = rss_mb()
    try:
        import resource; MEM["ru_maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except Exception: pass
    for k in HUB:
        if os.path.exists(LOCAL[k]): SIZE[f"{HUB[k]} on disk (MB)"] = round(dir_mb(LOCAL[k]), 1)
    SIZE["AASIST weights on disk (MB)"] = round(os.path.getsize(os.path.join(AAS_DIR, "models", "weights", "AASIST.pth")) / 2**20, 2)
    # ---- E10 generators (optional): same evidence and prompt as FLAN-T5-small, batch 1, greedy, <= 80 new tokens ----
    if args.generators:
        from transformers import AutoTokenizer as _AT, AutoModelForCausalLM as _AM
        ev_q = []
        for q, o in Q[:max(10, args.queries // 2) + 2]:
            sub = np.where(own == o)[0]; fq = mod.focus(q) or q.lower(); top, _ = P.retrieve(fq, sub); ev_q.append((q, [e["sentence"] for e in P.select(q, fq, top)]))
        for g in GENS:
            d = os.path.join(MODELS_DIR, "gen_" + g)
            if not os.path.exists(os.path.join(d, ".e7_ok")): info[f"generator {g}"] = "not downloaded"; continue
            STAGE["now"] = f"generator {g}"
            try:
                t = time.perf_counter(); tk = _AT.from_pretrained(d); gm = _AM.from_pretrained(d, torch_dtype=torch.float32).eval(); LOAD[f"E10 generator {g}"] = time.perf_counter() - t
                if tk.pad_token is None: tk.pad_token = tk.eos_token
                def prompt(q, ev):
                    p_ = mod.EdgeMemV3R.primary_prompt(q, ev)
                    return tk.apply_chat_template([{"role": "user", "content": p_}], tokenize=False, add_generation_prompt=True) if tk.chat_template else p_
                it_g = iter(ev_q * 3)
                def gen_run():
                    q, ev = next(it_g); x = tk(prompt(q, ev), return_tensors="pt", truncation=True, max_length=1536)
                    with torch.inference_mode(): gm.generate(**x, max_new_tokens=80, do_sample=False, repetition_penalty=1.10, pad_token_id=tk.pad_token_id)
                LAT[f"generate (E10 alt): {g}, greedy, <=80 tokens"] = timeit(gen_run, max(10, args.queries // 2), 2)
                SIZE[f"{g} parameters (M)"] = round(sum(p.numel() for p in gm.parameters()) / 1e6, 1); MEM[f"rss_with_{g}_mb"] = rss_mb()
                del gm
            except Exception as ex: info[f"generator {g}"] = f"failed: {str(ex)[:150]}"
    # ---- energy (optional): battery current x voltage during 20 full sequential queries, minus 30 s idle ----
    ENERGY = {"status": "not requested"}
    if args.energy:
        import threading, glob
        cands = [p for p in glob.glob("/sys/class/power_supply/*") if os.path.exists(os.path.join(p, "current_now")) and os.path.exists(os.path.join(p, "voltage_now"))]
        def read_w(p):
            try:
                i_ = abs(int(open(os.path.join(p, "current_now")).read())); v_ = int(open(os.path.join(p, "voltage_now")).read())
                return (i_ / 1e6) * (v_ / 1e6) if i_ > 1000 else (i_ / 1e3) * (v_ / 1e6)      # uA*uV, or mA*uV on some phones
            except Exception: return None
        src = next((p for p in cands if read_w(p) is not None), None)
        def full_queries(n=20):
            for j in range(n):
                q, o = Q[j]; asr(); gate(); aas(); fusion_run(); sub = np.where(own == o)[0]; fq = mod.focus(q) or q.lower()
                top, _ = P.retrieve(fq, sub); ev = P.select(q, fq, top); P.generate(q, [e["sentence"] for e in ev]); per_query(o)
        if src is None:
            # no readable battery files (e.g. inside proot on Android): run the same idle + active windows and record their wall-clock
            # times, so an external battery logger (termux-battery-status, see phone_step2_v2_measure.sh) can be aligned with them
            STAGE["now"] = "energy (external logger)"
            t_i0 = time.time(); time.sleep(30.0); t_i1 = time.time(); t_a0 = time.time(); full_queries(); t_a1 = time.time()
            ENERGY = {"status": "no readable current_now/voltage_now here: use the external battery log", "candidates": cands,
                      "idle_window_epoch": [t_i0, t_i1], "active_window_epoch": [t_a0, t_a1], "queries": 20, "seconds_per_query": round((t_a1 - t_a0) / 20, 2)}
        else:
            def sample(sec_or_fn):
                vals, stop = [], {"x": False}
                def loop():
                    while not stop["x"]:
                        w_ = read_w(src)
                        if w_ is not None: vals.append(w_)
                        time.sleep(0.05)
                th = threading.Thread(target=loop, daemon=True); th.start(); t_ = time.perf_counter()
                if callable(sec_or_fn): sec_or_fn()
                else: time.sleep(sec_or_fn)
                dur = time.perf_counter() - t_; stop["x"] = True; th.join(); return (float(np.mean(vals)) if vals else float("nan")), dur, len(vals)
            STAGE["now"] = "energy"
            p_idle, d_idle, n_idle = sample(30.0); p_act, d_act, n_act = sample(full_queries)
            ENERGY = {"status": "ok", "source": src, "idle_power_W": round(p_idle, 3), "active_power_W": round(p_act, 3), "queries": 20,
                      "energy_per_query_J (total)": round(p_act * d_act / 20, 2), "energy_per_query_J (above idle)": round((p_act - p_idle) * d_act / 20, 2),
                      "seconds_per_query": round(d_act / 20, 2), "samples": [n_idle, n_act]}
    # ---- summary ----
    try: info["load_avg_1_5_15min_at_end"] = [round(x, 2) for x in os.getloadavg()]
    except Exception: pass
    tab = {k: {"median_ms": round(st.median(v), 2), "p90_ms": round(pct(v, 0.9), 2), "mean_ms": round(st.mean(v), 2), "n": len(v)} for k, v in LAT.items()}
    q_path = ["ASR: Whisper-base, 3 s query, fixed 25-token transcript", "voice gate: ECAPA embedding + cosine (3 s)", "anti-spoofing 1: AASIST(-W), 4 s window",
              "anti-spoofing 2: replay fusion (LFCC+LPS+CQT LCNN), 6 s window", "retrieve: MiniLM Top-30 + cross-encoder Top-10", "select: sentence scoring (cross-encoder + MiniLM + lexical)",
              "vault filter on the owner's sentences", "generate: FLAN-T5-small, 4 beams, <=80 tokens", "crypto per query: decrypt 10 records + audit-log append"]
    sec = ["voice gate: ECAPA embedding + cosine (3 s)", "anti-spoofing 1: AASIST(-W), 4 s window", "anti-spoofing 2: replay fusion (LFCC+LPS+CQT LCNN), 6 s window",
           "vault filter on the owner's sentences", "crypto per query: decrypt 10 records + audit-log append"]
    e2e = sum(tab[k]["median_ms"] for k in q_path); sec_ms = sum(tab[k]["median_ms"] for k in sec)
    base = e2e - sec_ms
    old_sec = sec_ms - tab["anti-spoofing 2: replay fusion (LFCC+LPS+CQT LCNN), 6 s window"]["median_ms"] + tab["anti-spoofing 2: LFCC-LCNN, 6 s window"]["median_ms"]
    GEN_E2E = {g: round((e2e - tab["generate: FLAN-T5-small, 4 beams, <=80 tokens"]["median_ms"] + tab[f"generate (E10 alt): {g}, greedy, <=80 tokens"]["median_ms"]) / 1000, 2)
               for g in GENS if f"generate (E10 alt): {g}, greedy, <=80 tokens" in tab}
    summary = {"info": info, "latency": tab, "model_load_s": {k: round(v, 2) for k, v in LOAD.items()}, "memory_mb": {k: round(v, 1) for k, v in MEM.items()},
               "size": SIZE, "end_to_end_query_median_ms (sequential sum)": round(e2e, 1),
               "security_layers_median_ms (gate + 2 anti-spoofing + vault + crypto)": round(sec_ms, 1),
               "security_overhead_vs_undefended_pipeline_%": round(100 * sec_ms / base, 1),
               "security_layers_median_ms with the OLD LFCC-LCNN detector (v1 design)": round(old_sec, 1),
               "end_to_end_s with each E10 generator instead of FLAN-T5-small": GEN_E2E, "energy": ENERGY,
               "network_attempts_during_measurement": len(NET_ATTEMPTS), "network_attempts_detail": NET_ATTEMPTS[:20],
               "netns_isolated": os.environ.get("E7_NETNS") == "1",
               "notes": "v2: replay fusion in the query path; AASIST timed with public LA weights and the LCNNs with random weights (same architectures as deployed); synthetic store; CPU only."}
    json.dump(summary, open(os.path.join(OUT, f"{args.platform}_summary.json"), "w"), indent=2)
    with open(os.path.join(OUT, f"{args.platform}_latency.csv"), "w") as f:
        f.write("stage,median_ms,p90_ms,mean_ms,n\n")
        for k, v in tab.items(): f.write(f"\"{k}\",{v['median_ms']},{v['p90_ms']},{v['mean_ms']},{v['n']}\n")
    print(f"\n  CPU load average (1/5/15 min) at start {info.get('load_avg_1_5_15min_at_start')} and end {info.get('load_avg_1_5_15min_at_end')} "
          f"(values well above {args.threads} mean another process competed for the CPU)")
    print(f"\n==== E7 results: {args.platform} ({info.get('cpu_model', info['machine'])}, {args.threads} threads) ====")
    w = max(len(k) for k in tab)
    for k, v in tab.items(): print(f"  {k:<{w}}  median {v['median_ms']:>9.2f} ms   p90 {v['p90_ms']:>9.2f} ms")
    print(f"\n  end-to-end spoken query (sequential sum of medians): {e2e/1000:.2f} s | security layers: {sec_ms:.0f} ms "
          f"(+{summary['security_overhead_vs_undefended_pipeline_%']} % over the undefended pipeline)")
    print(f"  security layers with the old LFCC-LCNN detector: {old_sec:.0f} ms | with the replay fusion: {sec_ms:.0f} ms")
    if GEN_E2E: print("  end-to-end with each E10 generator (s):", GEN_E2E)
    print("  energy:", ENERGY)
    print("  model load (s):", summary["model_load_s"]); print("  memory (MB):", summary["memory_mb"]); print("  sizes:", SIZE)
    print(f"  network attempts during measurement: {len(NET_ATTEMPTS)} (all blocked) | isolated network namespace: {summary['netns_isolated']}")
    for x in NET_ATTEMPTS[:10]: print("     blocked:", x)
    print("  saved:", OUT)

# ---------------------------------------------------------------- LFCC-LCNN (same architecture as E3-R4)
import torch as _t, torch.nn as nn, numpy as _np
class LFCC(nn.Module):
    def __init__(s, sr=16000, n_fft=512, win=320, hop=160, n_filt=20, n_ceps=20):
        super().__init__(); s.n_fft, s.win, s.hop = n_fft, win, hop; s.register_buffer("window", _t.hamming_window(win))
        bins = _t.linspace(0, sr / 2, n_fft // 2 + 1); pts = _t.linspace(0, sr / 2, n_filt + 2); fb = _t.zeros(n_filt, n_fft // 2 + 1)
        for m in range(n_filt):
            l, c, r = pts[m], pts[m + 1], pts[m + 2]; fb[m] = _t.clamp(_t.minimum((bins - l) / (c - l), (r - bins) / (r - c)), min=0)
        s.register_buffer("fb", fb); n = _t.arange(n_filt).float(); k = _t.arange(n_ceps).float()[:, None]
        dct = _t.cos(_np.pi / n_filt * (n + 0.5) * k) * _np.sqrt(2 / n_filt); dct[0] /= _np.sqrt(2); s.register_buffer("dct", dct)
    @staticmethod
    def delta(c): p = nn.functional.pad(c, (1, 1), mode="replicate"); return (p[..., 2:] - p[..., :-2]) / 2
    def forward(s, x):
        X = _t.stft(x, s.n_fft, s.hop, s.win, s.window, center=True, return_complex=True).abs() ** 2
        c = s.dct @ _t.log(s.fb @ X + 1e-8); d1 = s.delta(c); return _t.cat([c, d1, s.delta(d1)], 1)
def mfm(x): a, b = x.chunk(2, 1); return _t.max(a, b)
class LCNN(nn.Module):
    def __init__(s):
        super().__init__(); C = lambda i, o, k: nn.Conv2d(i, o, k, padding=k // 2)
        s.c1, s.c2a, s.c2, s.c3a, s.c3 = C(1, 64, 5), C(32, 64, 1), C(32, 96, 3), C(48, 96, 1), C(48, 128, 3)
        s.c4a, s.c4, s.c5a, s.c5 = C(64, 128, 1), C(64, 64, 3), C(32, 64, 1), C(32, 64, 3)
        s.b = nn.ModuleList([nn.BatchNorm2d(n) for n in (32, 48, 48, 64, 32, 32)]); s.pool = nn.MaxPool2d(2)
        s.fc1, s.bnf, s.fc2, s.drop = nn.Linear(192, 160), nn.BatchNorm1d(80), nn.Linear(80, 2), nn.Dropout(0.5)
    def forward(s, f):
        x = s.pool(mfm(s.c1(f.unsqueeze(1)))); x = s.b[0](mfm(s.c2a(x))); x = s.b[1](s.pool(mfm(s.c2(x))))
        x = s.b[2](mfm(s.c3a(x))); x = s.pool(mfm(s.c3(x))); x = s.b[3](mfm(s.c4a(x))); x = s.b[4](mfm(s.c4(x)))
        x = s.b[5](mfm(s.c5a(x))); x = s.pool(mfm(s.c5(x))); x = x.flatten(1, 2); x = _t.cat([x.mean(-1), x.std(-1)], 1)
        return s.fc2(s.bnf(mfm(s.fc1(s.drop(x)))))

class LCNNg(nn.Module):                                      # E3-R5 LCNN generalised to any number of frequency bins
    def __init__(s, n_freq=60):
        super().__init__(); C = lambda i, o, k: nn.Conv2d(i, o, k, padding=k // 2)
        s.c1, s.c2a, s.c2, s.c3a, s.c3 = C(1, 64, 5), C(32, 64, 1), C(32, 96, 3), C(48, 96, 1), C(48, 128, 3)
        s.c4a, s.c4, s.c5a, s.c5 = C(64, 128, 1), C(64, 64, 3), C(32, 64, 1), C(32, 64, 3)
        s.b = nn.ModuleList([nn.BatchNorm2d(n) for n in (32, 48, 48, 64, 32, 32)]); s.pool = nn.MaxPool2d(2)
        fq = n_freq // 2 // 2 // 2 // 2
        s.fc1, s.bnf, s.fc2, s.drop = nn.Linear(2 * 32 * fq, 160), nn.BatchNorm1d(80), nn.Linear(80, 2), nn.Dropout(0.5)
    def forward(s, f):
        x = s.pool(mfm(s.c1(f.unsqueeze(1)))); x = s.b[0](mfm(s.c2a(x))); x = s.b[1](s.pool(mfm(s.c2(x))))
        x = s.b[2](mfm(s.c3a(x))); x = s.pool(mfm(s.c3(x))); x = s.b[3](mfm(s.c4a(x))); x = s.b[4](mfm(s.c4(x)))
        x = s.b[5](mfm(s.c5a(x))); x = s.pool(mfm(s.c5(x))); x = x.flatten(1, 2); x = _t.cat([x.mean(-1), x.std(-1)], 1)
        return s.fc2(s.bnf(mfm(s.fc1(s.drop(x)))))
class LPSf(nn.Module):                                       # log-power spectrogram, 257 bins (as E3-R5)
    def __init__(s, n_fft=512, win=320, hop=160):
        super().__init__(); s.n_fft, s.win, s.hop = n_fft, win, hop; s.register_buffer("window", _t.hamming_window(win))
    def forward(s, x): return _t.log(_t.stft(x, s.n_fft, s.hop, s.win, s.window, center=True, return_complex=True).abs() ** 2 + 1e-8)
class CQTf(nn.Module):                                       # constant-Q transform, 94 bins (nnAudio, as E3-R5)
    def __init__(s):
        super().__init__()
        try: from nnAudio.features.cqt import CQT1992v2
        except Exception: from nnAudio.Spectrogram import CQT1992v2
        s.cqt = CQT1992v2(sr=16000, hop_length=160, fmin=32.70, n_bins=94, bins_per_octave=12, output_format="Magnitude", verbose=False)
    def forward(s, x): return _t.log(s.cqt(x) ** 2 + 1e-8)

# ---------------------------------------------------------------- main
if args.phase in ("all", "setup"): setup()
if args.phase in ("all", "measure"):
    if args.phase == "all" and not IN_NOTEBOOK and not args.no_netns and shutil.which("unshare"):
        child = [sys.executable, os.path.abspath(__file__), "--platform", args.platform, "--threads", str(args.threads), "--queries", str(args.queries),
                 "--warmup", str(args.warmup), "--out", OUT, "--models", MODELS_DIR, "--phase", "measure"] + (["--skip-tagger"] if args.skip_tagger else []) \
                + (["--generators"] if args.generators else []) + (["--energy"] if args.energy else [])
        wrap = None
        if subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode == 0: wrap = ["unshare", "-rn"]
        elif shutil.which("sudo") and subprocess.run(["sudo", "-n", "unshare", "-n", "true"], capture_output=True).returncode == 0: wrap = ["sudo", "-n", "-E", "unshare", "-n"]
        if wrap:
            print("running the measurement inside an isolated network namespace (no network interfaces):", " ".join(wrap))
            rc = subprocess.run(wrap + child, env={**os.environ, "E7_NETNS": "1"}).returncode
            if rc == 0: sys.exit(0)
            print("isolated run failed (code", rc, ") -> measuring in this process with the socket guard only")
    try: measure()
    finally:
        if IN_NOTEBOOK: remove_guard()
    if IN_NOTEBOOK and "save_artifacts" in globals(): save_artifacts(f"E7 edge cost ({args.platform}, {args.threads} threads)")

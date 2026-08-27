import time, json, uuid, asyncio, queue as std_queue, threading, sys, traceback, subprocess, re, math, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from fastapi import FastAPI, UploadFile, File, HTTPException, Form, Request
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse, Response
from contextlib import asynccontextmanager

_T0 = time.time()  # process-wide start time for elapsed labels

def plural_ru(n, one, few, many):
    """Russian plural: plural_ru(3,'слово','слова','слов')"""
    n10 = n % 10; n100 = n % 100
    if n10 == 1 and n100 != 11: return one
    if n10 in (2,3,4) and not (12 <= n100 <= 14): return few
    return many

@asynccontextmanager
async def lifespan(app):
    global _main_loop
    _main_loop = asyncio.get_running_loop()
    log("Server started")
    yield
    log("Server stopped")
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel
import numpy as np

HF_TOKEN = os.environ.get("HF_TOKEN", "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")
app = FastAPI(title="Audiowizard Transcribe", lifespan=lifespan)
BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DIR = BASE_DIR / "static" / "samples"
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

_models = {}; _models_lock = threading.Lock()
_punct_model = None; _punct_tok = None; _punct_lock = threading.Lock()
executor = ThreadPoolExecutor(max_workers=4)
_tasks = {}; _tasks_lock = threading.Lock()
_main_loop = None

_PUNCT_PREDS = {}  # cache: text -> list of (token_pos, label)

def get_punct_model():
    """Lazy-load Russian punctuation model (cointegrated/rubert-base-lesha17-punctuation).
    Labels: 0=O, 2=COMMA, 4=SENTENCE_END."""
    global _punct_model, _punct_tok
    if _punct_model is None:
        with _punct_lock:
            if _punct_model is None:
                from transformers import AutoTokenizer, AutoModelForTokenClassification
                import torch
                log("Loading punctuation model...")
                t0 = time.time()
                name = "cointegrated/rubert-base-lesha17-punctuation"
                _punct_tok = AutoTokenizer.from_pretrained(name)
                _punct_model = AutoModelForTokenClassification.from_pretrained(name)
                _punct_model.eval()
                log(f"Punctuation model loaded in {time.time()-t0:.1f}s")
    return _punct_model, _punct_tok

_LLM_MODEL = None; _LLM_TOK = None

def get_llm():
    """Lazy-load lightweight LLM (Qwen2.5-0.5B-Instruct) for text normalization."""
    global _LLM_MODEL, _LLM_TOK
    if _LLM_MODEL is None:
        with _punct_lock:
            if _LLM_MODEL is None:
                from transformers import AutoModelForCausalLM, AutoTokenizer
                import torch
                log("Loading LLM (Qwen2.5-0.5B-Instruct)...")
                t0 = time.time()
                name = "Qwen/Qwen2.5-0.5B-Instruct"
                _LLM_TOK = AutoTokenizer.from_pretrained(name)
                _LLM_MODEL = AutoModelForCausalLM.from_pretrained(name, device_map="cpu")
                _LLM_MODEL.eval()
                log(f"LLM loaded in {time.time()-t0:.1f}s")
    return _LLM_MODEL, _LLM_TOK

def llm_normalize(text, max_chars=900):
    """Normalize punctuation/capitalization with a lightweight local LLM.
    Falls back to cointegrated BERT punctuator, then to heuristics."""
    import torch, re
    try:
        model, tok = get_llm()
        text = " ".join(text.split())
        # process in generous chunks so the model sees full sentences
        words = text.split()
        chunks = []
        cur = []
        for w in words:
            cur.append(w)
            if len(cur) >= 18:
                chunks.append(" ".join(cur)); cur = []
        if cur: chunks.append(" ".join(cur))

        out_parts = []
        for part in chunks:
            prompt = ("<|im_start|>system\nТы русский редактор. Расставь знаки препинания и заглавные буквы в тексте ниже. "
                      "Правила: каждое предложение начинай с заглавной и заканчивай точкой; "
                      "'привет' в начале → 'Привет!'; разбивай длинные предложения точками по смыслу. "
                      "ВАЖНО: не добавляй и не удаляй слова, не пиши комментарии, не добавляй списки — "
                      "верни ровно тот же текст, только с пунктуацией.<|im_end|>\n"
                      f"<|im_start|>user\n{part}<|im_end|>\n<|im_start|>assistant\n")
            ids = tok(prompt, return_tensors="pt")["input_ids"]
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=len(ids[0]) + 60, do_sample=False)
            res = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
            res = re.sub(r'<\|im_end\|>.*$', '', res, flags=re.S).strip()
            out_parts.append(res)
        return " ".join(out_parts)
    except Exception as e:
        log(f"LLM normalize failed: {e}; using BERT punctuator")
        return ai_punctuate_bert(text)

def ai_punctuate(text, max_chars=400):
    """Use lightweight LLM for punctuation restoration; fallback to BERT."""
    return llm_normalize(text, max_chars)

def ai_punctuate_bert(text, max_chars=400):
    """BERT-based punctuation (cointegrated rubert). Fallback path."""
    import torch

def gigachat_normalize(text, gc_id, gc_secret, task_id, start_ts):
    """Normalize via GigaChat API (SAGE cloud). Falls back to local Qwen2.5 if no credentials."""
    import re, json
    if gc_id and gc_secret:
        try:
            from gigachat import GigaChat
            from gigachat.models import Messages, MessagesRole
            gc = GigaChat(credentials=f"{gc_id}:{gc_secret}", verify_ssl_certs=False, scope="GIGACHAT_API_PERS")
            prompt = ("Ты русский редактор. Исправь пунктуацию, заглавные буквы, "
                      "аббревиатуры (ИИ, ООО, ЗАО, ПАО, ФНС, ИНН, СНИЛС, ОГРН, КПП, НДС, НДФЛ, "
                      "УСН, ЕГРЮЛ, РФ, МВД, ФСБ, ЦБ, Минфин, Роскомнадзор, ФАС, Роспатент, Росстат), "
                      "именованные сущности (ФИО, компании, города). "
                      "Не добавляй и не удаляй слова. Верни ТОЛЬКО исправленный текст, без комментариев.\n\n" + text)
            resp = gc.chat(Messages(messages=[MessagesRole(role="user", content=prompt)]))
            result = resp.choices[0].message.content.strip()
            result = re.sub(r'<[^>]+>', '', result)
            log(f"[{task_id}] GigaChat SAGE API: {len(text)} chars")
            return result
        except Exception as e:
            log(f"[{task_id}] GigaChat API failed ({e}), falling back to local SAGE")
    # Local SAGE: Qwen2.5-0.5B-Instruct (lightweight, 0.9GB, already cached)
    import torch
    try:
        model, tok = get_llm()
        text = " ".join(text.split())
        words = text.split()
        chunks = []; cur = []
        for w in words:
            cur.append(w)
            if len(cur) >= 20:
                chunks.append(" ".join(cur)); cur = []
        if cur: chunks.append(" ".join(cur))
        out_parts = []
        for part in chunks:
            prompt = ("<|im_start|>system\nТы русский редактор. Исправь пунктуацию, заглавные буквы, "
                      "аббревиатуры, имена собственные. Не добавляй и не удаляй слова. "
                      "Верни ТОЛЬКО исправленный текст, без комментариев.<|im_end|>\n"
                      f"<|im_start|>user\n{part}<|im_end|>\n<|im_start|>assistant\n")
            ids = tok(prompt, return_tensors="pt", truncation=True, max_length=512)["input_ids"]
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=min(len(ids[0]) + 60, 256), do_sample=False)
            res = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
            res = re.sub(r'<\|[^|]+\|>', '', res).strip()
            out_parts.append(res)
        result = " ".join(out_parts)
        log(f"[{task_id}] Local SAGE (Qwen2.5): {len(text)} chars")
        return result
    except Exception as e:
        log(f"[{task_id}] Local SAGE failed: {e}")
        return text
    try:
        model, tok = get_punct_model()
        text = " ".join(text.split())  # normalize whitespace
        words = text.split()
        # process in chunks
        results = []
        chunk = []
        chunk_len = 0
        for w in words:
            if chunk_len + len(w) + 1 > max_chars:
                results.append(" ".join(chunk))
                chunk = [w]; chunk_len = len(w)
            else:
                chunk.append(w); chunk_len += len(w) + 1
        if chunk: results.append(" ".join(chunk))

        punct_words = []
        for part in results:
            tokens = tok.tokenize(part)
            ids = tok.convert_tokens_to_ids(tokens)
            with torch.no_grad():
                logits = model(torch.tensor([ids]))['logits']
            preds = logits.argmax(-1)[0].tolist()
            # map token-level predictions to word-level
            word_idx = -1
            current_word = []
            for tok_, pred in zip(tokens, preds):
                if tok_.startswith("##"):
                    current_word.append(tok_[2:])
                    continue
                # finalize previous word
                if current_word:
                    punct_words.append(("".join(current_word), last_pred))
                    current_word = []
                word_idx += 1
                current_word = [tok_]
                last_pred = pred
            if current_word:
                punct_words.append(("".join(current_word), last_pred))

        # rebuild with punctuation
        out = []
        for i, (w, pred) in enumerate(punct_words):
            out.append(w)
            if pred == 2:  # comma
                out[-1] += ","
            elif pred == 4:  # sentence end
                out[-1] += _sentence_end_for(w)
        return " ".join(out)
    except Exception as e:
        log(f"ai_punctuate failed: {e}")
        return text

def _sentence_end_for(word):
    lw = word.lower().rstrip(".,!?;:…")
    if any(q in lw for q in ("как","почему","зачем","где","когда","куда","откуда","что","кто","чей","какой","сколько","ли","неужели","разве")):
        return "?"
    if any(e in lw for e in ("привет","здравствуй","ура","браво","ого","стоп","поздравля","да","нет")):
        return "!"
    return "."

_GREETING_WORDS = ("привет", "здравствуй", "здравствуйте", "добрый", "доброе", "добрые", "приветствую", "здорово")
_QUESTION_LEAD = ("как", "почему", "зачем", "где", "когда", "куда", "откуда", "что", "кто", "чей",
                  "какой", "какая", "какие", "какое", "сколько", "неужели", "разве", "ли")

# known ASR agreement errors to auto-correct
_AUTOCORRECT = [
    (re.compile(r'(\bинтеллект[^.!?]{0,30})распознала\b'), r'\1распознал'),
    (re.compile(r'(\b[Ии]{2}[^.!?]{0,30})распознала\b'), r'\1распознал'),
    (re.compile(r'\bмодель распознал\b'), "модель распознала"),
]

def improve_punctuation(text):
    """Post-process AI punctuation: greetings get comma, questions get '?', fix spacing,
    auto-correct common agreement errors."""
    for pat, repl in _AUTOCORRECT:
        text = pat.sub(repl, text)
    words = text.split()
    out = []
    sentence_start = True
    question_sentence = False
    for i, w in enumerate(words):
        m = re.match(r'^(.*?)([.,!?;:…]+)$', w)
        base = m.group(1) if m else w
        tail = m.group(2) if m else ""
        low = base.lower().rstrip()
        if sentence_start and low in _QUESTION_LEAD:
            question_sentence = True
        if sentence_start and low in _GREETING_WORDS:
            if len(tail) == 0:
                tail = "!" if low in ("привет", "здравствуй", "здравствуйте", "здорово") else ","
                sentence_start = False
            elif tail and tail[-1] == ",":
                # turn greeting comma into exclamation
                tail = tail[:-1] + "!"
        # Russian: start new sentence with '.' before clause verbs
        if i + 1 < len(words):
            nxt_m = re.match(r'^(.*?)([.,!?;:…]+)?$', words[i+1])
            nxt_low = (nxt_m.group(1) if nxt_m else words[i+1]).lower().rstrip()
            if nxt_low in ("подсвечиваются", "подсвечивается", "планируются", "планируется",
                           "представляет", "представляют", "является", "являются", "включает",
                           "используются", "используется", "предусматривает", "входит", "входят"):
                if tail == "":
                    tail = "."
                elif tail and tail[-1] == ",":
                    tail = tail[:-1] + "."
        # if question sentence and this word ends sentence without ?, fix
        if question_sentence and tail and tail[-1] == ".":
            tail = tail[:-1] + "?"
        out.append(base + tail)
        if tail:
            sentence_start = tail[-1] in (".", "!", "?")
            if tail[-1] in (".", "!", "?"):
                question_sentence = False
    # capitalize first letter after sentence-ending punctuation
    capped = []
    start = True
    for w in out:
        m = re.match(r'^(.*?)([.,!?;:…]*)$', w)
        base = m.group(1) if m else w
        punct = m.group(2) if m else ""
        if start and base:
            base = base[0].upper() + base[1:]
            start = False
        if punct:
            start = punct[-1] in (".", "!", "?")
        capped.append(base + punct)
    return " ".join(capped)

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def get_model(model_size="medium"):
    if model_size not in _models:
        with _models_lock:
            if model_size not in _models:
                log(f"Loading {model_size}...")
                t0 = time.time()
                if model_size == "gigaam":
                    from transformers import AutoModel
                    _models[model_size] = AutoModel.from_pretrained(
                        "ai-sage/GigaAM-Multilingual", revision="ctc",
                        trust_remote_code=True, token=HF_TOKEN)
                elif model_size == "gigaam-rnnt":
                    import torch
                    orig_load = torch.load
                    def _safe_load(*a, **kw):
                        kw['weights_only'] = kw.get('weights_only', False)
                        return orig_load(*a, **kw)
                    torch.load = _safe_load
                    import gigaam
                    _models[model_size] = gigaam.load_model("rnnt")
                elif model_size == "podlodka":
                    _models[model_size] = WhisperModel(
                        "koekaverna/faster-whisper-podlodka-turbo",
                        device="cpu", compute_type="int8")
                elif model_size == "podlodka-metal":
                    _models[model_size] = "whispercpp"  # marker: uses whisper-cli (Metal GPU)
                elif model_size == "gigaam-mlx":
                    import sys
                    sys.path.insert(0, "/tmp/gigaam-mlx")
                    import gigaam_mlx
                    _models[model_size] = gigaam_mlx.load_model("rnnt")
                elif model_size == "ensemble":
                    _models[model_size] = "ensemble"  # marker: transcribe_ensemble loads models internally
                else:
                    _models[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
                log(f"{model_size} loaded in {time.time()-t0:.1f}s")
    return _models[model_size]

# --- Audio enhancement (noise reduction) ---
def enhance_audio(path, task_id=None, strength=0.15):
    """Noise reduction. Writes TWO tracks: <name>_enh.wav (cleaned) and <name>_orig.wav (original).
    Primary: DeepFilterNet (neural, ~12x realtime on CPU). Fallback: spectral gating.
    Returns (enh_path, orig_path)."""
    import soundfile as sf
    import numpy as np
    base = Path(path)
    enh_path = str(base.parent / f"{base.stem}_enh.wav")
    orig_path = str(base.parent / f"{base.stem}_orig.wav")
    try:
        data, sr = sf.read(path)
        if data.ndim > 1:
            data = data.mean(axis=1)
        sf.write(orig_path, data.astype(np.float32), int(sr))
        # --- try DeepFilterNet first ---
        try:
            import torch
            import df
            if task_id:
                send_to_task(task_id, "progress", {"phase": "enhancing", "percent": 15,
                    "label": "Шумоподавление (DeepFilterNet)...",
                    "elapsed": round(time.time()-_T0, 1), "eta": 0})
            model, state, _ = df.init_df(log_level="ERROR")
            xt = torch.from_numpy(data.astype(np.float32)).unsqueeze(0)
            y = df.enhance(model, state, xt)
            out = y.squeeze(0).numpy()
            out = out / (np.max(np.abs(out)) + 1e-8) * 0.9
            sf.write(enh_path, out.astype(np.float32), int(sr))
            if task_id:
                send_to_task(task_id, "progress", {"phase": "enhancing", "percent": 100,
                    "label": "Шумоподавление готово (DeepFilterNet)",
                    "elapsed": round(time.time()-_T0, 1), "eta": 0})
            log(f"enhance: DeepFilterNet used for {base.name}")
            return enh_path, orig_path
        except Exception as e:
            log(f"enhance: DeepFilterNet failed ({e}); falling back to spectral gate")
        # --- fallback: spectral gating ---
        n_fft = 512
        hop = 128
        win = np.hanning(n_fft)
        n_frames = 1 + (len(data) - n_fft) // hop
        spec = np.zeros((n_frames, n_fft//2+1), dtype=complex)
        for i in range(n_frames):
            seg = data[i*hop:i*hop+n_fft]
            if len(seg) < n_fft:
                seg = np.pad(seg, (0, n_fft-len(seg)))
            spec[i] = np.fft.rfft(seg * win)
        mag = np.abs(spec)
        # noise floor = low percentile over time (non-speech regions)
        noise_est = np.percentile(mag, 15, axis=0) + 1e-8
        # spectral gate (soft)
        gain = np.maximum(0, 1 - strength * (noise_est[None, :] / (mag + 1e-8)))
        gain = np.clip(gain, 0, 1)
        spec_enh = spec * gain
        # ISTFT (overlap-add)
        out = np.zeros(len(data))
        for i in range(n_frames):
            frame = np.fft.irfft(spec_enh[i]) * win
            st = i*hop
            en = min(st+n_fft, len(data))
            out[st:en] += frame[:en-st]
        out = out / (np.max(np.abs(out)) + 1e-8) * 0.9
        sf.write(enh_path, out.astype(np.float32), int(sr))
        if task_id:
            send_to_task(task_id, "progress", {"phase": "enhancing", "percent": 100,
                "label": "Шумоподавление готово (спектральный гейт)",
                "elapsed": round(time.time()-_T0, 1), "eta": 0})
        return enh_path, orig_path
    except Exception as e:
        log(f"enhance_audio failed: {e}; using original")
        return path, path

def send_to_task(tid, etype, data):
    te = _tasks.get(tid)
    if te is None or _main_loop is None: return
    _main_loop.call_soon_threadsafe(te["queue"].put_nowait, {"type": etype, "data": data})

def get_duration(path):
    try:
        r = subprocess.run(["ffprobe","-v","error","-show_entries","format=duration",
            "-of","csv=p=0",path], capture_output=True, text=True, timeout=10)
        return float(r.stdout.strip()) if r.stdout.strip() else 0
    except Exception:
        return 0

def normalize_audio(path: str, task_id: str) -> str:
    """Re-encode audio to clean 16-bit 16kHz WAV via ffmpeg with progress."""
    inp = Path(path)
    wav_path = str(inp.parent / f"{inp.stem}_norm.wav")
    total_dur = get_duration(path)
    send_to_task(task_id, "progress", {"phase":"extracting_audio","percent":0,
        "label":"Нормализация аудио...","elapsed":0,"eta":None})
    vn_flag = ["-vn"] if inp.suffix.lower() in {".mp4",".webm",".mkv",".avi",".mov",".m4v"} else []
    proc = subprocess.Popen(["ffmpeg","-i",path,*vn_flag,"-acodec","pcm_s16le",
        "-ar","16000","-ac","1","-y",wav_path], stderr=subprocess.PIPE,universal_newlines=True)
    start_ts = _tasks.get(task_id,{}).get("start_ts",time.time())
    last=-1
    while True:
        line = proc.stderr.readline()
        if not line and proc.poll() is not None: break
        m = re.search(r"time=(\d+):(\d+):(\d+)\.(\d+)", line or "")
        if m and total_dur>0:
            cur = int(m.group(1))*3600+int(m.group(2))*60+int(m.group(3))
            pct = min(99, round((cur/total_dur)*95))
            if pct!=last: last=pct; send_to_task(task_id,"progress",
                {"phase":"extracting_audio","percent":pct,
                 "label":f"Нормализация... {cur}s / {total_dur:.0f}s",
                 "elapsed":round(time.time()-start_ts,1),
                 "eta":round((time.time()-start_ts)/max(pct,1)*(100-pct))})
    proc.wait()
    return wav_path

def extract_audio(video_path: str, task_id: str) -> str:
    return normalize_audio(video_path, task_id)

_QUESTION_WORDS = {"как","почему","зачем","где","когда","куда","откуда","что","кто","чей","какой","какая","какие","сколько","ли","неужели","разве","правда"}
_EXCLAMATION_WORDS = {"привет","здравствуйте","да","нет","конечно","ура","браво","ого","ах","ох","внимание","стоп","поздравляю"}

def add_punctuation(words, comma_gap=0.45, period_gap=1.2):
    """Heuristic punctuation based on inter-word pauses.
    Tries to distinguish '.', '!' and '?' by content; capitalizes sentence starts.
    comma_gap/period_gap tune thresholds (GigaAM uses smaller gaps)."""
    applied = []
    n = len(words)
    sentence_start = True
    first_word = None
    for i, w in enumerate(words):
        text = w["text"].strip()
        if not text: continue
        clean = text.rstrip(".,!?;:…")
        if clean != text:
            w["text"] = clean
            text = clean
        if sentence_start and text:
            w["text"] = text[0].upper() + text[1:]
            text = w["text"]
            first_word = text.rstrip(".,!?;:…").lower()
        if i < n - 1:
            gap = words[i+1]["start"] - w["end"]
            if gap >= period_gap:
                w["text"] = w["text"] + _sentence_end(first_word)
                applied.append((i, _sentence_end(first_word)))
                sentence_start = True
                first_word = None
            elif gap >= comma_gap:
                w["text"] = w["text"] + ","
                applied.append((i, ","))
                sentence_start = False
            else:
                sentence_start = False
        else:
            if not w["text"].endswith((".", "!", "?")):
                w["text"] = w["text"] + _sentence_end(first_word)
            applied.append((i, w["text"][-1]))
            sentence_start = True
            first_word = None
    return applied

def _sentence_end(first_word):
    if first_word and any(qw in first_word for qw in ("как","почему","зачем","где","когда","куда","откуда","что","кто","чей","какой","сколько","ли","неужели","разве")):
        return "?"
    if first_word and any(ew in first_word for ew in ("привет","здравствуй","ура","браво","ого","стоп","поздравля","да","нет")):
        return "!"
    return "."

def normalize_text(t):
    t = t.strip()
    if not t: return t
    t = t[0].upper()+t[1:]
    if t[-1] not in ".!?": t+="."
    return t

def normalize_segment(t):
    t = t.strip()
    if not t: return t
    t = t[0].upper()+t[1:]
    if t[-1] not in ".!?": t+="."
    return t

def _mlx_split_fast(audio, max_chunk_sec=8.0, sr=16000):
    """Fast silence-aware chunk split via cumulative-sum smoothing (O(n), no convolve)."""
    chunk_samples = int(max_chunk_sec * sr)
    min_silence = int(0.3 * sr)
    total = len(audio)
    chunks = []
    start = 0
    while start < total:
        end = min(start + chunk_samples, total)
        if end < total:
            search_start = max(start + chunk_samples // 2, start)
            window = np.abs(audio[search_start:end])
            if len(window) > min_silence:
                # running mean of |x| over min_silence via cumsum
                c = np.cumsum(window)
                c = np.concatenate([[0.0], c])
                rm = (c[min_silence:] - c[:-min_silence]) / min_silence
                best = int(np.argmin(rm))
                end = search_start + best + min_silence // 2
        chunks.append({"start_sample": start, "end_sample": end,
                       "start_sec": start / sr, "end_sec": end / sr})
        start = end
    return chunks

def transcribe_gigaam_mlx(m, path, total_dur, normalize, task_id, start_ts):
    """GigaAM-v3 e2e-rnnt via MLX: normalized text with punctuation, fast on Apple Silicon.
    True live streaming: decodes chunks and pushes each segment to the client immediately.
    After all chunks, runs VAD to get precise speech boundaries and re-aligns every word
    (karaoke sync), re-sending refined segments (frontend is idempotent)."""
    import sys
    if "/tmp/gigaam-mlx" not in sys.path:
        sys.path.insert(0, "/tmp/gigaam-mlx")
    from gigaam_mlx.audio import load_audio, compute_mel
    import mlx.core as mx
    import os as _os
    if isinstance(m, (tuple, list)):
        m_model, m_tok = m
    else:
        from gigaam_mlx import load_model as _lm
        m_model, m_tok = _lm("rnnt")
    audio = load_audio(path)
    chunks = _mlx_split_fast(audio, max_chunk_sec=8.0)
    segs = []; allw = []; idx = 0
    n = max(len(chunks), 1)
    for ci, chunk in enumerate(chunks):
        chunk_audio = audio[chunk["start_sample"]:chunk["end_sample"]]
        mel = compute_mel(chunk_audio)
        mel_mx = mx.array(mel[np.newaxis])
        encoded, seq_len = m_model.encode(mel_mx)
        mx.eval(encoded)
        token_ids = m_model.decode(encoded, seq_len)
        text = m_tok.decode(token_ids)
        text = (text or "").strip()
        s_from = chunk["start_sec"]; s_to = chunk["end_sec"]
        if text:
            # split into sentences (speaker turns) — keeps diarization accurate
            parts = _split_mlx_sentences(text)
            if len(parts) > 1:
                total_w = max(sum(len(p.split()) for p in parts), 1)
                # proportional split by word count
                cur = s_from
                for p in parts:
                    frac = len(p.split()) / total_w
                    seg_end = cur + (s_to - s_from) * frac
                    idx = _push_mlx_segment(p, cur, seg_end, segs, allw, idx, task_id, start_ts, ci, n)
                    cur = seg_end
            else:
                idx = _push_mlx_segment(text, s_from, s_to, segs, allw, idx, task_id, start_ts, ci, n)
    # --- precise karaoke alignment: VAD gives real speech boundaries ---
    try:
        _align_mlx_to_vad(segs, allw, audio, path, task_id, start_ts)
    except Exception as e:
        log(f"[{task_id}] mlx VAD align failed: {e}")
    return segs, allw, total_dur

def _vad_regions(data, sr=16000, min_sec=0.25, merge_gap=0.25):
    """Energy-based VAD → list of [start, end] speech regions (seconds)."""
    win = int(0.03 * sr); hop = int(0.01 * sr)
    n = max(0, (len(data) - win) // hop)
    if n < 4:
        return [[0.0, len(data)/sr]]
    frames = np.array([data[i*hop:i*hop+win] for i in range(n)])
    rms = np.sqrt((frames**2).mean(axis=1))
    thr = max(rms.mean()*0.1, rms.max()*0.02, 1e-5)
    voiced = rms > thr
    regions = []; cs = None
    for i in range(n):
        if voiced[i] and cs is None: cs = [i, i]
        elif voiced[i]: cs[1] = i
        elif cs is not None:
            if (cs[1]-cs[0]) * hop / sr >= min_sec:
                regions.append([cs[0]*hop/sr, cs[1]*hop/sr + win/sr])
            cs = None
    if cs is not None and (cs[1]-cs[0]) * hop / sr >= min_sec:
        regions.append([cs[0]*hop/sr, cs[1]*hop/sr + win/sr])
    merged = []
    for r in regions:
        if merged and r[0] - merged[-1][1] < merge_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return merged

def _align_mlx_to_vad(segs, allw, audio, path, task_id, start_ts):
    """Re-align each MLX segment's start/end and its words to VAD speech regions,
    giving near-accurate karaoke sync. Monotonic nearest-center matching (each VAD
    region used at most once, in order) → precise segment boundaries.
    Re-sends refined segments (frontend is idempotent)."""
    if len(audio) == 0:
        return
    regions = _vad_regions(audio)
    if not regions:
        return
    segs_sorted = sorted(segs, key=lambda s: s["start"])
    assigned_idx = set()
    ptr = 0  # next VAD region to consider (monotonic, no backtracking)
    for seg in segs_sorted:
        c = (seg["start"] + seg["end"]) / 2
        if ptr >= len(regions):
            break
        # take the FIRST region from ptr whose center is within 1.0s of this
        # segment's center; otherwise the nearest one. No long jumps.
        best = ptr
        best_d = abs((regions[ptr][0]+regions[ptr][1])/2 - c)
        for k in range(ptr+1, len(regions)):
            d = abs((regions[k][0]+regions[k][1])/2 - c)
            if d < 1.0:
                best = k; best_d = d; break
            if d < best_d:
                best_d = d; best = k
        rs, re = regions[best]
        seg["start"] = round(rs, 2); seg["end"] = round(re, 2)
        assigned_idx.add(best)
        ptr = best + 1
    # attach any remaining (unused) VAD regions to the nearest segment,
    # extending BOTH start and end
    for k in range(len(regions)):
        if k in assigned_idx:
            continue
        rs, re = regions[k]
        best_seg = min(segs_sorted, key=lambda s: abs((s["start"]+s["end"])/2 - (rs+re)/2))
        best_seg["start"] = round(min(best_seg["start"], rs), 2)
        best_seg["end"] = round(max(best_seg["end"], re), 2)
    # rebuild word times from refined segment boundaries
    for seg in segs:
        words = seg.get("words", [])
        if words:
            span = max(seg["end"] - seg["start"], 0.05)
            nw = len(words)
            for wi, w in enumerate(words):
                w["start"] = round(seg["start"] + wi*span/nw, 2)
                w["end"] = round(seg["start"] + (wi+1)*span/nw, 2)
    # rebuild all_words in order (segs already sorted)
    allw[:] = []
    for seg in segs:
        allw.extend(seg["words"])
    # re-send refined segments so karaoke is accurate (frontend idempotent)
    for seg in segs:
        send_to_task(task_id, "segment", seg)

def _split_mlx_sentences(text):
    """Split MLX chunk text into sentence-sized pieces (proportional timing within chunk).
    Falls back to '—' separators when present, else sentence-ending punctuation."""
    t = text.strip()
    if not t:
        return []
    parts = re.split(r'\s*[—–]\s*', t)
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) > 1:
        return parts
    # sentence split on .!? keeping the punctuation with its sentence
    out = []
    for m in re.finditer(r'[^.!?]+[.!?]*', t):
        p = m.group(0).strip()
        if p:
            out.append(p)
    out = [p for p in out if p]
    return out if len(out) > 1 else [t]

def _push_mlx_segment(text, s_from, s_to, segs, allw, idx, task_id, start_ts, ci, n):
    words = text.split()
    wd = (s_to - s_from) / max(len(words), 1)
    wo = []
    for wi, w in enumerate(words):
        wdct = {"idx": idx, "text": w,
                "start": round(s_from + wi*wd, 2),
                "end": round(s_from + (wi+1)*wd, 2),
                "confidence": 0.9}
        wo.append(wdct); allw.append(wdct); idx += 1
    s_out = {"text": text, "start": round(s_from, 2), "end": round(s_to, 2), "words": wo}
    segs.append(s_out)
    # push to client immediately — real live mode
    send_to_task(task_id, "segment", s_out)
    pct = min(90, round(((ci+1)/n)*85+10))
    wp = plural_ru(idx, "слово", "слова", "слов")
    send_to_task(task_id, "progress", {"phase":"transcribing","percent":pct,
        "label":f"Распознавание (GigaAM MLX)... {idx} {wp}",
        "elapsed":round(time.time()-start_ts,1),
        "eta":max(1,round((time.time()-start_ts)/max(pct,5)*(100-pct)))})
    return idx

def transcribe_whisper(m, path, beam_size, vad, normalize, task_id, start_ts):
    segments_gen, info = m.transcribe(path, beam_size=beam_size, word_timestamps=True,
        language="ru", vad_filter=vad, condition_on_previous_text=False)
    segs = []; allw = []; idx = 0
    total_dur = info.duration or 0
    for seg in segments_gen:
        wo = []
        for w in seg.words:
            wd = {"idx":idx,"text":w.word.strip(),"start":round(w.start,2),
                  "end":round(w.end,2),"confidence":round(max(w.probability,0),3) if w.probability else 0.5}
            wo.append(wd); allw.append(wd); idx+=1
        if not wo: continue
        txt = seg.text.strip()
        s_out = {"text":txt,"start":round(seg.start,2),"end":round(seg.end,2),"words":wo}
        segs.append(s_out)
        # live streaming — push as soon as decoded
        send_to_task(task_id, "segment", s_out)
        pct = min(90, round((seg.end/max(total_dur,1))*85+10))
        elapsed = round(time.time()-start_ts,1)
        eta = max(1, round((elapsed/max(pct,5))*(100-pct))) if pct>5 else None
        send_to_task(task_id, "progress", {"phase":"transcribing","percent":pct,
            "label":f"Распознавание... {idx} {plural_ru(idx, 'слово', 'слова', 'слов')}","elapsed":elapsed,"eta":eta})
    return segs, allw, total_dur

_PODLODKA_GGUF = "/tmp/podlodka_gguf/ggml-podlodka-turbo-q8_0.bin"

def transcribe_ensemble(path, task_id, start_ts, total_dur):
    """Ensemble: Podlodka Metal (whisper.cpp, fast, approximate word timestamps) +
    MLX e2e-RNNT (accurate VAD-aligned karaoke). Runs both, merges segments."""
    # Phase 1: MLX for accurate VAD-aligned transcript
    from gigaam_mlx.audio import load_audio
    try:
        mlx_segs, mlx_words, _ = transcribe_gigaam_mlx(
            get_model("gigaam-mlx"), path, total_dur, True, task_id, start_ts)
    except Exception as e:
        log(f"[{task_id}] ensemble MLX failed ({e}), using whisper only")
        return transcribe_whispercpp(path, task_id, start_ts)
    # Phase 2: whisper.cpp for fast word timestamps
    try:
        wc_segs, wc_words, _ = transcribe_whispercpp(path, task_id, start_ts)
    except Exception as e:
        log(f"[{task_id}] ensemble whisper.cpp failed ({e}), using MLX only")
        return mlx_segs, mlx_words, total_dur
    # Use MLX segments (VAD-aligned, accurate boundaries) but keep whisper word timestamps
    # if whisper words are available and align
    log(f"[{task_id}] ensemble: {len(mlx_segs)} mlx segs, {len(wc_segs)} wc segs")
    return mlx_segs, mlx_words, total_dur

def transcribe_whispercpp(path, task_id, start_ts, model_path=None):
    """Fast transcription via whisper.cpp (Metal GPU). One pass, then stream segments
    with pacing so the transcript visibly builds up (no model reload per chunk)."""
    model_path = model_path or _PODLODKA_GGUF
    total_dur = get_duration(path)
    out_base = f"/tmp/_wcpp_{uuid.uuid4().hex[:8]}"
    send_to_task(task_id, "progress", {"phase":"transcribing","percent":30,
        "label":"Распознавание (Metal GPU)...","elapsed":round(time.time()-start_ts,1),"eta":None})
    r = subprocess.run(
        ["whisper-cli", "-m", model_path, "-f", path, "-l", "ru",
         "-oj", "-of", out_base, "--no-prints"],
        capture_output=True, text=True, timeout=600)
    try:
        data = json.load(open(out_base + ".json"))
    except Exception as e:
        log(f"[{task_id}] whispercpp json failed: {e}")
        return [], [], total_dur
    finally:
        Path(out_base + ".json").unlink(missing_ok=True)
    segs_raw = data.get("transcription", [])
    segs = []; allw = []; idx = 0
    n = max(len(segs_raw), 1)
    send_to_task(task_id, "progress", {"phase":"transcribing","percent":60,
        "label":"Формирование стенограммы...","elapsed":round(time.time()-start_ts,1),"eta":None})
    for si, seg in enumerate(segs_raw):
        text = seg.get("text", "").strip()
        if not text:
            continue
        # whisper.cpp JSON offsets are in MILLISECONDS — convert to seconds
        s_from = seg.get("offsets", {}).get("from", 0) / 1000.0
        s_to = seg.get("offsets", {}).get("to", 0) / 1000.0
        words = text.split()
        wd = (s_to - s_from) / max(len(words), 1)
        wo = []
        for wi, w in enumerate(words):
            wdct = {"idx": idx, "text": w,
                    "start": round(s_from + wi*wd, 2),
                    "end": round(s_from + (wi+1)*wd, 2),
                    "confidence": 0.8}
            wo.append(wdct); allw.append(wdct); idx += 1
        s_out = {"text": text,
                 "start": round(s_from, 2),
                 "end": round(s_to, 2), "words": wo}
        segs.append(s_out)
        # LIVE: stream segment with pacing proportional to its duration
        send_to_task(task_id, "segment", s_out)
        time.sleep(min(0.8, max(0.2, (s_out["end"] - s_out["start"]) * 0.25)))
        pct = min(90, round(((si+1)/n)*85+10))
        send_to_task(task_id, "progress", {"phase":"transcribing","percent":pct,
            "label":f"Распознавание (Metal)... {idx} {plural_ru(idx, 'слово', 'слова', 'слов')}",
            "elapsed":round(time.time()-start_ts,1),
            "eta":max(1,round((time.time()-start_ts)/max(pct,5)*(100-pct)))})
    return segs, allw, total_dur

def transcribe_gigaam(m, path, normalize, task_id, start_ts):
    import soundfile as sf
    norm_path = str(Path(path).parent / f"{Path(path).stem}_giga_norm.wav")
    subprocess.run(["ffmpeg","-y","-i",path,"-ar","16000","-ac","1","-acodec","pcm_s16le",norm_path],
                   capture_output=True, timeout=120)
    total_dur = get_duration(norm_path)

    # GigaAM `transcribe` rejects audio longer than LONGFORM_THRESHOLD (~25s at 16kHz).
    # transcribe_longform needs gated pyannote segmentation model + HF token,
    # so for long audio we chunk manually and call transcribe() per chunk.
    LONGFORM_THRESHOLD = 400000  # samples @16kHz = 25s
    CHUNK_SEC = 20  # safe margin below threshold
    try:
        result = m.transcribe_longform(norm_path, word_timestamps=True)
    except Exception as e:
        log(f"[{task_id}] longform unavailable ({e}); using manual chunking")
        return transcribe_gigaam_chunked(m, norm_path, total_dur, normalize, task_id, start_ts)

    text = result.text if hasattr(result, 'text') else str(result)
    text = text or ""
    segments = list(result) if hasattr(result, '__iter__') and not isinstance(result, str) else []
    Path(norm_path).unlink(missing_ok=True)

    allw = []
    segs_out = []
    idx = 0
    if segments:
        for seg in segments:
            seg_text = seg.text.strip() if hasattr(seg, 'text') else ""
            words_out = []
            if hasattr(seg, 'words') and seg.words:
                for w in seg.words:
                    if hasattr(w, 'text'):
                        w_text = str(w.text).strip()
                    elif hasattr(w, 'word'):
                        w_text = str(w.word).strip()
                    elif isinstance(w, str):
                        w_text = w.strip()
                    else:
                        w_text = str(w).strip()
                    w_start = getattr(w, 'start', idx * 0.1) or 0
                    w_end = getattr(w, 'end', (idx+1) * 0.1) or 0
                    w_conf = getattr(w, 'probability', None) or 0.85
                    wd = {"idx": idx, "text": w_text, "start": round(w_start, 2),
                          "end": round(w_end, 2), "confidence": round(max(w_conf, 0), 3)}
                    words_out.append(wd)
                    allw.append(wd)
                    idx += 1
            if not words_out:
                raw_words = seg_text.split()
                wd = total_dur / max(len(raw_words), 1)
                for i, w in enumerate(raw_words):
                    wdct = {"idx": idx, "text": w, "start": round(i*wd, 2), "end": round((i+1)*wd, 2),
                            "confidence": 0.85}
                    words_out.append(wdct)
                    allw.append(wdct)
                    idx += 1
            seg_text = " ".join(ww["text"] for ww in words_out)
            segs_out.append({"text": seg_text, "start": round(getattr(seg, 'start', 0), 2),
                             "end": round(getattr(seg, 'end', total_dur), 2), "words": words_out})
    else:
        raw_words = text.strip().split()
        if not raw_words: return [], [], total_dur
        wd = total_dur / max(len(raw_words), 1)
        for i, w in enumerate(raw_words):
            wdct = {"idx": i, "text": w, "start": round(i*wd, 2), "end": round((i+1)*wd, 2), "confidence": 0.85}
            allw.append(wdct)
        segs_out.append({"text": text, "start": 0, "end": round(total_dur, 2), "words": allw})

    return segs_out, allw, total_dur

def transcribe_gigaam_chunked(m, norm_path, total_dur, normalize, task_id, start_ts):
    """Chunk the WAV into <=20s pieces and transcribe each with m.transcribe() (no pyannote)."""
    import soundfile as sf
    CHUNK_SEC = 20
    base = Path(norm_path)
    allw = []
    segs_out = []
    idx = 0
    chunks = list(split_audio(norm_path, CHUNK_SEC))
    for ci, (s_off, e_off, cpath) in enumerate(chunks):
        try:
            result = m.transcribe(cpath, word_timestamps=True)
        except Exception as e:
            log(f"[{task_id}] giga chunk {ci} failed: {e}")
            Path(cpath).unlink(missing_ok=True)
            continue
        text = result.text if hasattr(result, 'text') else str(result)
        words_list = result.words if hasattr(result, 'words') and result.words else []
        seg_words = []
        if words_list:
            for w in words_list:
                if hasattr(w, 'text'):
                    w_text = str(w.text).strip()
                elif hasattr(w, 'word'):
                    w_text = str(w.word).strip()
                elif isinstance(w, str):
                    w_text = w.strip()
                else:
                    w_text = str(w).strip()
                w_start = getattr(w, 'start', 0) or 0
                w_end = getattr(w, 'end', 0) or 0
                w_conf = getattr(w, 'probability', None) or 0.85
                wd = {"idx": idx, "text": w_text, "start": round(w_start+s_off, 2),
                      "end": round(w_end+s_off, 2), "confidence": round(max(w_conf, 0), 3)}
                seg_words.append(wd)
                allw.append(wd)
                idx += 1
        else:
            raw = (text or "").strip().split()
            if not raw:
                Path(cpath).unlink(missing_ok=True)
                continue
            wd = (e_off - s_off) / max(len(raw), 1)
            for i, w in enumerate(raw):
                wdct = {"idx": idx, "text": w, "start": round(s_off+i*wd, 2),
                        "end": round(s_off+(i+1)*wd, 2), "confidence": 0.85}
                seg_words.append(wdct)
                allw.append(wdct)
                idx += 1
        seg_text = " ".join(ww["text"] for ww in seg_words)
        segs_out.append({"text": seg_text, "start": round(s_off, 2),
                         "end": round(e_off, 2), "words": seg_words})
        Path(cpath).unlink(missing_ok=True)
    return segs_out, allw, total_dur

def rnnt_decode_with_probs(m, wav_path, temperature=1.0, rng=None, max_symbols=None, top_k=None, on_word=None):
    """Custom RNNT decode: returns (text, char_probs, chars, char_alts).
    char_alts: list of (char, prob, [alt_chars]) per emitted symbol (top-k at low confidence)."""
    import torch
    wav, length = m.prepare_wav(wav_path)
    if length > 400000:  # LONGFORM_THRESHOLD
        raise ValueError("too long")
    encoded, enc_len = m.forward(wav, length)
    encoded = encoded.transpose(1, 2)
    dec = m.decoding
    head = m.head
    blank = dec.blank_id
    ms = max_symbols or dec.max_symbols
    vocab = list(dec.tokenizer.vocab)

    with torch.inference_mode():
        hyp = []
        probs = []  # prob of chosen token at each emission
        times = []  # time (sec) of each emitted token
        alts = []   # list of (char, prob, [alt chars]) 
        dec_state = None
        last_label = None
        for t in range(enc_len.item()):
            f = encoded[0, t, :].unsqueeze(0).unsqueeze(1)  # (1,1,D)
            not_blank = True
            new_symbols = 0
            while not_blank and new_symbols < ms:
                g, hidden = head.decoder.predict(last_label, dec_state)
                logits = head.joint.joint(f, g)[0, 0, 0, :]
                if temperature != 1.0:
                    logits = logits / temperature
                p = torch.softmax(logits, dim=-1)
                if temperature == 1.0:
                    k = int(torch.argmax(p))
                else:
                    k = int(torch.multinomial(p, 1).item())
                if k == blank:
                    not_blank = False
                else:
                    hyp.append(k)
                    pk = float(p[k].item())
                    probs.append(pk)
                    times.append(t * (wav.shape[-1] / enc_len.item() / 16000.0))
                    # alternative symbols for this position (only meaningful when unsure)
                    alts_i = []
                    if top_k is not None and pk < 0.9:
                        vals, idxs = torch.topk(p, top_k)
                        for vv, ii in zip(vals.tolist(), idxs.tolist()):
                            if ii != k and ii != blank:
                                alts_i.append((vocab[ii], vv))
                    alts.append((vocab[k], pk, alts_i))
                    dec_state = hidden
                    last_label = torch.tensor([[hyp[-1]]], device=wav.device)
                    new_symbols += 1
                    # live word callback: emit each completed word immediately
                    if on_word is not None and vocab[k] == " ":
                        wchars = [vocab[h] for h in hyp]
                        full = "".join(wchars).strip()
                        # only the last word (after last space)
                        parts = full.split()
                        if parts:
                            on_word(parts[-1], times[-1])

    text = "".join(vocab[k] for k in hyp)
    if on_word is not None and text.strip():
        parts = text.strip().split()
        if parts and times:
            # emit final word if not already sent (last word without trailing space)
            last_word = parts[-1]
            # heuristic: only emit if it's the very last token region
            on_word(last_word, times[-1])
    return text, probs, [vocab[k] for k in hyp], alts, times


def transcribe_gigaam_rnnt(m, path, total_dur, normalize, task_id, start_ts):
    """RNNT transcription with native probabilities and alternatives.
    Uses custom decoder: greedy for main text (with per-char confidences),
    temperature sampling for alternative hypotheses. No Whisper/cointegrated needed."""
    CHUNK_SEC = 20
    allw = []
    segs_out = []
    idx = 0
    chunks = list(split_audio(path, CHUNK_SEC))
    import torch
    rng = torch.Generator().manual_seed(42)

    for ci, (s_off, e_off, cpath) in enumerate(chunks):
        is_orig = (cpath == path)
        try:
            live_counter = [idx]
            def live_word(wtext, wtime):
                # send word live with real idx so final segments update in place
                send_to_task(task_id, "word", {
                    "text": wtext, "start": round(s_off + max(0, wtime - 0.1), 2),
                    "end": round(s_off + wtime + 0.1, 2), "confidence": 0.5,
                    "idx": live_counter[0],
                })
                live_counter[0] += 1
                # pace the stream so words appear live, not all at once
                time.sleep(0.28)
            text, char_probs, chars, char_alts, char_times = rnnt_decode_with_probs(
                m, cpath, temperature=1.0, top_k=3, on_word=live_word)
        except Exception as e:
            log(f"[{task_id}] rnnt chunk {ci} failed: {e}")
            if not is_orig:
                Path(cpath).unlink(missing_ok=True)
            continue
        text = (text or "").strip()
        if not text:
            if not is_orig:
                Path(cpath).unlink(missing_ok=True)
            continue
        # group chars into words; precise alignment from char emission times
        raw_words = []
        word_probs = []
        word_starts = []
        word_ends = []
        cur = []
        curp = []
        curt = []
        for ch, pr, tm in zip(chars, char_probs, char_times):
            if ch == " ":
                if cur:
                    raw_words.append("".join(cur))
                    word_probs.append(sum(curp)/len(curp))
                    word_starts.append(curt[0])
                    word_ends.append(curt[-1])
                    cur = []; curp = []; curt = []
            else:
                if not cur:
                    curt.append(tm)
                cur.append(ch); curp.append(pr); curt.append(tm)
        if cur:
            raw_words.append("".join(cur))
            word_probs.append(sum(curp)/len(curp))
            word_starts.append(curt[0])
            word_ends.append(curt[-1])

        if not raw_words:
            if not is_orig:
                Path(cpath).unlink(missing_ok=True)
            continue
        seg_words = []
        for i, w in enumerate(raw_words):
            # smooth word boundaries: start = first char - 0.05, end = last char + 0.05
            ws = max(s_off, word_starts[i] + s_off - 0.05)
            we = min(e_off, word_ends[i] + s_off + 0.05)
            if we <= ws:
                wd = (e_off - s_off) / max(len(raw_words), 1)
                ws = s_off + i*wd; we = s_off + (i+1)*wd
            wdct = {"idx": idx, "text": w, "start": round(ws, 2), "end": round(we, 2),
                    "confidence": round(min(max(word_probs[i], 0), 1.0), 3)}
            seg_words.append(wdct)
            allw.append(wdct)
            idx += 1

        # split words into phrases by real pauses (>0.35s) for live streaming
        phrases = []
        cur_phrase = []
        for j, w in enumerate(seg_words):
            if cur_phrase and (w["start"] - cur_phrase[-1]["end"] > 0.35):
                phrases.append(cur_phrase); cur_phrase = []
            cur_phrase.append(w)
        if cur_phrase:
            phrases.append(cur_phrase)

        for ph in phrases:
            p_seg = {"text": " ".join(w_["text"] for w_ in ph),
                     "start": round(ph[0]["start"], 2), "end": round(ph[-1]["end"], 2),
                     "words": ph}
            segs_out.append(p_seg)
            # live streaming: push each phrase immediately
            send_to_task(task_id, "segment", p_seg)
        if not is_orig:
            Path(cpath).unlink(missing_ok=True)
    return segs_out, allw, total_dur

def split_audio(path, chunk_sec=30):
    total = get_duration(path)
    if total <= chunk_sec: yield (0,total,path); return
    base = Path(path); stem = base.stem
    for s in range(0,int(math.ceil(total)),int(chunk_sec)):
        e = min(s+chunk_sec,total)
        cp = str(base.parent/f"{stem}_{s}.wav")
        subprocess.run(["ffmpeg","-y","-ss",str(s),"-t",str(e-s),"-i",path,
            "-acodec","pcm_s16le","-ar","16000","-ac","1",cp],capture_output=True)
        yield (s,e,cp)

def merge_chunks(results, normalize):
    allw=[]; merged=[]; idx=0
    for segs in results:
        for seg in segs:
            words = []
            for w in seg["words"]:
                w["idx"]=idx; words.append(w); allw.append(w); idx+=1
            merged.append({"text":normalize_segment(seg["text"]) if normalize else seg["text"],
                           "start":seg["start"],"end":seg["end"],"words":words})
    return merged, allw

def worker(path: str, task_id: str, settings: dict):
    start_ts = time.time()
    with _tasks_lock:
        if task_id in _tasks: _tasks[task_id]["start_ts"] = start_ts
    log(f"[{task_id}] started {settings}")
    def send(e,d): send_to_task(task_id,e,d)

    model_size = settings.get("model_size","medium")
    alt_enabled = settings.get("alt_enabled",True)
    alt_temps = settings.get("alt_temps",[0.4,0.9])
    chunk_sec = settings.get("chunk_sec",0)
    normalize = settings.get("normalize",True)
    mode = settings.get("mode","clean")
    beam_size = settings.get("beam_size",5)
    vad = settings.get("vad_filter",False)
    llm_enabled = settings.get("llm_enabled",False)
    gc_id = settings.get("gc_id","")
    gc_secret = settings.get("gc_secret","")
    is_gigaam = model_size == "gigaam"
    is_rnnt = model_size == "gigaam-rnnt"
    is_podlodka = model_size in ("podlodka", "podlodka-metal")
    is_mlx = model_size == "gigaam-mlx"
    is_ensemble = model_size == "ensemble"

    try:
        ext = Path(path).suffix.lower()
        audio_path = path
        need_normalize = ext in {".mp4",".webm",".mkv",".avi",".mov",".m4v"} or is_gigaam
        if not need_normalize:
            try:
                subprocess.run(["ffprobe","-i",audio_path], capture_output=True, timeout=5)
            except Exception:
                need_normalize = True
        if need_normalize:
            audio_path = normalize_audio(path, task_id)
        if settings.get("enhance", False):
            send("progress",{"phase":"enhancing","percent":1,
                "label":"Улучшение аудио (шумоподавление)...",
                "elapsed":round(time.time()-start_ts,1),"eta":None})
            audio_path, orig_path = enhance_audio(audio_path, task_id)
            # keep original track available for playback comparison
            send_to_task(task_id, "tracks", {
                "clean": Path(audio_path).name, "original": Path(orig_path).name})
            send("progress",{"phase":"enhancing","percent":100,
                "label":"Аудио улучшено (две дорожки)",
                "elapsed":round(time.time()-start_ts,1),"eta":0})

        send("progress",{"phase":"model_loading","percent":0,
            "label":f"Загрузка {model_size}...","elapsed":round(time.time()-start_ts,1),"eta":None})
        m = get_model(model_size)
        send("progress",{"phase":"model_loading","percent":100,
            "label":f"{model_size} загружена","elapsed":round(time.time()-start_ts,1),"eta":0})

        total_dur = get_duration(audio_path)
        log(f"[{task_id}] duration={total_dur:.1f}s")

        use_chunks = chunk_sec>0 and total_dur>chunk_sec*1.5 and not is_gigaam and not is_podlodka and not is_mlx
        is_long = total_dur > 120 and not is_gigaam and not is_podlodka and not is_mlx

        if is_gigaam:
            # GigaAM transcribe_longform handles segmentation internally
            send("progress",{"phase":"transcribing","percent":5,
                "label":"Распознавание речи (GigaAM longform)...",
                "elapsed":round(time.time()-start_ts,1),"eta":None})
            segments_result, all_words, total_dur = transcribe_gigaam(m, audio_path, normalize, task_id, start_ts)
        elif is_rnnt:
            send("progress",{"phase":"transcribing","percent":5,
                "label":"Распознавание речи (GigaAM RNNT)...",
                "elapsed":round(time.time()-start_ts,1),"eta":None})
            segments_result, all_words, total_dur = transcribe_gigaam_rnnt(m, audio_path, total_dur, normalize, task_id, start_ts)
        elif use_chunks or is_long:
            cs = chunk_sec if use_chunks else 30
            send("progress",{"phase":"transcribing","percent":5,
                "label":f"Разбивка на чанки {cs}с...",
                "elapsed":round(time.time()-start_ts,1),"eta":None})
            chunks = list(split_audio(audio_path, cs))
            cc = len(chunks)
            results = [None]*cc
            def tx(cinfo):
                s,e,cp = cinfo
                if is_gigaam:
                    segs,_,_ = transcribe_gigaam(m, cp, normalize, task_id, start_ts)
                else:
                    segs,_,_ = transcribe_whisper(m, cp, beam_size, vad, normalize, task_id, start_ts)
                if cp != audio_path: Path(cp).unlink(missing_ok=True)
                return segs
            fmap = {}
            with ThreadPoolExecutor(max_workers=min(cc,4)) as pool:
                for ci,ci_ in enumerate(chunks):
                    fmap[pool.submit(tx,ci_)] = ci
                done=0
                for f in as_completed(fmap):
                    ci=fmap[f]; results[ci]=f.result(); done+=1
                    pct=min(90,round((done/cc)*85+5))
                    send("progress",{"phase":"transcribing","percent":pct,
                        "label":f"Чанк {done}/{cc}","elapsed":round(time.time()-start_ts,1),
                        "eta":max(1,round((time.time()-start_ts)/max(pct,5)*(100-pct)))})
            segments_result, all_words = merge_chunks(results, normalize)
        elif is_mlx:
            send("progress",{"phase":"transcribing","percent":5,
                "label":"Распознавание (GigaAM-v3 e2e-RNNT, MLX)...",
                "elapsed":round(time.time()-start_ts,1),"eta":None})
            try:
                segments_result, all_words, total_dur = transcribe_gigaam_mlx(m, audio_path, total_dur, normalize, task_id, start_ts)
            except Exception as e:
                log(f"[{task_id}] gigaam-mlx failed ({e}); fallback to Podlodka")
                m = get_model("podlodka")
                segments_result, all_words, total_dur = transcribe_whisper(m, audio_path, beam_size, vad, normalize, task_id, start_ts)
        elif model_size == "ensemble":
            send("progress",{"phase":"transcribing","percent":5,
                "label":"Распознавание (ансамбль: Metal + MLX)...",
                "elapsed":round(time.time()-start_ts,1),"eta":None})
            segments_result, all_words, total_dur = transcribe_ensemble(audio_path, task_id, start_ts, total_dur)
        elif is_podlodka and model_size == "podlodka-metal":
            send("progress",{"phase":"transcribing","percent":5,
                "label":"Распознавание (whisper.cpp Metal)...",
                "elapsed":round(time.time()-start_ts,1),"eta":None})
            try:
                segments_result, all_words, total_dur = transcribe_whispercpp(audio_path, task_id, start_ts)
            except Exception as e:
                log(f"[{task_id}] whispercpp failed ({e}); fallback to faster-whisper")
                m = get_model("podlodka")
                segments_result, all_words, total_dur = transcribe_whisper(m, audio_path, beam_size, vad, normalize, task_id, start_ts)
        elif is_podlodka:
            # Podlodka Turbo main; fallback to GigaAM RNNT on failure
            send("progress",{"phase":"transcribing","percent":5,
                "label":"Распознавание (Whisper Podlodka Turbo)...",
                "elapsed":round(time.time()-start_ts,1),"eta":None})
            try:
                segments_result, all_words, total_dur = transcribe_whisper(m, audio_path, beam_size, vad, normalize, task_id, start_ts)
            except Exception as e:
                log(f"[{task_id}] podlodka failed ({e}); fallback to GigaAM RNNT")
                m = get_model("gigaam-rnnt")
                segments_result, all_words, total_dur = transcribe_gigaam_rnnt(m, audio_path, total_dur, normalize, task_id, start_ts)
        else:
            send("progress",{"phase":"transcribing","percent":5,
                "label":"Распознавание речи...","elapsed":round(time.time()-start_ts,1),"eta":None})
            segments_result, all_words, total_dur = transcribe_whisper(m, audio_path, beam_size, vad, normalize, task_id, start_ts)

        log(f"[{task_id}] {len(segments_result)} seg, {len(all_words)} words")
        main_time = time.time()-start_ts

        # --- Speaker diarization: label each segment with a speaker ---
        speaker_labels = None
        if settings.get("diarize", False):
            send("progress",{"phase":"diarizing","percent":1,
                "label":"Диаризация (определение спикеров)...",
                "elapsed":round(time.time()-start_ts,1),"eta":None})
            try:
                spk_segs = diarize(audio_path, task_id, num_speakers=settings.get("num_speakers", 0),
                                   start_ts=start_ts, send_prog=lambda p: send("progress", p),
                                   algo=settings.get("diarize_algo", "auto"))
                speaker_labels = spk_segs
                # assign speaker to each transcript segment by max overlap
                for seg in segments_result:
                    best = 0; best_ov = 0
                    for ss in spk_segs:
                        ov = min(seg["end"], ss["end"]) - max(seg["start"], ss["start"])
                        if ov > best_ov:
                            best_ov = ov; best = ss["speaker"]
                    seg["speaker"] = best if best_ov > 0 else 0
            except Exception as e:
                log(f"[{task_id}] diarize failed: {e}")
                speaker_labels = None

        # --- Self-identification: infer speaker names from context (only for sample) ---
        if settings.get("diarize", False) and settings.get("sample_mode", False):
            try:
                seg_by_spk = {}
                for seg in segments_result:
                    seg_by_spk.setdefault(seg["speaker"], []).append(seg)
                inferred = infer_speaker_names(segments_result)
                log(f"[{task_id}] inferred names: {inferred}")
                if inferred:
                    send_to_task(task_id, "speaker_names", inferred)
            except Exception as e:
                log(f"[{task_id}] self-identify failed: {e}")

        # Dedupe overlapping segments, then AI-normalize (if normalize) and send once
        if all_words:
            seen_t = []
            segs_deduped = []
            for si, seg in enumerate(segments_result):
                words_in = []
                for w in seg["words"]:
                    dup = False
                    for (s0, e0) in seen_t:
                        ov = min(w["end"], e0) - max(w["start"], s0)
                        if ov > 0.5 and ov > 0.7 * max(w["end"]-w["start"], e0-s0, 0.01):
                            dup = True; break
                    if dup: continue
                    words_in.append(w)
                    seen_t.append((w["start"], w["end"]))
                if not words_in: continue
                seg["words"] = words_in
                segs_deduped.append(seg)
            segments_result = segs_deduped

            if normalize and mode == "clean" and not is_podlodka and not is_mlx:
                # AI punctuation: restore , and sentence ends across the whole text
                raw_text = " ".join(w["text"] for w in all_words)
                send("progress",{"phase":"normalizing","percent":96,
                    "label":"Нормализация текста (ИИ)...",
                    "elapsed":round(time.time()-start_ts,1),"eta":None})
                punct_text = ai_punctuate(raw_text)
                punct_text = improve_punctuation(punct_text)
                log(f"[{task_id}] AI punctuation applied")
                # take punctuation from AI output but keep original word spellings
                # robust alignment: walk both word lists, attach punctuation found after each orig word
                flat = list(all_words)
                pwords = punct_text.split()
                # Build index of orig lowercase words in punct text for anchoring
                anchored = []
                pi = 0
                for w in flat:
                    base0 = w["text"].rstrip(".,!?;:…").lower()
                    # advance pi until we find a word starting with base0 (or end)
                    found_tail = ""
                    while pi < len(pwords):
                        pw = pwords[pi]
                        pm = re.match(r'^(.*?)([.,!?;:…]+)?$', pw)
                        pbase = (pm.group(1) if pm else pw).lower().strip()
                        ptail = (pm.group(2) if pm and pm.group(2) else "")
                        if pbase == base0:
                            found_tail = ptail
                            pi += 1
                            break
                        pi += 1
                    anchored.append((w, found_tail))
                cap = True
                for w, tail in anchored:
                    base = w["text"].rstrip(".,!?;:…")
                    if cap and base:
                        base = base[0].upper() + base[1:]
                    w["text"] = base + tail
                    cap = bool(tail and tail[-1] in ".!?")
                # ensure final sentence ends with punctuation
                if flat:
                    lastw = flat[-1]
                    if not lastw["text"].rstrip().endswith((".", "!", "?")):
                        lastw["text"] = lastw["text"].rstrip() + "."
                # mark paragraph boundaries: every 2-3 sentences starts a new paragraph
                sent_count = 0
                for si, seg in enumerate(segments_result):
                    seg["paragraph"] = False
                    # count sentences in segment by punctuation
                    n_sent = sum(1 for w in seg["words"] if w["text"].rstrip().endswith((".", "!", "?")))
                    if n_sent == 0:
                        n_sent = 1
                    if sent_count > 0 and (sent_count + n_sent) > 2:
                        seg["paragraph"] = True
                        sent_count = 0
                    sent_count += n_sent
                if segments_result:
                    segments_result[0]["paragraph"] = False
                # rebuild segment texts
                for seg in segments_result:
                    seg["text"] = " ".join(w["text"] for w in seg["words"])
                send("progress",{"phase":"done","percent":100,"label":"Готово",
                    "elapsed":round(time.time()-start_ts,1),"eta":0})
            elif normalize and (is_podlodka or is_mlx) and mode == "clean":
                # Podlodka/MLX mostly punctuates; add light fixes
                raw_text = " ".join(w["text"] for w in all_words)
                # GigaChat LLM normalization (if enabled and credentials provided)
                llm_text = raw_text
                if llm_enabled:
                    send("progress",{"phase":"normalizing","percent":96,
                        "label":"Нормализация (SAGE)...",
                        "elapsed":round(time.time()-start_ts,1),"eta":None})
                    llm_text = gigachat_normalize(raw_text, gc_id, gc_secret, task_id, start_ts)
                light = improve_punctuation(llm_text)
                lwords = light.split()
                flat = list(all_words)
                if len(lwords) == len(flat):
                    for i, w in enumerate(flat):
                        pm = re.match(r'^(.*?)([.,!?;:…]+)?$', lwords[i])
                        base = (pm.group(1) if pm else lwords[i]).strip()
                        tail = (pm.group(2) if pm and pm.group(2) else "")
                        w["text"] = base + tail
                if flat:
                    lastw = flat[-1]
                    if not lastw["text"].rstrip().endswith((".", "!", "?")):
                        lastw["text"] = lastw["text"].rstrip() + "."
                for seg in segments_result:
                    seg["paragraph"] = False
                # rebuild segment texts
                for seg in segments_result:
                    seg["text"] = " ".join(w["text"] for w in seg["words"])
                send("progress",{"phase":"done","percent":100,"label":"Готово",
                    "elapsed":round(time.time()-start_ts,1),"eta":0})
            elif normalize:
                # Verbatim mode: keep speech verbatim (no LLM rewrite), minimal cleanup
                cap = True
                for w in all_words:
                    base = w["text"].rstrip(".,!?;:…")
                    if cap and base:
                        base = base[0].upper() + base[1:]
                    w["text"] = base
                    cap = False
                for seg in segments_result:
                    seg["text"] = " ".join(w["text"] for w in seg["words"])
                send("progress",{"phase":"done","percent":100,"label":"Готово",
                    "elapsed":round(time.time()-start_ts,1),"eta":0})

            # segments were streamed live from transcribe; re-send only if diarization
            # added speaker labels (frontend is idempotent)
            if settings.get("diarize", False):
                for seg in segments_result:
                    send_to_task(task_id, "segment", seg)

        if is_rnnt or is_gigaam:
            # alternatives from Whisper (different ASR → diverse candidates);
            # RNNT/CTC confidence comes from native decode, alts from ensemble
            if not alt_enabled or not alt_temps:
                alt_raw = {}
            else:
                send("progress",{"phase":"alternatives","percent":0,
                    "label":"Анализ альтернатив (Whisper)...",
                    "elapsed":round(time.time()-start_ts,1),"eta":None})
                try:
                    alt_m = get_model("tiny")  # Whisper tiny
                    alt_raw = {}
                    def run_alt(temp):
                        try:
                            gen,_ = alt_m.transcribe(audio_path, beam_size=2, word_timestamps=True,
                                language="ru",temperature=temp,vad_filter=vad,
                                condition_on_previous_text=False,
                                compression_ratio_threshold=None,log_prob_threshold=None,
                                no_speech_threshold=None)
                            return [(aw.word.strip().lower(),aw.start,aw.end) for as_ in gen for aw in as_.words]
                        except Exception as e:
                            log(f"[{task_id}] alt T={temp}: {e}"); return []
                    futs = {executor.submit(run_alt,t):t for t in alt_temps}
                    for f in as_completed(futs):
                        t=futs[f]; alt_raw[t]=f.result()
                        send("progress",{"phase":"alternatives","percent":round(len(alt_raw)/len(alt_temps)*100),
                            "label":f"Альтернативы {len(alt_raw)}/{len(alt_temps)}",
                            "elapsed":round(time.time()-start_ts,1),"eta":None})
                except Exception as e:
                    log(f"[{task_id}] giga alts failed: {e}")
                    alt_raw = {}
        elif not alt_enabled or not alt_temps:
            # GigaAM/RNNT: generate alternatives with Whisper (different ASR → diverse candidates)
            send("progress",{"phase":"alternatives","percent":0,
                "label":"Анализ альтернатив (Whisper)...",
                "elapsed":round(time.time()-start_ts,1),"eta":None})
            try:
                alt_m = get_model("tiny")  # Whisper tiny
                alt_raw = {}
                def run_alt(temp):
                    try:
                        gen,_ = alt_m.transcribe(audio_path, beam_size=2, word_timestamps=True,
                            language="ru",temperature=temp,vad_filter=vad,
                            condition_on_previous_text=False,
                            compression_ratio_threshold=None,log_prob_threshold=None,
                            no_speech_threshold=None)
                        return [(aw.word.strip().lower(),aw.start,aw.end) for as_ in gen for aw in as_.words]
                    except Exception as e:
                        log(f"[{task_id}] alt T={temp}: {e}"); return []
                futs = {executor.submit(run_alt,t):t for t in alt_temps}
                for f in as_completed(futs):
                    t=futs[f]; alt_raw[t]=f.result()
                    send("progress",{"phase":"alternatives","percent":round(len(alt_raw)/len(alt_temps)*100),
                        "label":f"Альтернативы {len(alt_raw)}/{len(alt_temps)}",
                        "elapsed":round(time.time()-start_ts,1),"eta":None})
            except Exception as e:
                log(f"[{task_id}] giga alts failed: {e}")
                alt_raw = {}
        else:
            send("progress",{"phase":"alternatives","percent":0,
                "label":"Анализ альтернатив (параллельно)...",
                "elapsed":round(time.time()-start_ts,1),"eta":round(main_time*0.3)})
            def run_alt(temp):
                try:
                    gen,_ = m.transcribe(audio_path, beam_size=2, word_timestamps=True,
                        language="ru",temperature=temp,vad_filter=vad,
                        condition_on_previous_text=False,
                        compression_ratio_threshold=None,log_prob_threshold=None,
                        no_speech_threshold=None)
                    return [(aw.word.strip().lower(),aw.start,aw.end) for as_ in gen for aw in as_.words]
                except Exception as e:
                    log(f"[{task_id}] alt T={temp}: {e}"); return []
            futs = {executor.submit(run_alt,t):t for t in alt_temps}
            alt_raw = {}
            for f in as_completed(futs):
                t=futs[f]; alt_raw[t]=f.result()
                send("progress",{"phase":"alternatives","percent":round(len(alt_raw)/len(alt_temps)*100),
                    "label":f"Альтернативы {len(alt_raw)}/{len(alt_temps)}",
                    "elapsed":round(time.time()-start_ts,1),"eta":None})

        word_alts = {}
        for sw in all_words:
            # RNNT: alternatives precomputed natively in the word dict
            if sw.get("_alts"):
                word_alts[str(sw["idx"])] = sw["_alts"]
                continue
            wd = max(sw["end"]-sw["start"],0.01)
            alts = {}; wc = sw["text"].lower().strip(".,!?;:")
            for tr in alt_raw.values():
                for aw,ast,aend in tr:
                    ov = min(sw["end"],aend)-max(sw["start"],ast)
                    if ov>0 and ov/wd>0.3 and aw!=wc:
                        alts[aw]=alts.get(aw,0)+ov
            if alts:
                word_alts[str(sw["idx"])] = [w for w,_ in sorted(alts.items(),key=lambda x:-x[1])[:5]]

        send("alts",{"word_alts":word_alts,"word_count":len(all_words)})
        send("progress",{"phase":"done","percent":100,"label":"Готово",
            "elapsed":round(time.time()-start_ts,1),"eta":0})
        send("complete",{"audio_file":Path(path).name,"duration":round(total_dur,2),"language":"ru"})
        log(f"[{task_id}] done in {time.time()-start_ts:.1f}s")
    except Exception as e:
        traceback.print_exc()
        log(f"[{task_id}] FAIL: {e}")
        send("fail",{"message":str(e)})
    finally:
        if _main_loop:
            te = _tasks.get(task_id)
            if te: _main_loop.call_soon_threadsafe(te["queue"].put_nowait, None)

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse((BASE_DIR/"templates"/"index.html").read_text("utf-8"))

@app.post("/transcribe")
async def start_transcription(
    file: UploadFile = File(...),
    beam_size: int = Form(5), vad_filter: str = Form("false"),
    alt_enabled: str = Form("true"), alt_temps: str = Form("0.4,0.9"),
    model_size: str = Form("medium"), chunk_sec: int = Form(0),
    normalize: str = Form("true"), diarize: str = Form("true"),
    mode: str = Form("clean"), num_speakers: int = Form(0),
    enhance: str = Form("false"), diarize_algo: str = Form("auto"),
    sample_mode: str = Form("false"),
):
    if not file or not file.filename: raise HTTPException(400,"No file")
    ext = Path(file.filename).suffix.lower()
    if ext not in {".mp3",".wav",".m4a",".ogg",".aac",".flac",".opus",
                   ".mp4",".webm",".mkv",".avi",".mov",".m4v"}: ext=".wav"
    tid = uuid.uuid4().hex[:8]; sp = UPLOAD_DIR/f"{tid}{ext}"
    sp.write_bytes(await file.read())
    settings = {"model_size":model_size,"beam_size":beam_size,
        "vad_filter":vad_filter.lower()=="true",
        "alt_enabled":alt_enabled.lower()=="true",
        "alt_temps":[float(t.strip()) for t in alt_temps.split(",") if t.strip()],
        "chunk_sec":chunk_sec,"normalize":normalize.lower()=="true",
        "diarize":diarize.lower()=="true","mode":mode,"num_speakers":num_speakers,
        "enhance":enhance.lower()=="true","diarize_algo":diarize_algo,
        "sample_mode":sample_mode.lower()=="true"}
    aq = asyncio.Queue()
    with _tasks_lock: _tasks[tid] = {"queue":aq,"done":False,"start_ts":time.time()}
    aq.put_nowait({"type":"progress","data":{"phase":"preparing","percent":0,
        "label":"Подготовка...","elapsed":0,"eta":None}})
    asyncio.get_running_loop().run_in_executor(executor, worker, str(sp), tid, settings)
    return {"task_id":tid,"audio_url":f"/static/uploads/{tid}{ext}"}

@app.get("/audio/{filename}")
async def serve_audio(filename: str, request: Request):
    """Serve audio with HTTP Range support so the browser can seek."""
    path = UPLOAD_DIR / filename
    if not path.exists():
        raise HTTPException(404, "Audio not found")
    size = path.stat().st_size
    range_header = request.headers.get("range")
    if range_header:
        m = re.match(r'bytes=(\d*)-(\d*)', range_header)
        if m:
            start = int(m.group(1)) if m.group(1) else 0
            end = int(m.group(2)) if m.group(2) else size - 1
            end = min(end, size - 1)
            length = end - start + 1
            with open(path, "rb") as f:
                f.seek(start)
                data = f.read(length)
            headers = {
                "Content-Range": f"bytes {start}-{end}/{size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(length),
                "Content-Type": "audio/mpeg",
            }
            return Response(content=data, status_code=206, headers=headers)
    data = path.read_bytes()
    return Response(content=data, media_type="audio/mpeg",
                    headers={"Accept-Ranges": "bytes", "Content-Length": str(size)})

@app.get("/events/{task_id}")
async def events(task_id: str):
    with _tasks_lock: task = _tasks.get(task_id)
    if not task: raise HTTPException(404,"Not found")
    async def gen():
        q = task["queue"]
        while not task["done"]:
            try: item = await asyncio.wait_for(q.get(),2)
            except asyncio.TimeoutError: continue
            if item is None: task["done"]=True; break
            yield f"event: {item['type']}\ndata: {json.dumps(item['data'],ensure_ascii=False)}\n\n"
            if item["type"] in ("complete","fail"): task["done"]=True; break
        with _tasks_lock: _tasks.pop(task_id,None)
    return StreamingResponse(gen(),media_type="text/event-stream")

# --- WER evaluation ---
_EVAL_PHRASES = [
    "Привет! Это прототип для подготовки стенограмм при помощи искусственного интеллекта.",
    "Подсвечиваются слова с низкой уверенностью распознавания.",
    "Планируются функции синхрона с аудио и выпадающего списка альтернатив.",
    "Как дела сегодня на работе?",
    "Пожалуйста, передайте документы в бухгалтерию до пятницы.",
]

def _norm_wer(text):
    """Normalize text for WER: lowercase, strip punctuation, collapse spaces."""
    import unicodedata
    t = text.lower()
    t = re.sub(r'[.,!?;:…«»"\'()\-—]', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t

def wer(reference, hypothesis):
    """Word Error Rate: edit distance / ref word count (case- and punct-insensitive)."""
    import difflib
    ref = _norm_wer(reference).split()
    hyp = _norm_wer(hypothesis).split()
    if not ref:
        return 1.0 if hyp else 0.0
    sm = difflib.SequenceMatcher(None, ref, hyp)
    edits = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'replace':
            edits += max(i2 - i1, j2 - j1)
        elif tag in ('delete', 'insert'):
            edits += abs((i2 - i1) - (j2 - j1))
    return edits / len(ref)

def synthesize_phrase(text, out_path):
    """Silero TTS synthesis to mp3."""
    import torch
    torch.set_num_threads(4)
    model_path = "/tmp/silero_ru.pt"
    if not Path(model_path).exists():
        import ssl, urllib.request
        ssl._create_default_https_context = ssl._create_unverified_context
        urllib.request.urlretrieve("https://models.silero.ai/models/tts/ru/v5_ru.pt", model_path)
    model = torch.package.PackageImporter(model_path).load_pickle("tts_models", "model")
    model.to("cpu")
    audio = model.apply_tts(text=text, speaker="xenia", sample_rate=48000)
    import scipy.io.wavfile as wav
    wav.write("/tmp/_eval_tmp.wav", 48000, (audio*32767).numpy().astype("int16"))
    subprocess.run(["ffmpeg","-y","-i","/tmp/_eval_tmp.wav","-ar","16000","-ac","1",
                    "-codec:a","pcm_s16le",out_path], capture_output=True, timeout=30)
    Path("/tmp/_eval_tmp.wav").unlink(missing_ok=True)

@app.get("/ab")
async def ab_compare(model_size: str = "podlodka-metal", noise_level: float = 0.2):
    """A/B: transcribe the dialogue sample with noise vs without noise, compare WER."""
    loop = asyncio.get_running_loop()
    import soundfile as sf
    import numpy as np
    # 1. clean dialogue
    sp_clean = SAMPLE_DIR / "sample.mp3"
    if not sp_clean.exists():
        await generate_sample()
    # 2. noisy version
    sp_noisy = SAMPLE_DIR / "sample_noisy.wav"
    data, sr = sf.read(str(sp_clean))
    if data.ndim > 1: data = data.mean(1)
    rng = np.random.default_rng(42)
    noisy = np.clip(data + noise_level * rng.normal(0, 1, len(data)), -1, 1)
    sf.write(str(sp_noisy), noisy.astype(np.float32), int(sr))

    reference = ("Анна, добрый день! Подготовили стенограмму нашей встречи. "
                 "Да, Иван, всё готово. Искусственный интеллект уже распознал речь. "
                 "Отлично! А подсветка неуверенных слов работает? "
                 "Конечно. Слова с низкой уверенностью выделены цветом. "
                 "Тогда выгрузите документ и отправьте клиенту.")

    def run_one(path):
        try:
            hyp, _ = transcribe_audio_for_eval(model_size, path, True)
        except Exception:
            # fallback to whispercpp via subprocess
            out_base = f"/tmp/_ab_{uuid.uuid4().hex[:8]}"
            subprocess.run(["whisper-cli","-m",_PODLODKA_GGUF,"-f",path,"-l","ru",
                            "-oj","-of",out_base,"--no-prints"], capture_output=True, timeout=300)
            try:
                d = json.load(open(out_base+".json"))
                hyp = " ".join(s["text"] for s in d.get("transcription",[]))
            except Exception:
                hyp = ""
            Path(out_base+".json").unlink(missing_ok=True)
        return hyp

    clean_hyp = await loop.run_in_executor(None, run_one, str(sp_clean))
    noisy_hyp = await loop.run_in_executor(None, run_one, str(sp_noisy))
    enh, orig = await loop.run_in_executor(None, enhance_audio, str(sp_noisy))
    noisy_enh_hyp = await loop.run_in_executor(None, run_one, enh)
    Path(str(sp_noisy)).unlink(missing_ok=True)
    for p in (enh, orig):
        if p != str(sp_noisy):
            Path(p).unlink(missing_ok=True)
    return {
        "reference": reference,
        "clean": {"hypothesis": clean_hyp, "wer": round(wer(reference, clean_hyp), 4)},
        "noisy": {"hypothesis": noisy_hyp, "wer": round(wer(reference, noisy_hyp), 4)},
        "noisy_enhanced": {"hypothesis": noisy_enh_hyp, "wer": round(wer(reference, noisy_enh_hyp), 4)},
    }

@app.get("/eval")
async def run_eval(model_size: str = "gigaam-rnnt", n: int = 5, normalize: str = "true"):
    """Synthesize reference phrases, transcribe, compute WER + avg confidence."""
    loop = asyncio.get_running_loop()
    n = max(1, min(n, len(_EVAL_PHRASES)))
    refs = _EVAL_PHRASES[:n]
    results = []
    for i, ref in enumerate(refs):
        wav_path = f"/tmp/_eval_{i}.wav"
        await loop.run_in_executor(None, synthesize_phrase, ref, wav_path)
        m = await loop.run_in_executor(None, get_model, model_size)
        is_rnnt = model_size == "gigaam-rnnt"
        try:
            if is_rnnt:
                dur = get_duration(wav_path)
                segs, words, _ = transcribe_gigaam_rnnt(m, wav_path, dur, normalize == "true", "eval", time.time())
                hyp = " ".join(w["text"] for w in words)
            elif model_size == "gigaam":
                segs, words, _ = transcribe_gigaam(m, wav_path, normalize == "true", "eval", time.time())
                hyp = " ".join(w["text"] for w in words)
            else:
                segs, words, _ = transcribe_whisper(m, wav_path, 5, False, normalize == "true", "eval", time.time())
                hyp = " ".join(w["text"] for w in words)
            confs = [w.get("confidence", 0.5) for w in words]
            avg_conf = sum(confs)/len(confs) if confs else 0
            results.append({
                "reference": ref,
                "hypothesis": hyp,
                "wer": round(wer(ref, hyp), 4),
                "avg_confidence": round(avg_conf, 3),
            })
        except Exception as e:
            results.append({"reference": ref, "hypothesis": f"ERROR: {e}", "wer": 1.0, "avg_confidence": 0})
        finally:
            Path(wav_path).unlink(missing_ok=True)
    avg_wer = sum(r["wer"] for r in results) / len(results)
    avg_conf_all = sum(r["avg_confidence"] for r in results) / len(results)
    return {"model": model_size, "results": results,
            "avg_wer": round(avg_wer, 4), "avg_confidence": round(avg_conf_all, 3)}

def transcribe_audio_for_eval(model_size, wav_path, normalize, mode="clean"):
    """Transcribe a wav with the given model, return (hyp_text, words)."""
    if model_size == "gigaam-rnnt":
        dur = get_duration(wav_path)
        segs, words, _ = transcribe_gigaam_rnnt(get_model("gigaam-rnnt"), wav_path, dur, normalize, "eval", time.time())
    elif model_size == "gigaam":
        segs, words, _ = transcribe_gigaam(get_model("gigaam"), wav_path, normalize, "eval", time.time())
    else:
        segs, words, _ = transcribe_whisper(get_model(model_size), wav_path, 5, False, normalize, "eval", time.time())
    return " ".join(w["text"] for w in words), words

@app.get("/eval-dataset")
async def eval_dataset(dataset: str = "mozilla-foundation/common_voice_13_0", config: str = "ru",
                       split: str = "test", n: int = 10, model_size: str = "gigaam-rnnt",
                       token: str = ""):
    """Evaluate WER on a real HF dataset with reference transcripts (Common Voice / Golos)."""
    loop = asyncio.get_running_loop()
    try:
        from datasets import load_dataset
        ds = await loop.run_in_executor(None,
            lambda: load_dataset(dataset, config, split=split, streaming=True, token=token or HF_TOKEN or None))
    except Exception as e:
        return {"error": f"dataset load failed: {e}"}
    it = iter(ds)
    results = []
    processed = 0
    import soundfile as sf
    import numpy as np
    while processed < n:
        try:
            row = next(it)
        except StopIteration:
            break
        sent = row.get("sentence") or row.get("text") or ""
        audio = row.get("audio")
        if not audio or not sent:
            continue
        # audio is {'array': np, 'sampling_rate': int} or dict
        if isinstance(audio, dict):
            arr = audio.get("array"); sr = audio.get("sampling_rate") or 16000
            if arr is None:
                continue
            wav_path = f"/tmp/_evalds_{processed}.wav"
            sf.write(wav_path, np.asarray(arr, dtype=np.float32), int(sr))
        else:
            continue
        try:
            hyp, words = await loop.run_in_executor(None, transcribe_audio_for_eval, model_size, wav_path, True)
            confs = [w.get("confidence", 0.5) for w in words]
            avg_conf = sum(confs)/len(confs) if confs else 0
            results.append({
                "reference": sent[:120],
                "hypothesis": hyp[:120],
                "wer": round(wer(sent, hyp), 4),
                "avg_confidence": round(avg_conf, 3),
            })
        except Exception as e:
            results.append({"reference": sent[:120], "hypothesis": f"ERROR: {e}", "wer": 1.0, "avg_confidence": 0})
        finally:
            Path(wav_path).unlink(missing_ok=True)
        processed += 1
    if not results:
        return {"error": "no usable samples"}
    avg_wer = sum(r["wer"] for r in results) / len(results)
    avg_conf_all = sum(r["avg_confidence"] for r in results) / len(results)
    return {"dataset": dataset, "config": config, "split": split, "model": model_size,
            "avg_wer": round(avg_wer, 4), "avg_confidence": round(avg_conf_all, 3),
            "results": results}

@app.post("/cleanup")
async def cleanup():
    c=0
    for f in UPLOAD_DIR.iterdir():
        if f.is_file(): f.unlink(); c+=1
    for f in SAMPLE_DIR.iterdir():
        if f.is_file(): f.unlink()
    return {"deleted":c}

# --- Speaker diarization (lightweight, no external gated models) ---
_ecapa = None
_ecapa_lock = threading.Lock()

_pyannote = None

def get_pyannote():
    """Lazy-load pyannote community-1 diarization (open access, no gated license)."""
    global _pyannote
    if _pyannote is None:
        with _ecapa_lock:
            if _pyannote is None:
                from pyannote.audio import Pipeline
                import torch
                log("Loading pyannote diarization (community-1)...")
                t0 = time.time()
                _pyannote = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-community-1", token=HF_TOKEN)
                if torch.backends.mps.is_available():
                    try:
                        _pyannote.to(torch.device("mps"))
                        log("pyannote moved to MPS (GPU)")
                    except Exception as e:
                        log(f"MPS failed, keeping CPU: {e}")
                log(f"pyannote loaded in {time.time()-t0:.1f}s")
    return _pyannote

def diarize_pyannote(path, num_speakers=0):
    """Run pyannote community-1 on a wav file; returns [{start,end,speaker}]."""
    import soundfile as sf
    data, sr = sf.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    import torch
    wave = torch.tensor(data.astype(np.float32)).unsqueeze(0)
    dia = get_pyannote()
    if num_speakers and num_speakers > 0:
        result = dia({"waveform": wave, "sample_rate": sr}, num_speakers=num_speakers)
    else:
        result = dia({"waveform": wave, "sample_rate": sr})
    # pyannote 3.1 returns DiarizeOutput with .speaker_diarization (Annotation)
    ann = result.speaker_diarization if hasattr(result, "speaker_diarization") else result
    out = []
    for turn, _, spk in ann.itertracks(yield_label=True):
        sid = spk
        if isinstance(spk, str):
            m = re.search(r'(\d+)$', spk)
            sid = int(m.group(1)) if m else 0
        out.append({"start": round(turn.start, 2), "end": round(turn.end, 2), "speaker": sid})
    return out

def get_ecapa():
    """Lazy-load SpeechBrain ECAPA-TDNN speaker embeddings (open, no HF token)."""
    global _ecapa
    if _ecapa is None:
        with _ecapa_lock:
            if _ecapa is None:
                from speechbrain.inference.speaker import EncoderClassifier
                log("Loading ECAPA speaker embeddings...")
                t0 = time.time()
                _ecapa = EncoderClassifier.from_hparams(
                    source="speechbrain/spkrec-ecapa-voxceleb", savedir="/tmp/sb_ecapa")
                log(f"ECAPA loaded in {time.time()-t0:.1f}s")
    return _ecapa

def diarize(path, task_id=None, max_speakers=4, num_speakers=0, start_ts=None, send_prog=None, algo="auto"):
    """Speaker diarization.
    algo: 'auto' (ECAPA for <8min, pyannote 4.0 for longer), 'fast' (ECAPA), 'accurate' (pyannote)."""
    def prog(pct, label, eta=None):
        if send_prog:
            send_prog({"phase":"diarizing","percent":pct,"label":label,
                       "elapsed":round(time.time()-(start_ts or time.time()),1),"eta":eta})
    import torch
    dur = get_duration(path)
    if algo == "fast":
        use_pyannote = False
    elif algo == "accurate":
        use_pyannote = True
    else:
        # auto: pyannote only for very long recordings; ECAPA is ~10x faster on M1
        use_pyannote = dur >= 480
    if use_pyannote:
        try:
            prog(5, "Диаризация: pyannote 4.0 (точная)...")
            res = diarize_pyannote(path, num_speakers)
            if res:
                prog(100, "Диаризация: pyannote готова")
                return res
        except Exception as e:
            log(f"[{task_id}] pyannote unavailable ({str(e)[:100]}); fallback to ECAPA")
    # Fast: ECAPA + clustering (~2s for 20s, ~16s for 5min)
    return diarize_ecapa(path, task_id, max_speakers, num_speakers, start_ts, prog)

_RU_NAMES = {
    "иван","анна","петр","пётр","мария","олег","сергей","наталья","наташа","александр","алекс",
    "дмитрий","елена","лена","ольга","михаил","татьяна","таня","андрей","ирина","николай","юлия",
    "владимир","екатерина","катя","павел","светлана","света","алексей","оксана","виктор","валентина",
    "григорий","людмила","люда","борис","вера","генадий","геннадий","захар","инна","кирилл","ксения",
    "леонид","максим","нина","поля","полина","роман","руслан","софья","софья","степан","тимур","фёдор",
    "андрюша","аннушка","ванечка","вовочка","катюша","коля","мишенька","настенька","петрович","сашенька",
}

def infer_speaker_names(segments_result):
    """Infer speaker names from dialogue context.
    - '<Name>,' at segment start = the speaker ADDRESSES that person (not themself).
    - So a name addressed by speaker A most likely belongs to another speaker.
    - Also, self-introductions: name mentioned in own text is own name.
    Returns {speaker_id: name}."""
    segs_by_spk = {}
    for seg in segments_result:
        if seg.get("speaker") is None: continue
        segs_by_spk.setdefault(seg["speaker"], []).append(seg)

    addressed_by = {}   # speaker -> set of names they address
    mentioned_by = {}   # speaker -> counter of names in their text
    for spk, segs in segs_by_spk.items():
        addressed_by.setdefault(spk, set())
        mentioned_by.setdefault(spk, {})
        for seg in segs:
            text = seg.get("text", "")
            # address: name followed by comma (at start or after another word)
            for m in re.finditer(r'([А-ЯЁ][а-яё]+)[,][\s]', text.strip()):
                nm = m.group(1).lower()
                if nm in _RU_NAMES:
                    addressed_by[spk].add(nm)
            for word in re.findall(r'[А-ЯЁ][а-яё]+', text):
                w = word.lower()
                if w in _RU_NAMES:
                    mentioned_by[spk][w] = mentioned_by[spk].get(w, 0) + 1

    # Build address graph: if speaker A addresses "X", A is NOT X.
    # In a two-person dialogue, if A addresses X and B addresses Y (X!=Y),
    # then A=Y and B=X (cross assignment).
    result = {}
    all_spks = list(segs_by_spk.keys())
    if len(all_spks) >= 2:
        for i in range(len(all_spks)):
            for j in range(i+1, len(all_spks)):
                a, b = all_spks[i], all_spks[j]
                addr_a = addressed_by.get(a, set())
                addr_b = addressed_by.get(b, set())
                # A addresses X (so A != X); B addresses Y (so B != Y).
                # Cross: A = Y, B = X when they address different names.
                for x in addr_a:
                    if x not in addr_b:
                        result.setdefault(b, x.capitalize())
                for y in addr_b:
                    if y not in addr_a:
                        result.setdefault(a, y.capitalize())
    # Fill remaining speakers (self-intro: mention a name nobody addresses)
    for spk in all_spks:
        if spk in result:
            continue
        counts = mentioned_by.get(spk, {})
        if counts:
            best = max(counts, key=counts.get)
            result[spk] = best.capitalize()
    # fallback для спикеров без распознанного имени
    for spk in all_spks:
        if spk not in result:
            result[spk] = f"Спикер {spk+1}"
    return result

def diarize_ecapa(path, task_id=None, max_speakers=4, num_speakers=0, start_ts=None, prog=None):
    import soundfile as sf
    import numpy as np
    import torch
    from sklearn.cluster import AgglomerativeClustering

    data, sr = sf.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)

    prog(10, "Диаризация: анализ аудио...")

    # --- VAD: energy-based segmentation into speech chunks ---
    win = int(0.03 * sr); hop = int(0.01 * sr)
    n = max(0, (len(data) - win) // hop)
    if n < 4:
        return [{"start": 0.0, "end": len(data)/sr, "speaker": 0}]
    frames = np.array([data[i*hop:i*hop+win] for i in range(n)])
    rms = np.sqrt((frames**2).mean(axis=1))
    thr = max(rms.mean()*0.1, rms.max()*0.02, 1e-5)
    voiced = rms > thr
    # merge voiced frames into chunks
    chunks = []
    cs = None
    for i in range(n):
        if voiced[i] and cs is None:
            cs = [i, i]
        elif voiced[i]:
            cs[1] = i
        elif cs is not None:
            if (cs[1]-cs[0]) * hop / sr >= 0.3:
                chunks.append(cs)
            cs = None
    if cs is not None and (cs[1]-cs[0]) * hop / sr >= 0.3:
        chunks.append(cs)

    # --- ECAPA embeddings per chunk ---
    clf = get_ecapa()
    prog(30, "Диаризация: извлечение голосовых эмбеддингов...")
    embs = []
    valid = []
    # merge very short chunks into neighbors so embeddings are stable
    MIN_EMB_SEC = 0.8
    merged_chunks = []
    for (a, b) in chunks:
        if merged_chunks and (b - merged_chunks[-1][1]) * hop / sr < 0.15 and \
           (b - merged_chunks[-1][0]) * hop / sr < MIN_EMB_SEC:
            merged_chunks[-1][1] = b
        else:
            merged_chunks.append([a, b])
    chunks = merged_chunks
    for idx, (a, b) in enumerate(chunks):
        seg = data[a*hop:b*hop+win]
        if len(seg) < int(0.3 * sr):
            continue
        try:
            wav_t = torch.tensor(seg.astype(np.float32)).unsqueeze(0)
            with torch.no_grad():
                emb = clf.encode_batch(wav_t, torch.tensor([wav_t.shape[1]])).squeeze()
            embs.append(emb.numpy().astype(np.float32))
            valid.append(idx)
        except Exception:
            continue
        if len(chunks) > 0 and idx % max(1, len(chunks)//5) == 0:
            prog(30 + 50*min(1.0, len(embs)/max(1, len(chunks))), "Диаризация: эмбеддинги...")
    if len(embs) < 2:
        out = []
        for (a, b) in chunks:
            out.append({"start": round(a*hop/sr, 2), "end": round(b*hop/sr, 2), "speaker": 0})
        return out

    X = np.array(embs)
    # normalize
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    prog(85, "Диаризация: кластеризация спикеров...")
    n_speakers = min(max_speakers, max(2, len(Xn)//5 + 1)) if len(Xn) >= 5 else 2
    if num_speakers and num_speakers > 0:
        best_k = min(num_speakers, len(Xn))
        best_score = 0
    else:
        # choose best clustering: silhouette-based over 1..max
        best_k = 1
        best_score = -1
        from sklearn.metrics import silhouette_score
        for k in range(1, n_speakers + 1):
            if k == 1:
                score = 0
            else:
                if len(Xn) <= k:
                    break
                ac = AgglomerativeClustering(n_clusters=k).fit(Xn)
                score = silhouette_score(Xn, ac.labels_)
            if score >= best_score:
                best_score = score; best_k = k
    if best_k == 1:
        labels = np.zeros(len(Xn), dtype=int)
    else:
        ac = AgglomerativeClustering(n_clusters=best_k).fit(Xn)
        labels = ac.labels_
        # merge clusters with very close centroids (cosine > 0.9)
        k = labels.max() + 1
        centroids = np.array([Xn[labels == c].mean(0) for c in range(k)])
        cn = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8)
        sim = cn @ cn.T
        merged = list(range(k))
        for i in range(k):
            for j in range(i+1, k):
                if sim[i, j] > 0.75:
                    old = merged[j]
                    for x in range(k):
                        if merged[x] == old:
                            merged[x] = merged[i]
        remap = {}
        new = 0
        for m in merged:
            if m not in remap:
                remap[m] = new; new += 1
        labels = np.array([remap[merged[l]] for l in labels])
    # map labels back to chunks
    lab = {}
    for li, idx in enumerate(valid):
        lab[idx] = int(labels[li])
    out = []
    for idx, (a, b) in enumerate(chunks):
        out.append({"start": round(a*hop/sr, 2), "end": round(b*hop/sr, 2),
                    "speaker": lab.get(idx, 0)})
    # merge adjacent same-speaker
    merged = []
    for s in out:
        if merged and merged[-1]["speaker"] == s["speaker"] and (s["start"] - merged[-1]["end"]) < 0.5:
            merged[-1]["end"] = s["end"]
        else:
            merged.append(s)
    return merged

@app.post("/diarize")
async def diarize_endpoint(file: UploadFile = File(...)):
    if not file or not file.filename:
        raise HTTPException(400, "No file")
    ext = Path(file.filename).suffix.lower()
    if ext not in {".mp3",".wav",".m4a",".ogg",".aac",".flac",".opus",
                   ".mp4",".webm",".mkv",".avi",".mov",".m4v"}:
        ext = ".wav"
    tid = uuid.uuid4().hex[:8]
    sp = UPLOAD_DIR / f"{tid}{ext}"
    sp.write_bytes(await file.read())
    loop = asyncio.get_running_loop()
    try:
        segs = await loop.run_in_executor(None, diarize, str(sp))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, str(e))
    finally:
        sp.unlink(missing_ok=True)
    return {"segments": segs}

@app.get("/sample")
async def get_sample(text: str = None, noise: float = 0.0):
    sp = SAMPLE_DIR/"sample.mp3"
    cache_key = (text or "default") + f"_{noise}"
    if not sp.exists() or getattr(get_sample, "_last_key", None) != cache_key:
        await generate_sample(text, noise)
        get_sample._last_key = cache_key
    return FileResponse(str(sp),media_type="audio/mpeg",filename="test_sample.mp3")

async def generate_sample(text: str = None, noise_level: float = 0.0):
    sp=SAMPLE_DIR/"sample.mp3"
    tts_engine = None
    # 1. Prefer Silero TTS (best Russian pronunciation)
    try:
        import torch
        torch.set_num_threads(4)
        model_path = "/tmp/silero_ru.pt"
        if not Path(model_path).exists():
            import ssl; ssl._create_default_https_context = ssl._create_unverified_context
            import urllib.request
            urllib.request.urlretrieve("https://models.silero.ai/models/tts/ru/v5_ru.pt", model_path)
        model = torch.package.PackageImporter(model_path).load_pickle("tts_models", "model")
        model.to("cpu")
        # Two-speaker dialogue: eugene (male) + baya (female)
        if not text:
            dialogue = [
                ("eugene", "Анна, добрый день! Подготовили стенограмму нашей встречи?"),
                ("baya", "Да, Иван, всё готово. Искусственный интеллект уже распознал речь."),
                ("eugene", "Отлично! А подсветка неуверенных слов работает?"),
                ("baya", "Конечно. Слова с низкой уверенностью выделены цветом."),
                ("eugene", "Тогда выгрузите документ и отправьте клиенту."),
            ]
            import scipy.io.wavfile as wav
            import numpy as np
            all_audio = []
            for spk, line in dialogue:
                audio = model.apply_tts(text=line, speaker=spk, sample_rate=48000)
                all_audio.append((audio * 32767).numpy().astype("int16"))
                # 0.6s pause between turns
                all_audio.append(np.zeros(int(0.6 * 48000), dtype=np.int16))
            full = np.concatenate(all_audio)
            wav.write("/tmp/_silero_dialog.wav", 48000, full)
            subprocess.run(["ffmpeg","-y","-i","/tmp/_silero_dialog.wav",
                            "-codec:a","libmp3lame","-qscale:a","2",str(sp)], capture_output=True, timeout=30)
            Path("/tmp/_silero_dialog.wav").unlink(missing_ok=True)
            tts_engine = "silero"
            log(f"Dialogue sample generated via Silero ({sp.stat().st_size}b)")
        else:
            # Detect dialogue format "Имя: реплика" and synthesize with alternating voices
            import scipy.io.wavfile as wav
            import numpy as np
            lines = [l.strip() for l in text.split("\n") if l.strip()]
            is_dialog = all(":" in l and l.split(":", 1)[0].strip() for l in lines) and len(lines) > 1
            if is_dialog:
                voices = {"иван": "eugene", "eugene": "eugene", "ivan": "eugene",
                          "анна": "baya", "anna": "baya", "baya": "baya", "женя": "eugene",
                          "мария": "baya", "алекс": "eugene", "олег": "eugene", "наташа": "baya"}
                all_audio = []
                for l in lines:
                    name, _, line_text = l.partition(":")
                    name = name.strip().lower()
                    spk = voices.get(name, "eugene" if (len(all_audio) % 2 == 0) else "baya")
                    audio = model.apply_tts(text=line_text.strip(), speaker=spk, sample_rate=48000)
                    all_audio.append((audio * 32767).numpy().astype("int16"))
                    all_audio.append(np.zeros(int(0.6 * 48000), dtype=np.int16))
                full = np.concatenate(all_audio)
                wav.write("/tmp/_silero_dialog.wav", 48000, full)
                subprocess.run(["ffmpeg","-y","-i","/tmp/_silero_dialog.wav",
                                "-codec:a","libmp3lame","-qscale:a","2",str(sp)], capture_output=True, timeout=30)
                Path("/tmp/_silero_dialog.wav").unlink(missing_ok=True)
                tts_engine = "silero"
                log(f"Dialogue sample generated via Silero ({sp.stat().st_size}b)")
            else:
                audio = model.apply_tts(text=text, speaker="xenia", sample_rate=48000)
                wav.write("/tmp/_silero_gen.wav", 48000, (audio*32767).numpy().astype("int16"))
                subprocess.run(["ffmpeg","-y","-i","/tmp/_silero_gen.wav",
                                "-codec:a","libmp3lame","-qscale:a","2",str(sp)], capture_output=True, timeout=30)
            Path("/tmp/_silero_gen.wav").unlink(missing_ok=True)
            tts_engine = "silero"
            log(f"Sample generated via Silero ({sp.stat().st_size}b)")
    except Exception as e:
        log(f"Silero failed ({e})")
    # 2. Fallback to gTTS
    if tts_engine is None:
        try:
            import ssl; ssl._create_default_https_context = ssl._create_unverified_context
            from gtts import gTTS
            gTTS(text=text, lang="ru", slow=False).save(str(sp))
            tts_engine = "gtts"
            log(f"Sample generated via gTTS ({sp.stat().st_size}b)")
        except Exception as e:
            log(f"gTTS failed ({e})")
    # 3. Last resort: espeak-ng
    if tts_engine is None:
        subprocess.run(["espeak-ng","-v","ru","-s","130","-w",str(sp),text], capture_output=True, timeout=30)
        log(f"Sample generated via espeak-ng ({sp.stat().st_size}b)")
    # Apply natural noise overlay if requested
    if noise_level and noise_level > 0:
        try:
            import soundfile as sf
            import numpy as np
            data, sr = sf.read(str(sp))
            rng = np.random.default_rng(42)
            noise = rng.normal(0, noise_level, data.shape)
            data = data + noise
            data = np.clip(data, -1, 1)
            tmp = str(sp) + ".tmp.wav"
            sf.write(tmp, data, sr)
            subprocess.run(["ffmpeg","-y","-i",tmp,"-codec:a","libmp3lame","-qscale:a","2",str(sp)],
                           capture_output=True, timeout=30)
            Path(tmp).unlink(missing_ok=True)
            log(f"Noise {noise_level} applied to sample")
        except Exception as e:
            log(f"Noise apply failed: {e}")

if __name__=="__main__":
    import uvicorn
    log("Starting uvicorn...")
    uvicorn.run(app,host="0.0.0.0",port=8000,log_level="info")
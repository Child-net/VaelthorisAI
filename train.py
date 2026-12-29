"""train.py - streaming (letöltés nélküli) tanítás, automatikus checkpoint + folytatás.

Használat:
    python train.py                       # alapértelmezett (T4-re hangolt) beállítások
    python train.py --max_steps 200000

Környezeti változók (mind opcionális):
    OUT_DIR   - hova mentsen (alapból: Google Drive /MyDrive/minigpt, ha elérhető)
    HF_TOKEN  - ha be van állítva, a checkpointot a Hugging Face Hubra is feltölti
    HF_REPO   - pl. "felhasznalonev/minigpt-hu-en" (alapból automatikus)
"""
import os
import sys
import time
import math
import random
import argparse
import threading
import queue

import torch

from model import GPT, GPTConfig

SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>"]

# (dataset, config, split, súly) - mind streaming módban, semmit sem tölt le a lemezre
SOURCES = [
    ("HuggingFaceFW/fineweb-2", "hun_Latn", "train", 0.35),   # magyar web (több száz GB)
    ("wikimedia/wikipedia", "20231101.hu", "train", 0.25),     # magyar Wikipedia
    ("HuggingFaceFW/fineweb", "default", "train", 0.30),       # angol web (több TB)
    ("wikimedia/wikipedia", "20231101.en", "train", 0.10),     # angol Wikipedia
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------
# Tokenek / tárhely
# ----------------------------------------------------------------------------
def get_hf_token():
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        try:
            from google.colab import userdata  # Colab Secrets
            tok = userdata.get("HF_TOKEN")
            if tok:
                os.environ["HF_TOKEN"] = tok
        except Exception:
            pass
    return tok or None


def setup_out_dir():
    out = os.environ.get("OUT_DIR")
    if not out:
        if os.path.isdir("/content/drive/MyDrive"):
            out = "/content/drive/MyDrive/minigpt"
        elif os.path.isdir("/content"):
            try:
                from google.colab import drive
                drive.mount("/content/drive")
                out = "/content/drive/MyDrive/minigpt"
            except Exception as e:
                log("Drive nem csatolható ({}), ideiglenes /content/minigpt_out lesz.".format(e))
                out = "/content/minigpt_out"
        else:
            out = "./minigpt_out"
    os.makedirs(out, exist_ok=True)
    return out


class HFSync:
    FILES = ["ckpt.pt", "model_only.pt", "tokenizer.json"]

    def __init__(self, token):
        self.enabled = False
        if not token:
            return
        try:
            from huggingface_hub import HfApi
            self.token = token
            self.api = HfApi(token=token)
            repo = os.environ.get("HF_REPO")
            if not repo:
                repo = "{}/minigpt-hu-en".format(self.api.whoami()["name"])
            self.repo = repo
            self.api.create_repo(repo, private=True, exist_ok=True)
            self.enabled = True
            log("HF Hub szinkron bekapcsolva:", repo)
        except Exception as e:
            log("HF Hub inicializálás sikertelen:", e)

    def pull(self, out_dir):
        from huggingface_hub import hf_hub_download
        for f in self.FILES:
            try:
                hf_hub_download(self.repo, f, local_dir=out_dir, token=self.token)
                log("HF-ről letöltve:", f)
            except Exception:
                pass

    def push(self, out_dir, files=None):
        for f in files or self.FILES:
            p = os.path.join(out_dir, f)
            if os.path.exists(p):
                try:
                    self.api.upload_file(path_or_fileobj=p, path_in_repo=f, repo_id=self.repo)
                except Exception as e:
                    log("HF feltöltés hiba ({}): {}".format(f, e))
        log("HF Hubra feltöltve.")


# ----------------------------------------------------------------------------
# Streaming adatforrás
# ----------------------------------------------------------------------------
def open_stream(src, seed, token):
    from datasets import load_dataset
    path, name, split, _ = src
    ds = load_dataset(path, name, split=split, streaming=True, token=token)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    return iter(ds)


def mixed_text_stream(seed, token):
    """Végtelen szöveg-generátor, a források között súlyozva váltogat."""
    rng = random.Random(seed)
    n = len(SOURCES)
    weights = [s[3] for s in SOURCES]
    iters = [None] * n
    reopen = [0] * n
    while True:
        i = rng.choices(range(n), weights)[0]
        try:
            if iters[i] is None:
                iters[i] = open_stream(SOURCES[i], seed + 1000 * i + reopen[i], token)
                reopen[i] += 1
            ex = next(iters[i])
            text = ex.get("text")
            if text and len(text) > 200:
                yield text
        except StopIteration:
            iters[i] = None
        except Exception as e:
            log("Stream hiba ({}): {} - újrapróbálom".format(SOURCES[i][0], str(e)[:200]))
            iters[i] = None
            time.sleep(5)


# ----------------------------------------------------------------------------
# Saját tokenizer (byte-level BPE) - a streamből tanítva
# ----------------------------------------------------------------------------
def train_tokenizer(path, vocab_size, token, n_docs=30000):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    log("Tokenizer tanítása a streamből ({} dokumentum)...".format(n_docs))

    def it():
        for k, t in enumerate(mixed_text_stream(12345, token)):
            if k >= n_docs:
                break
            yield t[:4000]

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(it(), trainer)
    tok.save(path)
    log("Tokenizer mentve:", path, "- szótár:", tok.get_vocab_size())


class StreamLoader:
    """Háttérszálas tokenizálás + csomagolás (packing) fix hosszú blokkokba."""

    def __init__(self, tok, block_size, batch_size, seed, token, prefetch=8):
        self.tok, self.block, self.bs = tok, block_size, batch_size
        self.seed, self.token = seed, token
        self.eos = tok.token_to_id("<|endoftext|>")
        self.q = queue.Queue(maxsize=prefetch)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        need = self.bs * (self.block + 1)
        buf, texts = [], []
        for text in mixed_text_stream(self.seed, self.token):
            texts.append(text)
            if len(texts) < 64:
                continue
            for e in self.tok.encode_batch(texts):
                buf.extend(e.ids)
                buf.append(self.eos)
            texts = []
            while len(buf) >= need:
                chunk = torch.tensor(buf[:need], dtype=torch.long).view(self.bs, self.block + 1)
                del buf[:need]
                self.q.put((chunk[:, :-1].contiguous(), chunk[:, 1:].contiguous()))

    def get(self):
        return self.q.get()


# ----------------------------------------------------------------------------
# Checkpoint
# ----------------------------------------------------------------------------
def save_checkpoint(out_dir, model, opt, scaler, step, cfg, tokens_seen, hf):
    cfg_d = dict(cfg.__dict__)
    path = os.path.join(out_dir, "ckpt.pt")
    tmp = path + ".tmp"
    torch.save({
        "model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
        "step": step, "config": cfg_d, "tokens_seen": tokens_seen,
    }, tmp)
    os.replace(tmp, path)

    mo = os.path.join(out_dir, "model_only.pt")
    torch.save({
        "model": {k: v.half() for k, v in model.state_dict().items()},
        "config": cfg_d, "step": step,
    }, mo + ".tmp")
    os.replace(mo + ".tmp", mo)
    log("Checkpoint mentve (lépés {}): {}".format(step, out_dir))
    if hf.enabled:
        hf.push(out_dir)


@torch.no_grad()
def sample_text(model, tok, device, prompt, n=60):
    model.eval()
    ids = torch.tensor([tok.encode(prompt).ids], device=device)
    out = []
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
        for t in model.generate_stream(ids, n, temperature=0.8, top_k=40):
            out.append(t)
    model.train()
    return prompt + tok.decode(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_steps", type=int, default=100000)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--block_size", type=int, default=512)
    ap.add_argument("--n_layer", type=int, default=8)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--n_embd", type=int, default=512)
    ap.add_argument("--vocab_size", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    if device == "cpu":
        log("FIGYELEM: nincs GPU! Colab: Futtatókörnyezet -> Módosítás -> T4 GPU")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    token = get_hf_token()
    out_dir = setup_out_dir()
    log("Kimeneti mappa:", out_dir)
    hf = HFSync(token)

    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    tok_path = os.path.join(out_dir, "tokenizer.json")
    if hf.enabled and not os.path.exists(ckpt_path):
        hf.pull(out_dir)

    from tokenizers import Tokenizer
    if not os.path.exists(tok_path):
        train_tokenizer(tok_path, args.vocab_size, token)
        if hf.enabled:
            hf.push(out_dir, ["tokenizer.json"])
    tok = Tokenizer.from_file(tok_path)

    step, tokens_seen, ckpt = 0, 0, None
    if os.path.exists(ckpt_path):
        log("Checkpoint megtalálva, folytatás...")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = GPTConfig(**ckpt["config"])
        step, tokens_seen = ckpt["step"], ckpt.get("tokens_seen", 0)
    else:
        cfg = GPTConfig(vocab_size=tok.get_vocab_size(), block_size=args.block_size,
                        n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)

    model = GPT(cfg).to(device)
    opt = model.configure_optimizer(args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        scaler.load_state_dict(ckpt["scaler"])
        del ckpt
        log("Folytatás a(z) {}. lépéstől ({:.1f}M token már látva).".format(step, tokens_seen / 1e6))
    log("Modell paraméterek: {:.1f}M".format(model.num_params() / 1e6))
    model.train()

    # más adatot lásson folytatáskor: a seed a lépésszámtól is függ
    loader = StreamLoader(tok, cfg.block_size, args.batch_size, args.seed + step, token)

    min_lr = args.lr * 0.1

    def get_lr(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        prog = min(1.0, (s - args.warmup) / max(1, args.max_steps - args.warmup))
        return min_lr + 0.5 * (1 + math.cos(math.pi * prog)) * (args.lr - min_lr)

    tokens_per_step = args.batch_size * args.grad_accum * cfg.block_size
    t0 = time.time()
    try:
        while step < args.max_steps:
            lr = get_lr(step)
            for g in opt.param_groups:
                g["lr"] = lr
            loss_acc = 0.0
            for _ in range(args.grad_accum):
                x, y = loader.get()
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    _, loss = model(x, y)
                scaler.scale(loss / args.grad_accum).backward()
                loss_acc += loss.item() / args.grad_accum
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            tokens_seen += tokens_per_step

            if step % args.log_every == 0:
                dt = time.time() - t0
                t0 = time.time()
                log("lépés {:6d} | loss {:.4f} | lr {:.2e} | {:.0f} tok/s | {:.1f}M token".format(
                    step, loss_acc, lr, tokens_per_step * args.log_every / dt, tokens_seen / 1e6))

            if step % args.save_every == 0:
                save_checkpoint(out_dir, model, opt, scaler, step, cfg, tokens_seen, hf)
                log("MINTA:", repr(sample_text(model, tok, device, "A magyar nyelv ")))
                log("SAMPLE:", repr(sample_text(model, tok, device, "The history of ")))
                t0 = time.time()
    except KeyboardInterrupt:
        log("Megszakítva - mentés...")
    save_checkpoint(out_dir, model, opt, scaler, step, cfg, tokens_seen, hf)
    log("Kész.")


if __name__ == "__main__":
    main()

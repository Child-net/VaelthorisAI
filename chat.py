"""chat.py - beszélgess a saját, betanított Mini-GPT modelleddel.

Használat:
    python chat.py                                   # automatikusan megkeresi a súlyokat
    python chat.py --dir /content/drive/MyDrive/minigpt
    python chat.py --raw                             # sima szövegfolytatás

Parancsok chat közben: /reset  /raw  /temp 0.7  /len 200  /exit

Megjegyzés: a modell előtanított nyelvi modell (nem instrukció-finomhangolt),
ezért a "chat" egy beszélgetés-szerű prompt folytatása. Minél tovább tanítod, annál jobb.
"""
import os
import sys
import argparse

import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig

SYSTEM = ("Az alábbi egy beszélgetés egy felhasználó és egy segítőkész, udvarias "
          "mesterséges intelligencia asszisztens között. Az asszisztens magyarul válaszol.\n\n")
STOP = "\nFelhasználó:"


def find_dir(arg):
    cands = [arg, os.environ.get("OUT_DIR"), "/content/drive/MyDrive/minigpt",
             "/content/minigpt_out", "./minigpt_out", "."]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "tokenizer.json")) and (
                os.path.exists(os.path.join(c, "model_only.pt")) or
                os.path.exists(os.path.join(c, "ckpt.pt"))):
            return c
    repo = os.environ.get("HF_REPO")
    if repo:
        from huggingface_hub import hf_hub_download
        os.makedirs("minigpt_out", exist_ok=True)
        for f in ["model_only.pt", "tokenizer.json"]:
            hf_hub_download(repo, f, local_dir="minigpt_out", token=os.environ.get("HF_TOKEN"))
        return "minigpt_out"
    sys.exit("Nem találom a súlyokat. Add meg: --dir <mappa> (ahol a tokenizer.json és model_only.pt van)")


def load(dir_, device):
    path = os.path.join(dir_, "model_only.pt")
    if not os.path.exists(path):
        path = os.path.join(dir_, "ckpt.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["config"])
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    tok = Tokenizer.from_file(os.path.join(dir_, "tokenizer.json"))
    print("Betöltve: {} | lépés: {} | {:.1f}M paraméter".format(path, ck.get("step"), model.num_params() / 1e6))
    return model, tok, cfg


def safe_text(text, stop):
    """Visszatartja a végéről azt, ami a stop-szöveg eleje lehet."""
    for k in range(len(stop) - 1, 0, -1):
        if text.endswith(stop[:k]):
            return text[:-k]
    return text


def stream_reply(model, tok, device, prompt, max_new, temp, stop=None, top_k=50, top_p=0.95, rep=1.1):
    eos = tok.token_to_id("<|endoftext|>")
    ids = tok.encode(prompt).ids
    ids = ids[-(model.cfg.block_size - 8):]
    x = torch.tensor([ids], device=device)
    out, printed = [], ""
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
        for t in model.generate_stream(x, max_new, temperature=temp, top_k=top_k, top_p=top_p,
                                       repetition_penalty=rep, eos_id=eos):
            if t == eos:
                break
            out.append(t)
            text = tok.decode(out)
            if text.endswith("\ufffd"):
                continue
            stopped = False
            if stop and stop in text:
                text = text.split(stop)[0]
                stopped = True
            shown = text if stopped or not stop else safe_text(text, stop)
            if len(shown) > len(printed):
                print(shown[len(printed):], end="", flush=True)
                printed = shown
            if stopped:
                break
    text = tok.decode(out)
    if stop and stop in text:
        text = text.split(stop)[0]
    if len(text) > len(printed):
        print(text[len(printed):], end="", flush=True)
    print()
    return text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None)
    ap.add_argument("--raw", action="store_true", help="sima szövegfolytatás chat helyett")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--len", type=int, default=150)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, cfg = load(find_dir(args.dir), device)
    raw, temp, max_new, history = args.raw, args.temp, args.len, []
    print("Parancsok: /reset /raw /temp 0.7 /len 200 /exit\n")

    while True:
        try:
            user = input("Te: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/reset":
            history = []
            print("[előzmények törölve]")
            continue
        if user == "/raw":
            raw = not raw
            print("[raw mód: {}]".format(raw))
            continue
        if user.startswith("/temp"):
            try:
                temp = float(user.split()[1])
                print("[hőmérséklet: {}]".format(temp))
            except Exception:
                print("Használat: /temp 0.7")
            continue
        if user.startswith("/len"):
            try:
                max_new = int(user.split()[1])
                print("[max hossz: {}]".format(max_new))
            except Exception:
                print("Használat: /len 200")
            continue

        if raw:
            print(user, end="", flush=True)
            stream_reply(model, tok, device, user, max_new, temp)
            continue

        budget = cfg.block_size - max_new - 16
        while True:
            prompt = SYSTEM + "".join("Felhasználó: {}\nAsszisztens: {}\n".format(u, a) for u, a in history)
            prompt += "Felhasználó: {}\nAsszisztens:".format(user)
            if len(tok.encode(prompt).ids) <= budget or not history:
                break
            history.pop(0)
        print("AI:", end="", flush=True)
        reply = stream_reply(model, tok, device, prompt, max_new, temp, stop=STOP)
        history.append((user, reply))


if __name__ == "__main__":
    main()

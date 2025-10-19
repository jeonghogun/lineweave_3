from pathlib import Path
import json, hashlib
PUNCTS = set(list(".,?!:;'\"()[]{}-"))

def tokenize(text:str):
    out, buf = [], []
    for ch in text:
        if ch.isspace():
            if buf: out.append("".join(buf)); buf=[]
            out.append(ch)  # 공백 자체 보존
        elif ch in PUNCTS:
            if buf: out.append("".join(buf)); buf=[]
            out.append(ch)
        else:
            buf.append(ch)
    if buf: out.append("".join(buf))
    return out

def detokenize(toks):
    # 공백 토큰은 그대로 이어붙임
    return "".join(toks)

def label_punct(tok:str):
    if tok.strip()=="":
        return "space"
    if tok in {".",",","?","!"}:
        return tok
    return "other" if any(c in PUNCTS for c in tok) else "word"

def sha256_file(path:Path)->str:
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()

def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path,"w",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)


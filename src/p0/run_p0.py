#!/usr/bin/env python3
import sys, json, argparse, collections
from pathlib import Path
from src.io.utils import tokenize, detokenize, label_punct, sha256_file, save_json
from src.io.schema import assert_valid

def roundtrip_f1(lines):
    tp=fp=fn=0
    for line in lines:
        toks = tokenize(line.rstrip("\n"))
        rec = detokenize(toks)
        # 토큰 경계 기준 F1: 원문과 재구성 후 다시 토크나이즈해 비교
        t1 = toks
        t2 = tokenize(rec)
        s1 = collections.Counter(t1)
        s2 = collections.Counter(t2)
        common = list((s1 & s2).elements())
        tp += len(common)
        fp += sum((s2 - s1).values())
        fn += sum((s1 - s2).values())
    prec = tp/(tp+fp) if (tp+fp)>0 else 1.0
    rec  = tp/(tp+fn) if (tp+fn)>0 else 1.0
    f1 = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 1.0
    return f1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="입력 텍스트 파일(UTF-8, 한 줄=한 문장)")
    ap.add_argument("--embeddings", help="npy 경로", default=None)
    ap.add_argument("--vocab", help="vocab.txt 경로", default=None)
    ap.add_argument("--outdir", default="artifacts/p0")
    ap.add_argument("--manifest", default="manifest.json")
    args = ap.parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    lines = Path(args.corpus).read_text(encoding="utf-8").splitlines()

    # 1) 토크나이즈/라벨
    tokens = [tokenize(s) for s in lines]
    labels = [[label_punct(t) for t in toks] for toks in tokens]

    # 2) 라운드트립
    f1 = roundtrip_f1(lines)
    if f1 < 0.99:
        print(f"[gate] roundtrip F1 fail: {f1:.4f} < 0.99", file=sys.stderr)
        sys.exit(1)

    # 3) 빈도
    freq = collections.Counter(
        tok.lower()
        for toks in tokens
        for tok in toks
        if tok.strip()!="" and label_punct(tok)=="word"
    )

    # 4) 산출물(코퍼스 토큰, 라벨, 빈도)
    save_json(f"{args.outdir}/tokens.json", {"schema_version":"1.0.0","tokens":tokens})
    save_json(f"{args.outdir}/labels.json", {"schema_version":"1.0.0","labels":labels})
    save_json(f"{args.outdir}/freq.json", {"schema_version":"1.0.0","freq":freq})

    # 5) 스키마 검증
    from pathlib import Path as _P
    assert_valid(json.loads(_P(f"{args.outdir}/tokens.json").read_text(encoding="utf-8")), "corpus")
    assert_valid(json.loads(_P(f"{args.outdir}/labels.json").read_text(encoding="utf-8")), "punct.labels")

    # 6) 임베딩(옵션)
    emb_meta = None
    if args.embeddings and args.vocab and Path(args.embeddings).exists() and Path(args.vocab).exists():
        import numpy as np
        mat = np.load(args.embeddings)
        vocab = Path(args.vocab).read_text(encoding="utf-8").splitlines()
        emb_meta = {"schema_version":"1.0.0","version":"0.1.0","dim":int(mat.shape[1]),
                    "vocab":vocab[:10], "size":int(mat.shape[0])}
        # 저장은 메타만
        save_json(f"{args.outdir}/embeddings_meta.json", emb_meta)
        assert_valid(json.loads(Path(f"{args.outdir}/embeddings_meta.json").read_text(encoding="utf-8")), "embeddings")

    # 7) 매니페스트
    man = {"schema_version":"1.0.0","artifacts":{}}
    for fp in ["tokens.json","labels.json","freq.json","embeddings_meta.json"]:
        p = Path(args.outdir)/fp
        if p.exists():
            man["artifacts"][str(p)] = {"sha256": sha256_file(p)}
    save_json(args.manifest, man)

    print(f"[ok] P0 done. F1={f1:.4f}. artifacts={list(man['artifacts'].keys())}")

if __name__=="__main__":
    main()


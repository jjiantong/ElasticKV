import argparse
import json
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer


def load_wikitext2_text():
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    return "\n\n".join(x["text"] for x in ds if x["text"].strip())


def iter_c4_texts():
    ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    for x in ds:
        text = x.get("text", "")
        if text and text.strip():
            yield text


def write_windows_from_ids(all_ids, tokenizer, out_path, seq_len, stride, max_target_tokens):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_windows = 0
    n_target = 0
    prev_end = 0

    with out_path.open("w") as f:
        for begin in range(0, len(all_ids), stride):
            end = min(begin + seq_len, len(all_ids))
            target_tokens = end - prev_end

            if target_tokens <= 0:
                continue

            if max_target_tokens > 0 and n_target + target_tokens > max_target_tokens:
                break

            window_ids = all_ids[begin:end]
            prompt = tokenizer.decode(window_ids, skip_special_tokens=False)

            target_begin = prev_end
            target_offset = target_begin - begin

            item = {
                "id": n_windows,
                "begin": begin,
                "end": end,
                "target_begin": target_begin,
                "target_offset": target_offset,
                "num_window_tokens": len(window_ids),
                "num_target_tokens": target_tokens,
                "prompt_token_ids": window_ids,
                "prompt": prompt,
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

            n_windows += 1
            n_target += target_tokens
            prev_end = end

            if end == len(all_ids):
                break

    print(f"Wrote {n_windows} windows to {out_path}")
    print(f"Target tokens: {n_target}")
    print(f"Total encoded source tokens: {len(all_ids)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["wikitext2", "c4"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--stride", type=int, default=1024)
    parser.add_argument("--max-target-tokens", type=int, default=-1)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    if args.dataset == "wikitext2":
        text = load_wikitext2_text()
        all_ids = tokenizer.encode(text, add_special_tokens=False)
    else:
        all_ids = []
        target_total_needed = args.max_target_tokens if args.max_target_tokens > 0 else 1_000_000
        min_source_tokens = target_total_needed + args.seq_len + args.stride * 8

        eos_id = tokenizer.eos_token_id

        for text in iter_c4_texts():
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                continue
            all_ids.extend(ids)
            if eos_id is not None:
                all_ids.append(eos_id)
            if len(all_ids) >= min_source_tokens:
                break

        print(f"Collected C4 source tokens: {len(all_ids)}")

    write_windows_from_ids(
        all_ids=all_ids,
        tokenizer=tokenizer,
        out_path=args.out,
        seq_len=args.seq_len,
        stride=args.stride,
        max_target_tokens=args.max_target_tokens,
    )


if __name__ == "__main__":
    main()

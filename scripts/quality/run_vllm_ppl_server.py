import argparse
import asyncio
import json
import math
import time
from pathlib import Path

import aiohttp
from tqdm import tqdm


def extract_prompt_logprobs(resp_json):
    choice = resp_json["choices"][0]

    if "prompt_logprobs" in choice and choice["prompt_logprobs"] is not None:
        return choice["prompt_logprobs"]

    if "logprobs" in choice and choice["logprobs"] is not None:
        lp = choice["logprobs"]
        if isinstance(lp, dict) and "prompt_logprobs" in lp:
            return lp["prompt_logprobs"]

    raise RuntimeError(f"Cannot find prompt_logprobs. Choice keys: {choice.keys()}")


def extract_prompt_token_ids(resp_json, item):
    choice = resp_json["choices"][0]
    prompt_token_ids = choice.get("prompt_token_ids")
    if prompt_token_ids is not None:
        return prompt_token_ids

    prompt_token_ids = item.get("prompt_token_ids")
    if prompt_token_ids is not None:
        return prompt_token_ids

    raise RuntimeError(
        "Cannot find prompt_token_ids in response or input item. "
        "Regenerate the window JSONL with prepare_ppl_windows.py."
    )


def extract_selected_logprob(entry, token_id):
    if entry is None:
        return None

    if not isinstance(entry, dict):
        raise RuntimeError(f"Unexpected prompt_logprobs entry type: {type(entry)}")

    for key in (token_id, str(token_id)):
        if key not in entry:
            continue
        value = entry[key]
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, dict) and isinstance(value.get("logprob"), (int, float)):
            return float(value["logprob"])
        raise RuntimeError(
            f"Prompt token {token_id} exists in entry but has unsupported payload: {value}"
        )

    available = list(entry.keys())[:8]
    raise RuntimeError(
        f"Prompt token {token_id} not found in prompt_logprobs entry. "
        f"Available keys sample: {available}"
    )


async def send_one(session, url, model, item, max_tokens, prompt_logprobs):
    prompt_token_ids = item.get("prompt_token_ids")
    if prompt_token_ids is None:
        raise RuntimeError(
            "Input item is missing prompt_token_ids. "
            "Regenerate the window JSONL with prepare_ppl_windows.py."
        )

    payload = {
        "model": model,
        "prompt": prompt_token_ids,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1.0,
        "stream": False,
        "prompt_logprobs": prompt_logprobs,
        "add_special_tokens": False,
        "return_token_ids": True,
    }

    t0 = time.time()
    async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=900)) as r:
        text = await r.text()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {text[:2000]}")
        resp = json.loads(text)
    latency = time.time() - t0

    plps = extract_prompt_logprobs(resp)
    resp_prompt_token_ids = extract_prompt_token_ids(resp, item)

    if len(resp_prompt_token_ids) != item["num_window_tokens"]:
        raise RuntimeError(
            f"prompt_token_ids length {len(resp_prompt_token_ids)} != "
            f"num_window_tokens {item['num_window_tokens']} for window id={item['id']}. "
            "This indicates prompt tokenization mismatch."
        )
    if len(plps) != len(resp_prompt_token_ids):
        raise RuntimeError(
            f"prompt_logprobs length {len(plps)} != prompt_token_ids length {len(resp_prompt_token_ids)} "
            f"for window id={item['id']}."
        )
    if prompt_token_ids != resp_prompt_token_ids:
        raise RuntimeError(
            f"Response prompt_token_ids do not match input prompt_token_ids for window id={item['id']}."
        )

    start = item["target_offset"]
    end = item["target_offset"] + item["num_target_tokens"]

    if end > len(plps):
        raise RuntimeError(
            f"target end {end} exceeds prompt_logprobs length {len(plps)} "
            f"for window id={item['id']}."
        )

    total_nll = 0.0
    total_tokens = 0

    for pos in range(start, end):
        # The first global token has no context-conditioned logprob.
        if item["begin"] + pos == 0:
            continue

        token_id = resp_prompt_token_ids[pos]
        lp = extract_selected_logprob(plps[pos], token_id)
        if lp is None:
            continue

        total_nll += -lp
        total_tokens += 1

    return {
        "id": item["id"],
        "nll": total_nll,
        "tokens": total_tokens,
        "latency": latency,
    }


async def main_async(args):
    url = args.base_url.rstrip("/") + "/completions"

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    items = []
    with open(args.input) as f:
        for line in f:
            items.append(json.loads(line))

    if args.limit > 0:
        items = items[:args.limit]

    sem = asyncio.Semaphore(args.concurrency)
    results = []

    async with aiohttp.ClientSession() as session:
        async def wrapped(item):
            async with sem:
                return await send_one(
                    session=session,
                    url=url,
                    model=args.model,
                    item=item,
                    max_tokens=args.max_tokens,
                    prompt_logprobs=args.prompt_logprobs,
                )

        tasks = [asyncio.create_task(wrapped(item)) for item in items]
        try:
            for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks)):
                results.append(await coro)
        except Exception:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    results.sort(key=lambda x: x["id"])

    total_nll = sum(x["nll"] for x in results)
    total_tokens = sum(x["tokens"] for x in results)
    if total_tokens <= 0:
        raise RuntimeError("No target tokens were scored.")
    nll_per_token = total_nll / total_tokens
    ppl = math.exp(nll_per_token)

    summary = {
        "model": args.model,
        "input": args.input,
        "num_windows": len(results),
        "total_nll": total_nll,
        "total_tokens": total_tokens,
        "nll_per_token": nll_per_token,
        "ppl": ppl,
        "concurrency": args.concurrency,
        "avg_request_latency_s": sum(x["latency"] for x in results) / len(results),
    }

    print(json.dumps(summary, indent=2))

    with output.open("x") as f:
        json.dump({"summary": summary, "per_window": results}, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--prompt-logprobs", type=int, default=1)
    args = parser.parse_args()

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

"""Estimate exact bucket occupancy for the unsigned BPE model in tokenizer.json."""
import argparse
import json
from pathlib import Path


def crc32c_table():
    table = []
    for byte in range(256):
        value = byte
        for _ in range(8):
            value = (value >> 1) ^ (0x82F63B78 if value & 1 else 0)
        table.append(value)
    return table


def crc32c(table, word):
    crc = 0
    for _ in range(8):
        crc = table[(crc ^ word) & 255] ^ (crc >> 8)
        word >>= 8
    return crc


def examine(model):
    if model.get("continuing_subword_prefix") not in (None, ""):
        raise ValueError("Expected a BPE model without a continuation prefix")
    vocab = model["vocab"]
    merges = {}
    for rank, pair in enumerate(model["merges"]):
        left, right = pair.split(" ", 1) if isinstance(pair, str) else pair
        if left not in vocab or right not in vocab or left + right not in vocab:
            raise ValueError("Expected complete BPE merge triples")
        merges[left, right] = rank, left + right
    first_rank = {}
    for rank, product in merges.values():
        first_rank[product] = min(rank, first_rank.get(product, rank))
    tokens = sorted(vocab.keys() - first_rank.keys(), key=vocab.__getitem__)
    tokens.extend(sorted(first_rank, key=first_rank.__getitem__))
    internal = {token: i for i, token in enumerate(tokens)}
    cold = [(internal[left], internal[right], rank, internal[product])
            for (left, right), (rank, product) in merges.items()
            if internal[left] | internal[right] >= 512]
    symbol_bits = max(max(a | b for a, b, _, _ in cold), max(p for _, _, _, p in cold)).bit_length()
    rank_bits = max(rank for _, _, rank, _ in cold).bit_length()
    biases = {product - rank for _, _, rank, product in cold}
    bucket_bits = ((len(cold) + 5) // 6 - 1).bit_length()
    buckets = 1 << bucket_bits
    bucket_mask = buckets - 1
    pair_mask = (1 << (2 * symbol_bits)) - 1
    table = crc32c_table()
    counts = {name: [0] * buckets for name in ("original", "extra_xor", "crc32c")}
    four_bucket_bits = ((len(cold) + 2) // 3 - 1).bit_length()
    four_buckets = 1 << four_bucket_bits
    four_counts = [0] * four_buckets
    for a, b, _, _ in cold:
        packed = (a << symbol_bits) | b
        mixed = ((packed ^ (packed >> symbol_bits)) * 0x9E3779B97F4A7C15) & pair_mask
        counts["original"][mixed & bucket_mask] += 1
        counts["extra_xor"][(mixed ^ (mixed >> symbol_bits)) & bucket_mask] += 1
        crc = crc32c(table, packed >> bucket_bits)
        counts["crc32c"][(packed ^ crc) & bucket_mask] += 1
        crc_four = crc32c(table, packed >> four_bucket_bits)
        four_counts[(packed ^ crc_four) & (four_buckets - 1)] += 1
    layouts = {name: {"overflow_entries": sum(max(0, n - 8) for n in sizes),
                      "max_bucket": max(sizes), "overflow_buckets": sum(n > 8 for n in sizes)}
               for name, sizes in counts.items()}
    layouts["crc32c_four"] = {"overflow_entries": sum(max(0, n - 4) for n in four_counts),
                              "max_bucket": max(four_counts), "overflow_buckets": sum(n > 4 for n in four_counts),
                              "buckets": four_buckets, "bucket_bytes": four_buckets * 32}
    return dict(cold_keys=len(cold), products=len(first_rank), alphabet=len(vocab) - len(first_rank),
                rank_to_product_bias=next(iter(biases)) if len(biases) == 1 else None,
                buckets=buckets, bucket_bytes=buckets * 64,
                symbol_bits=symbol_bits, rank_bits=rank_bits,
                tag_bits=2 * symbol_bits - bucket_bits, layouts=layouts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    print(json.dumps(examine(json.loads(args.model.read_text())["model"]), indent=2))

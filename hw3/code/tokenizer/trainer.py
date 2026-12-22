"""Exact incremental byte-BPE training for HW3 Part One.

Only training is replaced: encoding, decoding and JSON format stay compatible
with bpe.ByteBPETokenizer. Weighted pair counts include overlapping
positions; merges are left-to-right/nonoverlapping. Ties choose the largest
lexicographic bytes pair.
"""

from collections import Counter, defaultdict
import heapq

from .bpe import merge_tokens, pretokenize


class Candidate:
    __slots__ = ("count", "pair")

    def __init__(self, count, pair):
        self.count = count
        self.pair = pair

    def __lt__(self, other):
        # heapq is a min heap: reverse both required priority comparisons.
        return (self.count, self.pair) > (other.count, other.pair)


def counts_from_documents(documents):
    pieces = Counter()
    for text in documents:
        pieces.update(pretokenize(text))
    return {
        tuple(bytes([value]) for value in piece.encode("utf-8")): count
        for piece, count in pieces.items()
    }


def train_bpe_incremental(pretoken_counts, vocab_size, progress=False):
    if vocab_size < 256:
        raise ValueError("The vocabulary includes all 256 base byte tokens.")
    vocab = {index: bytes([index]) for index in range(256)}
    merges = []
    # Equal output sequences can remain separate IDs: their frequency-weighted
    # contributions are still added, exactly as if physically coalesced.
    sequences = list(pretoken_counts)
    weights = list(pretoken_counts.values())
    pair_counts = Counter()
    containing = defaultdict(set)
    for index, (sequence, weight) in enumerate(zip(sequences, weights)):
        local = Counter(zip(sequence, sequence[1:]))
        for pair, count in local.items():
            pair_counts[pair] += count * weight
            containing[pair].add(index)
    heap = [Candidate(count, pair) for pair, count in pair_counts.items()]
    heapq.heapify(heap)
    while len(vocab) < vocab_size and pair_counts:
        while heap:
            candidate = heapq.heappop(heap)
            if pair_counts.get(candidate.pair, 0) == candidate.count:
                pair = candidate.pair
                break
        else:
            raise AssertionError("Nonempty pair counts without a valid heap candidate")
        affected = tuple(containing[pair])
        delta = Counter()
        for index in affected:
            sequence = sequences[index]
            old_counts = Counter(zip(sequence, sequence[1:]))
            merged = merge_tokens(sequence, pair)
            new_counts = Counter(zip(merged, merged[1:]))
            sequences[index] = merged
            for old_pair, count in old_counts.items():
                delta[old_pair] -= count * weights[index]
                containing[old_pair].discard(index)
            for new_pair, count in new_counts.items():
                delta[new_pair] += count * weights[index]
                containing[new_pair].add(index)
        for changed_pair, change in delta.items():
            new_count = pair_counts.get(changed_pair, 0) + change
            assert new_count >= 0
            if new_count:
                pair_counts[changed_pair] = new_count
                if change:
                    heapq.heappush(heap, Candidate(new_count, changed_pair))
            else:
                pair_counts.pop(changed_pair, None)
                containing.pop(changed_pair, None)
        vocab[len(vocab)] = pair[0] + pair[1]
        merges.append(pair)
        if len(heap) > 8 * len(pair_counts) + 100000:
            heap = [Candidate(count, pair) for pair, count in pair_counts.items()]
            heapq.heapify(heap)
        if progress and (len(merges) % 1000 == 0 or len(vocab) == vocab_size):
            print(f"BPE vocabulary: {len(vocab):,}/{vocab_size:,}", flush=True)
    return vocab, merges

from email.mime import text
import os
from typing import BinaryIO
from cs336_basics.pretokenization_example import find_chunk_boundaries
from collections import Counter
from multiprocessing import Manager, Process, Queue
from queue import Empty
from typing import List, Tuple, Dict, Set
import regex
from collections import defaultdict
#https://www.geeksforgeeks.org/python/pass-by-reference-vs-value-in-python/
def init_pair_dict(pair_dict, pretokenization_dict):
    for key, value in pretokenization_dict.items():#((l,o,w,e,r),10),((a),10)
        for idx in range(len(key) - 1):#(l,o,w,e,r)
            idx_first = idx
            idx_second = idx if len(key) == 1 else idx + 1
            if key[idx_first:idx_second+1] in pair_dict:
                pair_dict[key[idx_first:idx_second+1]] += value
            else:
                pair_dict[key[idx_first:idx_second+1]]=value

def find_merge(merges, pair_dict):
    max_value_key = max(pair_dict.items(), key=lambda x: (x[1], x[0]))[0]
    merges.append(max_value_key)

def update_pair(merges, pair_dict, pretokenization_dict):
    best_pair = merges[-1]
    impacted_words = [key for key in pretokenization_dict if any(key[i:i+2] == best_pair for i in range(len(key)-1))]
    for word in impacted_words:
        all_best_pair_positions = [i for i in range(len(word) - 1) if word[i:i+2] == best_pair]
        #update pair_dict
        for position in all_best_pair_positions:
            left_impacted_pair = word[position-1:position+1] if position-1 >= 0 else None
            right_impacted_pair = word[position+1:position+3] if position+3 <= len(word) else None
            if left_impacted_pair in pair_dict:
                pair_dict[left_impacted_pair] -= pretokenization_dict[word]
                new_pair = (word[position-1],best_pair[0]+best_pair[1])
                if new_pair in pair_dict:
                    pair_dict[new_pair] += pretokenization_dict[word]
                else:
                    pair_dict[new_pair] = pretokenization_dict[word]
            if right_impacted_pair in pair_dict:
                pair_dict[right_impacted_pair] -= pretokenization_dict[word]
                new_pair = (best_pair[0]+best_pair[1], word[position+2])
                if new_pair in pair_dict:
                    pair_dict[new_pair] += pretokenization_dict[word]
                else:
                    pair_dict[new_pair] = pretokenization_dict[word]
        if best_pair in pair_dict:
            del pair_dict[best_pair]
         #update pretokenization_dict
        new_word = []
        i = 0
        while i < len(word):
            if i in all_best_pair_positions:
                new_word.append(best_pair[0]+best_pair[1])
                i+=2
            else:
                new_word.append(word[i])
                i+=1

        pretokenization_dict[tuple(new_word)] = pretokenization_dict[word]
        del pretokenization_dict[word]

def pre_tokenize(string: str, special_tokens: list[str]) -> Counter:
    pretokenization_dict = Counter()
    # we split the chunk by the special tokens, and get a list of chunks without special tokens, then we can find all the words in the chunk without special tokens, and count the frequency of each word, and store it in the pretokenization_dict
    chunk_without_special_tokens = regex.split('|'.join(map(regex.escape,special_tokens)),string) #首先按照特殊字符进行大分割，比如<endoftext>按照章节分割
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    #then we can find all the words in the chunk without special tokens, and count the frequency of each word, and store it in the pretokenization_dict
    for chunk in chunk_without_special_tokens:
            for word in regex.findall(PAT, chunk):
                word_bytes = word.encode("utf-8") #对每一个单词进行编码，并转换为bytes
                bytes_list = [bytes([x]) for x in word_bytes] #e.g. ['h', 'e', 'l', 'l', 'o']
                pretokenization_dict[tuple(bytes_list)] += 1 #统计每个token出现的频率
    return pretokenization_dict

def pre_tokenize_string_worker(*args):
    input_path, special_tokens, queue, start, end = args

    # Read the chunk from the file
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")

    pretokenization_dict = pre_tokenize(chunk, special_tokens)

    # Put the result in the queue
    queue.put(pretokenization_dict)

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    vocab = {i: bytes([i]) for i in range(256)}  # Initialize vocab with all single byte tokens
    for i in range(len(special_tokens)):
        vocab[256 + i] = bytes(special_tokens[i],'utf-8')  # Add special tokens to vocab with unique IDs starting from 256
    current_next_id = 256+len(special_tokens) # 新的token ID从256开始
    merges = []#final merges list to be returned, each item is a tuple of bytes (<token1>, <token2>), representing that <token1> was merged with <token2>.
    pair_dict = dict()  # Temporary dictionary to store the counts of merges, #{(o,w):9, (e,st):9}, also need to consider 'OAOA' so need to find all impacted pair in one word
    # First need to read the input file and divide into chunks, and then use multiprocessing to pre-tokenize each chunk and combine the results into pretokenization_dict
    with open(input_path, "rb") as f:
        num_processes = 4
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

    manager = Manager()
    queue = manager.Queue()
    processes: list[Process] = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        p = Process(
            target=pre_tokenize_string_worker,
            args=(input_path, special_tokens, queue, start, end),
        )
        processes.append(p)
        p.start()

    for p in processes:
        p.join()

    pretokenization_dict = Counter()
    for _ in range(len(processes)):
        try:
            partial_counter = queue.get(timeout=10)
            pretokenization_dict.update(partial_counter)
        except Empty:
            continue
    #Then we start to find the most frequent pair and merge it until we reach the vocab size, and we need to update the pair_dict after each merge, and we also need to update the pretokenization_dict after each merge
    init_pair_dict(pair_dict, pretokenization_dict)
    for i in range(vocab_size - len(vocab)):
        find_merge(merges, pair_dict)
        update_pair(merges, pair_dict, pretokenization_dict)
        #also need to check if the merges is already in the vocab so that we can stop early?
        vocab[current_next_id] = merges[-1][0]+merges[-1][1]
        current_next_id += 1
    return vocab, merges
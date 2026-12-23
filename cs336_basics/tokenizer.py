from typing import Iterable, Iterator
import regex

class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
    # vocab: dict[int, bytes], The tokenizer vocabulary, a mapping from int (token ID in the vocabu-lary) to bytes (token bytes).
    # merges: list[tuple[bytes, bytes]], The list of merges, where each merge is a tuple of two bytes (the pair to be merged).
    # special_tokens: list[str] | None = None
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens if special_tokens is not None else []
        self.token_to_id = {token: idx for idx, token in vocab.items()}
        self.id_to_token = {idx: token for idx, token in vocab.items()}
        self.merges_ranking = {merge: idx for idx, merge in enumerate(self.merges)}
    # def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
    # # vocab_filepath: str
    # # merges_filepath: str
    # # special_tokens: list[str] | None = None
    def pre_tokenization(self, s: str, special_token: list[str]) -> list[str]:
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

        # ① 没有 special 也要按正则切
        if not special_token:
            return regex.findall(PAT, s)

        # ③ 长→短排序，防止短的抢先匹配
        toks = sorted(special_token, key=len, reverse=True)
        union = "|".join(regex.escape(t) for t in toks)
        parts = regex.split(f"({union})", s)

        out = []
        st = set(special_token)
        for part in parts:
            if not part:
                continue
            # ② special 只作为边界，完全跳过
            if part in st:
                out.append(part)
            else:
                out.extend(regex.findall(PAT, part))
        return out

    def encode(self, text: str) -> list[int]:
        res_token_ids = []
        pretokenizeiton = self.pre_tokenization(text, self.special_tokens)
        for part in pretokenizeiton:
            if self.special_tokens and part in self.special_tokens:
                special_id = self.token_to_id[part.encode('UTF-8')]
                res_token_ids.append(special_id)
            else:
                res_token_ids.extend(self.encode_text(part))
        return res_token_ids
                                                         
    # Given an iterable of
    # strings (e.g., a Python file handle), return a generator that lazily yields token IDs. This is
    # required for memory-eﬀicient tokenization of large files that we cannot directly load into
    # memory.
    # In Python, yield is a keyword used inside a function to turn it into a generator, 
    # which is a special, memory-efficient type of iterator. 
    # Instead of computing all values at once and returning them in a list, 
    # yield pauses the function's execution, returns a single value to the caller, 
    # and remembers its exact state until the next value is requested
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for chunk in iterable:
            yield from self.encode(chunk)
    def decode(self, ids: list[int]) -> str:
        #transform to byte_list
        byte_list = b''.join(self.vocab[id_] for id_ in ids)
        return byte_list.decode('UTF-8', errors='replace')

    def encode_text(self, pre_token: str):
        '''
        encode a single pre-token (normal text, not special tokens) to token ids
        '''
        def word_2_byte(word: str) -> tuple[bytes, ...]:
            word_decoded = list(word.encode('UTF-8'))
            #split the bytes
            word_byte = [bytes([b]) for b in word_decoded]
            return tuple(word_byte)    
        def get_pairs(word):
            return [(word[i], word[i+1]) for i in range(len(word)-1)]
        word_byte = word_2_byte(pre_token)
        current_token = list(word_byte) #convert to list for mutability  
        #each round we merge the best pair with least ranking until we cannot merge anymore (only one token left or no more pairs in merges)
        while True:
            pairs = get_pairs(current_token)#get all adjacent pairs
            # Find the best pair to merge (lowest ranking), get its rank and the pair itself, if the pair is not in merges, assign it a rank of infinity
            candidates = [(self.merges_ranking.get(pair, float('inf')), pair) for pair in pairs]
            if not candidates:
                break
            best_rank, best_pair = min(candidates)
            if best_rank == float('inf'):
                break  # No more merges possible

            # Merge all occurrences of best_pair
            i = 0
            new_word = []
            while i < len(current_token):
                if i < len(current_token) - 1 and (current_token[i], current_token[i+1]) == best_pair:
                    new_word.append(current_token[i] + current_token[i+1])
                    i += 2
                else:
                    new_word.append(current_token[i])
                    i += 1
            current_token = new_word

            if len(current_token) == 1:
                break

        token_ids = [self.token_to_id[token] for token in current_token]
        return token_ids
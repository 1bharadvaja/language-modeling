import regex as re
import train_bpe
class Tokenizer:
    def __init__(self, vocab, merges, special_tokens = None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens
        self.pattern = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens = None):
        return

    def merge_pair_in_word(word, pair):
        out = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i+1]) == pair:
                out.append(word[i]+word[i+1])
                i += 2
            else:
                out.append(word[i])
                i += 1
        return tuple(out)

    def encode(self, text):
        for match in re.finditer(self.pattern, text):
            pretoken = tuple(bytes([b]) for b in bytes(match))
            for merge in self.merges:
                for i in range(len(pretoken)-1):
                    if (pretoken[i], pretoken[i]) == merge:
                        new_pretoken = train_bpe.merge_pair_in_word(pretoken, (pretoken[i], pretoken[i]))
                        

    def encode_iterable(self, iterable):
        

    def decode(self, ids):
        byte_string =  b"".join([self.vocab[ids[i]] for i in range(len(ids))])
        return byte_string.decode("utf-8", errors='replace')
    


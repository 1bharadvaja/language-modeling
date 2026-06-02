import multiprocessing 
from multiprocessing import Process, Pool
import regex as re
from typing import BinaryIO
import os


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

def remove_special_tokens(corpus, special_tokens):
    pattern = "|".join(re.escape(tok) for tok in special_tokens)
    parts = re.split(pattern, corpus)


def merge(counts, special_tokens, vocab_size):
    #we should take in a dict[tuple[bytes, ...], int]
    #ex: {(l, o, w): 5}
    #merge the most common successive pair of bytes
    # this becomes something like {(l, o, w): 5, ... (n, e, w, e, st): 6}
    # we merged s and t bytes into s, t as they were the most common

    #come back and work out the pair caching logic here
    vocab = {i:bytes([i]) for i in range(256)}
    reverse_vocab = {value: key for key, value in vocab.items()}
    merges = []
    next_id = 256
    for tok in special_tokens:
        tok_bytes = tok.encode("utf-8")
        if tok_bytes not in reverse_vocab:
            vocab[next_id] = bytes(special_tokens[i], encoding="utf-8")
            reverse_vocab[tok_bytes] = next_id
            next_id+=1
    
    #while loop needed her
    while len(vocab) < vocab_size:
        pairs = {}
        for tup, freq in counts.items(): #will be modified? if needed you can just make a copy in case we need the unmodified later
            for byte1 in range(len(tup)-1):
                    b1, b2 = tup[byte1], tup[byte1+1]
                    if pairs.get((b1, b2)):
                        pairs[(b1, b2)]+=freq
                    else:
                        pairs[(b1, b2)] = freq
        
        if not pairs:
            break
        max_pair = max(pairs.items(), key=lambda x: (x[1], x[0])[0])

        merges.append(max_pair)
        vocab[max(vocab.keys())+1] = max_pair[0]+max_pair[1]
        #now we need to update the counts dict and pairs 
        #go thru each tuple and see if the maxpair occurs and merge the bytes
        new_counts = {}
        for tup, freq in counts.items():
            new_word = merge_pair_in_word(tup, max_pair)
            new_counts[new_word] = new_counts.get(new_word, 0) + freq
        counts = new_counts
    return vocab, merges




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

def map_process_to_pretokenize(input_path,pattern, special_tokens, num_processes):
    #use re.finditer
    f = open(input_path, 'rb')
    boundaries = find_chunk_boundaries(f, num_processes, special_tokens)
    
    tasks = [(input_path, boundaries[i], boundaries[i+1], pattern, special_tokens) for i in range(len(boundaries)-1)]
    with Pool(processes = num_processes) as pool:
        results = pool.starmap(process_chunk, tasks) #not sure if this is valid
    
    final_counts = {}
    for partial_counts in results:
        for token, count in partial_counts.items():
            final_counts[token] = final_counts.get(token, 0) + count
    return final_counts

    
         

def process_chunk(input_path, start, end, pattern, special_tokens):
    counts = {}
    with open(input_path, 'rb') as f:
        f.seek(start)
        # Read the specific byte range and decode
        remove_pattern = "|".join(re.escape(tok) for tok in special_tokens)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        
        parts = re.split(remove_pattern, chunk)
        for part in parts:
            for match in re.finditer(pattern, part):
                token = match.group()
                counts[token] = counts.get(token, 0) + 1
    return counts

def train_bpe(input_path:str, vocab_size:int, special_tokens:list[str]):
    #returns dict[int, bytes], list[tuple[bytes, bytes]]
    pattern = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    
    num_processes = 8
    final_counts = map_process_to_pretokenize(input_path, pattern, special_tokens, num_processes)
    new_counts = {}
    for token, freq in final_counts.items():
        token_bytes = token.encode("utf-8")
        symbol_tuple = tuple(bytes([b]) for b in token_bytes)
        new_counts[symbol_tuple] = new_counts.get(symbol_tuple, 0) + freq

    merge(new_counts, special_tokens, vocab_size)


def main(input_path=None, vocab_size=None, special_tokens=None):
    return train_bpe(input_path, vocab_size, special_tokens)


if __name__ == "__main__":
    main()
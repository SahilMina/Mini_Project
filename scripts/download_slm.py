"""
Download Script for Local Small Language Model (SLM)
Downloads SmolLM2-135M-Instruct directly into models/slm/ using parallel chunk streaming.
"""
import os
import sys
import time
import requests
from concurrent.futures import ThreadPoolExecutor

REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/main"
TARGET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "slm")

FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors"
]


def download_small_file(filename: str):
    url = f"{BASE_URL}/{filename}"
    out_path = os.path.join(TARGET_DIR, filename)
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        print(f"[SKIP] {filename} already exists ({os.path.getsize(out_path)} bytes)")
        return
    print(f"[DOWNLOADING] {filename}...")
    r = requests.get(url, allow_redirects=True, timeout=30)
    r.raise_for_status()
    with open(out_path, "wb") as f:
        f.write(r.content)
    print(f"[SAVED] {filename} ({len(r.content)} bytes)")


def download_chunk(url: str, start: int, end: int, part_num: int, out_template: str):
    headers = {"Range": f"bytes={start}-{end}"}
    for attempt in range(5):
        try:
            r = requests.get(url, headers=headers, allow_redirects=True, timeout=30)
            if r.status_code in (200, 206):
                part_path = out_template.format(part_num)
                with open(part_path, "wb") as f:
                    f.write(r.content)
                return part_num, len(r.content)
        except Exception as e:
            time.sleep(1 + attempt)
    raise RuntimeError(f"Failed to download part {part_num} after 5 retries")


def download_large_file_parallel(filename: str, num_threads: int = 8):
    url = f"{BASE_URL}/{filename}"
    out_path = os.path.join(TARGET_DIR, filename)
    
    # Check total size
    r = requests.head(url, allow_redirects=True, timeout=30)
    total_size = int(r.headers.get("content-length", 0))
    if total_size == 0:
        raise ValueError(f"Could not determine file size for {url}")

    if os.path.exists(out_path) and os.path.getsize(out_path) == total_size:
        print(f"[SKIP] {filename} already complete ({total_size / (1024*1024):.1f} MB)")
        return

    print(f"[START] Parallel download for {filename} ({total_size / (1024*1024):.1f} MB) using {num_threads} threads...")
    chunk_size = (total_size + num_threads - 1) // num_threads
    part_template = os.path.join(TARGET_DIR, f"{filename}.part{{:02d}}")
    t0 = time.time()

    tasks = []
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        for i in range(num_threads):
            start = i * chunk_size
            end = min((i + 1) * chunk_size - 1, total_size - 1)
            if start <= end:
                tasks.append(executor.submit(download_chunk, url, start, end, i, part_template))

        completed = 0
        for task in tasks:
            part_num, size = task.result()
            completed += 1
            print(f"  Part {part_num+1}/{len(tasks)} finished ({size / (1024*1024):.1f} MB)")

    # Combine parts
    print("[MERGING] Assembling final model.safetensors file...")
    with open(out_path, "wb") as outfile:
        for i in range(len(tasks)):
            part_file = part_template.format(i)
            with open(part_file, "rb") as infile:
                while True:
                    data = infile.read(4 * 1024 * 1024)
                    if not data:
                        break
                    outfile.write(data)
            try:
                os.remove(part_file)
            except OSError:
                pass

    dt = time.time() - t0
    final_size = os.path.getsize(out_path)
    print(f"[COMPLETE] {filename} saved successfully! {final_size / (1024*1024):.1f} MB in {dt:.1f}s ({final_size / (1024*1024*dt):.2f} MB/s)")


def main():
    os.makedirs(TARGET_DIR, exist_ok=True)
    print(f"Target Directory: {TARGET_DIR}")

    # 1. Download small config and tokenizer files
    for fn in FILES[:-1]:
        download_small_file(fn)

    # 2. Download large model.safetensors in parallel
    download_large_file_parallel(FILES[-1], num_threads=8)
    print("\nAll model files downloaded successfully into models/slm/!")


if __name__ == "__main__":
    main()

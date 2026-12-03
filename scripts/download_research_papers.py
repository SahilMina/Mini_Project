"""
Download Reference Research Papers
Academic Stress & Clinical Referral Ecosystem
Central University of Karnataka, Kadaganchi, Kalaburagi
Author: Sahil Mina (24UCOMP047) | Guide: Prof. Srikantaiah K C
"""
import os
import time
import urllib.request

DEST_DIR = os.path.abspath("Research Papers")
os.makedirs(DEST_DIR, exist_ok=True)

PAPERS = [
    {
        "filename": "01_Gratch_2014_DAIC_WOZ_Distress_Analysis_Interview_Corpus.pdf",
        "title": "The Distress Analysis Interview Corpus (LREC 2014)",
        "authors": "J. Gratch et al.",
        "url": "https://aclanthology.org/L14-1188.pdf"
    },
    {
        "filename": "02_Yang_2024_MentaLLaMA_Interpretable_Mental_Health_Analysis.pdf",
        "title": "MentaLLaMA: Interpretable Mental Health Analysis on Social Media with LLMs (WWW 2024)",
        "authors": "K. Yang et al.",
        "url": "https://arxiv.org/pdf/2309.13567.pdf"
    },
    {
        "filename": "03_Javed_2022_AI4Bharat_Indic_Speech_Systems.pdf",
        "title": "Towards Building Open-Domain Speech Systems for Indic Languages (ACL 2022)",
        "authors": "T. Javed et al. (AI4Bharat)",
        "url": "https://arxiv.org/pdf/2203.05437.pdf"
    },
    {
        "filename": "04_Ji_2022_MentalBERT_Pretrained_Language_Models.pdf",
        "title": "MentalBERT: Publicly Available Pretrained Language Models for Mental Healthcare (LOUHI 2022)",
        "authors": "S. Ji et al.",
        "url": "https://arxiv.org/pdf/2110.15621.pdf"
    },
    {
        "filename": "05_Sanh_2019_DistilBERT_Smaller_Faster_Cheaper_Lighter.pdf",
        "title": "DistilBERT: A distilled version of BERT (NeurIPS 2019)",
        "authors": "V. Sanh et al. (HuggingFace)",
        "url": "https://arxiv.org/pdf/1910.01108.pdf"
    },
    {
        "filename": "06_Wang_2020_MiniLM_Deep_Self_Attention_Distillation.pdf",
        "title": "MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression (NeurIPS 2020)",
        "authors": "W. Wang et al.",
        "url": "https://arxiv.org/pdf/2002.10957.pdf"
    },
    {
        "filename": "07_HuggingFace_2025_SmolLM2_Scaling_Small_Language_Models.pdf",
        "title": "SmolLM2: When Small Goes Big - Scaling Small Language Models (2025)",
        "authors": "L. B. Allal et al. (HuggingFace TB)",
        "url": "https://arxiv.org/pdf/2502.02737.pdf"
    },
    {
        "filename": "08_Turian_2010_Word_Representations_Semi_Supervised.pdf",
        "title": "Word Representations: A Simple and General Method for Semi-Supervised Learning (ACL 2010)",
        "authors": "J. Turian, L. Ratinov, Y. Bengio",
        "url": "https://aclanthology.org/P10-1040.pdf"
    },
    {
        "filename": "09_Vaswani_2017_Attention_Is_All_You_Need.pdf",
        "title": "Attention Is All You Need (Foundational Transformer Architecture) (NeurIPS 2017)",
        "authors": "A. Vaswani et al. (Google Brain / Research)",
        "url": "https://arxiv.org/pdf/1706.03762.pdf"
    },
    {
        "filename": "10_Devlin_2019_BERT_Pretraining_Deep_Bidirectional_Transformers.pdf",
        "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding (NAACL 2019)",
        "authors": "J. Devlin et al. (Google AI Language)",
        "url": "https://arxiv.org/pdf/1810.04805.pdf"
    }
]

def main():
    print("=" * 70)
    print("  DOWNLOADING REFERENCE RESEARCH PAPERS FOR MINI PROJECT SEM 5")
    print(f"  Target Destination: {DEST_DIR}")
    print("=" * 70)

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    }

    success_count = 0
    for idx, p in enumerate(PAPERS, 1):
        target_path = os.path.join(DEST_DIR, p["filename"])
        if os.path.exists(target_path) and os.path.getsize(target_path) > 10000:
            print(f"[{idx}/{len(PAPERS)}] Already downloaded: {p['filename']} ({os.path.getsize(target_path):,} bytes)")
            success_count += 1
            continue

        print(f"[{idx}/{len(PAPERS)}] Downloading: {p['title']}...")
        print(f"       Authors : {p['authors']}")
        print(f"       Source  : {p['url']}")

        req = urllib.request.Request(p["url"], headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=40) as resp, open(target_path, "wb") as f:
                content = resp.read()
                # Verify PDF magic bytes '%PDF'
                if not content.startswith(b"%PDF"):
                    print(f"       [!] Warning: Downloaded content does not start with %PDF magic bytes.")
                f.write(content)
                size_kb = len(content) / 1024.0
                print(f"       [✓] Saved {p['filename']} ({size_kb:.1f} KB)")
                success_count += 1
            time.sleep(1)
        except Exception as e:
            print(f"       [✗] Failed to download {p['filename']}: {e}")

    print("=" * 70)
    print(f"  DOWNLOAD SUMMARY: {success_count}/{len(PAPERS)} Reference Papers Saved Successfully.")
    print("=" * 70)

if __name__ == "__main__":
    main()

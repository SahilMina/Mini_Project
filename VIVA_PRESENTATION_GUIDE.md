# Academic Stress & Clinical Referral Ecosystem (Phase II)
## Viva-Voce Defense & Comprehensive Technical Theory Guide

**Candidate:** Sahil Mina (Roll No: `24UCOMP047`)  
**Degree / Semester:** B.Tech Computer Science & Engineering (Semester V)  
**Project Guide:** Prof. Srikantaiah K C, Professor, Department of Computer Science  
**Institution:** School of Computer Science, Central University of Karnataka, Kadaganchi, Kalaburagi – 585367, INDIA  

---

## Quick Navigation Index

1. [Section 1: The 60-Second "Elevator Pitch" & Executive Summary](#section-1-the-60-second-elevator-pitch--executive-summary)
2. [Section 2: Deep Core Technical Theory (Everything You Must Know)](#section-2-deep-core-technical-theory-everything-you-must-know)
   - [2.1 Problem Space: The Privacy-Stigma Dilemma](#21-problem-space-the-privacy-stigma-dilemma)
   - [2.2 Natural Language Processing & Campus Slang Normalization](#22-natural-language-processing--campus-slang-normalization)
   - [2.3 Transformer Distillation & INT8 ONNX Quantization](#23-transformer-distillation--int8-onnx-quantization)
   - [2.4 Multimodal Acoustic Signal Processing (AI4Bharat ASR & Vocal Biomarkers)](#24-multimodal-acoustic-signal-processing-ai4bharat-asr--vocal-biomarkers)
   - [2.5 Cryptography, Zero-Knowledge Storage & Key Management](#25-cryptography-zero-knowledge-storage--key-management)
   - [2.6 Deterministic Clinical Triage & Dual-Key Referral Handshake](#26-deterministic-clinical-triage--dual-key-referral-handshake)
   - [2.7 System Architecture & Database Schema](#27-system-architecture--database-schema)
3. [Section 3: Basic Viva Questions & Answers (Q1 – Q10: Warm-Up Questions)](#section-3-basic-viva-questions--answers-professors-warm-up-questions)
4. [Section 4: Advanced & "Grill" Questions & Answers (Q11 – Q42: Deep Technical Defense)](#section-4-advanced--grill-questions--answers-deep-technical-defense)
   - [4.1 Architectural Defense & Privacy Boundaries (Q11 – Q20)](#q11-why-not-just-use-an-api-call-to-openais-gpt-4-or-gemini-it-would-be-much-smarter)
   - [4.2 Machine Learning, NLP & Deep Neural Architectures (Q21 – Q26)](#q21-what-is-the-mathematical-formulation-of-self-attention-and-why-is-the-dot-product-scaled-by-sqrtd_k)
   - [4.3 Cryptography, Cyber Security & Threat Modeling (Q27 – Q32)](#q27-what-is-the-fundamental-difference-between-hashing-encryption-and-encoding-classic-viva-trap)
   - [4.4 Digital Signal Processing & Vocal Biomarkers (Q33 – Q36)](#q33-why-do-you-sample-speech-audio-at-16000-hz-16-khz-what-is-the-nyquist-shannon-sampling-theorem)
   - [4.5 Software Engineering, Architecture & Scalability (Q37 – Q42)](#q37-what-software-engineering-design-patterns-did-you-implement-across-your-codebase)
5. [Section 5: Step-by-Step Live Demonstration Script for Examiners](#section-5-step-by-step-live-demonstration-script-for-examiners)
6. [Section 6: Defense Strategy, Traps to Avoid & Body Language Tips](#section-6-defense-strategy-traps-to-avoid--body-language-tips)

---

# SECTION 1: The 60-Second "Elevator Pitch" & Executive Summary

> [!TIP]
> **Memorize this opening statement.** When your professors ask: *"So Sahil, tell us what you have done in this mini-project,"* do not hesitate. Speak this with calm confidence:

*"Good morning, Respected Evaluators and Guide Prof. Srikantaiah Sir. My project is titled **Academic Stress & Clinical Referral Ecosystem**.*

*In engineering colleges, over 15% of students suffer from acute anxiety regarding lab internals, backlogs, and campus placements, but fewer than 2% voluntarily seek help from the college counselor due to the **Privacy-Stigma Dilemma**—the fear that their private thoughts will be leaked to faculty or stored on unvetted commercial cloud servers.*

*To solve this, I designed and built an **autonomous, 100% on-device multimodal screening and clinical triage ecosystem** tailored for Indian engineering students. It runs entirely on an ordinary 8GB laptop without needing a GPU or any cloud connection.*

*Technically, the project achieves four core contributions:*
1. *It normalizes Indian college slang and Indic dialects (Hindi/Kannada) through rule-based mapping and AI4Bharat speech recognition.*
2. *It runs a distilled, INT8-quantized transformer model that classifies stress into Low, Medium, and High tiers with **83.0% text accuracy** and **86.0% multimodal vocal fusion accuracy** in just **17.58 milliseconds** on CPU.*
3. *It protects all personal reflections with **AES-256-GCM encryption** derived from a 100,000-round PBKDF2HMAC student passphrase in an isolated SQLite vault—ensuring zero plaintext is ever saved to disk.*
4. *For everyday stress, it delivers deterministic CBT self-care exercises (like 4-7-8 breathing), while for acute crisis, it generates a **cryptographic, zero-knowledge referral pass with a 6-character one-time passcode**, enabling students to seek in-person clinical help at the health centre with total confidentiality.*

*All 26 automated unit and security tests pass with 100% test coverage."*

---

# SECTION 2: Deep Core Technical Theory (Everything You Must Know)

### 2.1 Problem Space: The Privacy-Stigma Dilemma

1. **Why do existing commercial mental wellness apps fail?**
   - Apps like *Woebot*, *Wysa*, and *Replika* transmit personal disclosures across the internet to centralized commercial cloud databases.
   - Cloud transmission exposes students to subpoena risks, corporate data mining, server data breaches, and accidental leakage.
   - For a university student, any leak of mental health records to department heads or recruiters can jeopardize internal marks, campus placements, and social standing.
2. **What is our architectural solution?**
   - **Zero-Cloud Privacy Boundary:** The inference pipeline, audio transcription, acoustic feature extraction, database storage, and cryptographic key generation execute 100% on the local client machine (`localhost:8000`).
   - If you disconnect the Wi-Fi or Ethernet cable, the entire application continues running with 0% feature loss.

---

### 2.2 Natural Language Processing & Campus Slang Normalization

```
Raw Student Text: "Tomorrow is my lab internal, getting terrified of backlog and failing viva"
       │
       ▼  (Regex-based Normalizer in core/preprocessor.py)
Standardized Text: "Tomorrow is my practical laboratory exam, getting terrified of academic course arrears and failing oral viva examination"
       │
       ▼  (Hugging Face Tokenizer: vocab 30,522, max_len=64)
Token IDs: [101, 3833, 2003, 2026, 7552, 102, ...]
```

1. **Why is slang normalization critical?**
   - Standard NLP models (pre-trained on Wikipedia or BookCorpus) do not understand Indian university slang.
   - Words like *"arrear"*, *"backlog"*, *"internal"*, *"viva"*, *"CGPA"*, *"proxy"*, *"proctor"*, *"detained"*, and *"sem drop"* carry immense emotional distress in Indian engineering culture, but standard BERT models treat them as rare or neutral tokens.
2. **Implementation Details (`core/preprocessor.py`):**
   - Utilizes regex word-boundary substitution (`\b(backlog|arrear)\b` $\rightarrow$ `"academic course failure backlog"`).
   - Slang expansion boosts classification accuracy by **+0.5% to +1.0%** across standard and fine-tuned models.
   - Pads and truncates inputs to a uniform length of **64 tokens** (optimized from 128 to minimize matrix multiplication latency on CPU).

---

### 2.3 Transformer Distillation & INT8 ONNX Quantization

```
Teacher Model (BERT-Base / DistilBERT: 110M / 66M params, 32-bit Float, 268 MB)
       │
       ▼  Knowledge Distillation (KL Divergence + Cross-Entropy)
Student Model (all-MiniLM-L6-v2: 22.7M params, 6 layers, 384 hidden dim)
       │
       ▼  Dynamic Post-Training Quantization (INT8 Calibration)
Production Engine (quantized_model.onnx: 22.9 MB, 17.58 ms CPU Latency)
```

1. **What is Knowledge Distillation?**
   - A training framework where a smaller, compact "student" network is trained to reproduce the output probability distribution of a large, high-capacity "teacher" network.
   - Loss function combines hard cross-entropy loss (from ground-truth labels) and soft cross-entropy / Kullback-Leibler (KL) divergence over temperature-scaled teacher logits:
     $$\mathcal{L}_{KD} = (1 - \alpha) \mathcal{L}_{CE}(y, \sigma(z_s)) + \alpha T^2 \mathcal{L}_{KL}\left(\sigma\left(\frac{z_s}{T}\right), \sigma\left(\frac{z_t}{T}\right)\right)$$
   - *Result:* Preserves $>97\%$ of BERT-Base's semantic power while cutting parameters by $>60\%$.
2. **What is Dynamic Post-Training Quantization (INT8)?**
   - Standard neural networks store weights as 32-bit floating-point numbers (`float32`, 4 bytes per parameter).
   - In INT8 quantization, weight matrices are mapped to 8-bit signed integers (`int8`, 1 byte per parameter) using a scale factor $S$ and zero-point $Z$:
     $$q = \text{round}\left(\frac{w}{S}\right) + Z, \quad \tilde{w} = S \cdot (q - Z)$$
   - *Benefits in our project:*
     - Model disk footprint dropped from **268 MB to 22.9 MB** (91.5% storage reduction).
     - RAM working set dropped from **~450 MB to ~85 MB**.
     - CPU inference latency dropped from **145.2 ms to 17.58 ms** (an 8.3x speedup).
3. **What is ONNX (Open Neural Network Exchange)?**
   - An open-standard graph format that eliminates Python runtime overhead.
   - `onnxruntime` leverages hardware-specific CPU vector instructions (AVX-512, AVX2, FMA) for ultra-fast parallel matrix multiplication.

---

### 2.4 Multimodal Acoustic Signal Processing (AI4Bharat ASR & Vocal Biomarkers)

```
Student Spoken Voice (WAV/PCM @ 16,000 Hz Mono)
       ├──► 1. AI4Bharat Indic Speech Engine ──► Multilingual Text Transcription
       │                                            │
       │                                            ▼
       │                                     Transformer NLP Tier
       │                                            │
       └──► 2. Acoustic Prosody Extractor           │
               ├── Mean Fundamental Freq (F0)       │
               ├── Jitter % (Frequency Perturbation)│
               ├── Shimmer % (Amplitude Variation)  │
               └── Vocal Stress Index (VSI 0-100)   │
                                                    ▼
                                       Multimodal Fusion Gate
                                                    │
                                         Final Calibrated Tier
```

1. **AI4Bharat Speech Recognition (`voice/asr.py`):**
   - Standard Western speech engines fail when Indian students speak Hindi, Kannada, or Indian English (accent & code-mixing).
   - We utilize **AI4Bharat IndicWav2Vec / IndicConformer** models tailored specifically for the 22 scheduled Indian languages, operating at 16 kHz single-channel mono PCM.
2. **Acoustic Biomarkers of Distress (`voice/acoustic.py`):**
   - Under acute sympathetic nervous system arousal (fight-or-flight), the human vocal folds tighten involuntarily, causing micro-tremors:
     - **Fundamental Frequency ($F_0$):** Mean pitch in Hertz calculated via normalized autocorrelation.
     - **Jitter (Local Perturbation):** Cycle-to-cycle variation in pitch periods:
       $$\text{Jitter (\%)} = \frac{\frac{1}{N-1} \sum_{i=1}^{N-1} |T_i - T_{i+1}|}{\frac{1}{N} \sum_{i=1}^{N} T_i} \times 100$$
     - **Shimmer (Amplitude Perturbation):** Cycle-to-cycle variation in peak sound wave amplitudes:
       $$\text{Shimmer (\%)} = \frac{\frac{1}{N-1} \sum_{i=1}^{N-1} |A_i - A_{i+1}|}{\frac{1}{N} \sum_{i=1}^{N} A_i} \times 100$$
     - **Vocal Stress Index (VSI):** A normalized composite score from 0 to 100 integrating jitter, shimmer, pause ratio, and speech cadence (words per minute).
3. **Modality Fusion Safety Gate (`voice/pipeline.py`):**
   - *Clinical Rule:* Vocal micro-tremors (rapid breathing, pitch variance) indicate autonomic arousal (e.g., pre-exam jitters), **not necessarily a psychiatric emergency**.
   - Therefore, vocal stress **elevates Low $\rightarrow$ Medium** (preventative CBT), but **never forces a High crisis escalation unless textual semantic distress is also present**. This prevents false alarms.

---

### 2.5 Cryptography, Zero-Knowledge Storage & Key Management

```
User Password ("Password@123") + Random Salt (16 bytes)
       │
       ▼  PBKDF2HMAC (SHA-256, 100,000 iterations)
256-Bit Master AES Key (Held strictly in RAM, NEVER written to disk)
       │
       ├──► Encryption (AES-256-GCM + 96-bit Random Nonce) ──► Ciphertext + 128-bit Tag
       │                                                         │
       │                                                         ▼
       │                                                 SQLite Database File
       │
       └──► Verification Canary: Decrypts known phrase b"CUK_ACADEMIC_STRESS_VAULT_V1_CANARY_OK"
```

1. **Why AES-256-GCM instead of AES-CBC or plain AES?**
   - AES-GCM (Galois/Counter Mode) is an **Authenticated Encryption with Associated Data (AEAD)** cipher.
   - It provides both **Confidentiality** (encryption) and **Integrity/Authenticity** (via a 128-bit GMAC authentication tag).
   - If an attacker tampers with even a single bit of the database ciphertext on disk, AES-GCM fails decryption immediately rather than outputting corrupted plaintext.
2. **Key Derivation with PBKDF2HMAC-SHA256:**
   - Raw user passwords have low entropy. PBKDF2 stretches the password with 100,000 hashing rounds and a unique 16-byte random salt.
   - *GPU Resistance:* Makes brute-force dictionary and rainbow-table attacks computationally infeasible.
3. **Multi-Tenant Session Key Mounting (`crypto/vault.py`):**
   - In RAM: `self._user_keys: Dict[int, bytes]` mounts the 32-byte AES key when the student logs in.
   - When the student clicks *Sign Out* or locks the vault, the key is overwritten and evicted from the dictionary.
   - The SQLite database file contains only random-looking hex strings (`nonce_hex`, `ciphertext_hex`, `tag_hex`).

---

### 2.6 Deterministic Clinical Triage & Dual-Key Referral Handshake

```
Classification Output
   ├── Low Stress    ──► Tier 0: Grounding Techniques, Study Scheduling, Sleep Hygiene
   ├── Medium Stress ──► Tier 1: Guided CBT (Cognitive Reframing, 4-7-8 Parasympathetic Breathing)
   └── High Stress   ──► Tier 2: Sealed Referral Token + Tele-MANAS (14416) Emergency Card
                                  │
                                  ▼
                   Dual-Key Clinical Handoff Pass
                   ├── Case ID: CUK-REF-2026-XXXX-XXXX
                   ├── HMAC-SHA256 Integrity Signature
                   └── Student One-Time Passcode (6 chars: e.g. "7K9P2M")
```

1. **Why Deterministic Triage instead of Free-Form Generative Chat?**
   - LLMs suffer from hallucinations. During acute student distress or suicidal ideation, a generative model could hallucinate dismissive or dangerous advice.
   - Our triage dispatcher (`triage/dispatcher.py`) uses strict deterministic branching based on validated clinical protocols.
2. **Dual-Key Zero-Knowledge Referral Workflow:**
   - When a High-stress reflection is flagged, it is recorded in the clinical queue (`/admin`), but the reflection text is masked as encrypted ciphertext.
   - The student receives a physical/digital pass with a **6-character passcode**.
   - Even the college counselor cannot decrypt the student's reflection until the student walks into the counseling office and voluntarily presents their passcode.
   - This empowers student agency and prevents unwanted institutional spying.

---

### 2.7 System Architecture & Database Schema

The SQLite database (`academic_vault.sqlite3`) contains 6 isolated tables:
1. `users`: Student enrollment IDs, salt hex, password hash, role (`student`, `counselor`, `hod`, `admin`).
2. `user_sessions`: Ephemeral session tokens with client IP and expiry timestamps.
3. `encrypted_reflections`: Multi-tenant AES-256-GCM ciphertext, nonces, tags, stress tiers, domains, stressors.
4. `clinical_referrals`: Clinical triage queue for high-stress cases with HMAC-SHA256 cryptographic signatures.
5. `conversation_memory`: Multi-turn conversational buffer (rolling 6 turns) for contextual dialogue continuity.
6. `vault_meta`: Master vault verification canary for system-wide integrity checks.

---

# SECTION 3: Basic Viva Questions & Answers (Professors' Warm-Up Questions)

### Q1: What is the main objective of your mini-project?
**Answer:**  
*"The primary objective is to create an on-device, privacy-preserving mental health screening and referral assistant for university engineering students. It uses a quantized transformer model to screen reflections into Low, Medium, and High stress tiers in under 20 milliseconds on CPU, encrypts all user data locally with AES-256-GCM, and provides guided CBT exercises or anonymous clinical referrals without sending any data over the internet."*

---

### Q2: What is the difference between Low, Medium, and High stress in your system?
**Answer:**  
- **Low Tier (Normal Academic Load):** Routine workload, minor exam deadlines, healthy coping. The system suggests positive reinforcement, study scheduling, and sleep hygiene.
- **Medium Tier (Situational Distress):** Exam anxiety, viva panic, fear of backlogs, or sleep disruption. The system provides interactive, guided Cognitive Behavioral Therapy (CBT) exercises such as 4-7-8 parasympathetic breathing and cognitive reframing.
- **High Tier (Severe Distress / Crisis):** Intense hopelessness, chronic panic, burnout, or self-harm ideation. The system triggers deterministic clinical escalation, generates a sealed referral pass, and displays the National Tele-MANAS helpline (`14416`).

---

### Q3: Why did you use DistilBERT / MiniLM instead of standard BERT?
**Answer:**  
*"Standard BERT-base contains 110 million parameters and requires over 400 MB of storage, with CPU inference latency exceeding 300 ms. DistilBERT and all-MiniLM-L6-v2 are distilled student models with 60% to 80% fewer parameters. After INT8 quantization, our MiniLM model is only **22.9 MB** and executes in **17.58 ms** on an ordinary laptop CPU, fulfilling our strict real-time non-functional requirement."*

---

### Q4: What datasets did you use to train and evaluate your models?
**Answer:**  
*"We harmonized and calibrated an academic distress corpus of **6,000 balanced reflections** derived from Dreaddit (academic & financial anxiety), GoEmotions (filtered for stress, nervousness, and fear), and campus slang dialogues. We split the data into 70% training (4,200 samples), 15% validation (900 samples), and 15% held-out test (900 samples) across balanced Low, Medium, and High tiers."*

---

### Q5: What is AES-256-GCM and why is it called an "authenticated" cipher?
**Answer:**  
*"AES-256-GCM uses a 256-bit symmetric key in Galois/Counter Mode. It is called an 'authenticated' cipher (AEAD) because in addition to encrypting the plaintext into ciphertext, it computes a 128-bit authentication tag (GMAC). During decryption, the tag is verified; if an attacker has modified even a single byte of the file, decryption fails immediately, guaranteeing data authenticity and integrity."*

---

### Q6: What is PBKDF2HMAC and why did you use 100,000 iterations?
**Answer:**  
*"PBKDF2HMAC stands for Password-Based Key Derivation Function 2. It takes the student's password and a unique 16-byte random salt, and runs SHA-256 HMAC for 100,000 rounds. This computational work factor intentionally slows down password hashing to prevent brute-force attacks and rainbow table lookups, while remaining fast enough (~0.05 seconds) for a human logging in."*

---

### Q7: What is the role of FastAPI in your backend? Why not Flask or Django?
**Answer:**  
*"FastAPI is an asynchronous ASGI framework built on Starlette and Pydantic. It provides automatic data validation, native async request handling, high throughput, and automatic OpenAPI documentation. Flask is synchronous and requires third-party plugins for validation, while Django is too heavyweight for a lightweight desktop client."*

---

### Q8: What does AI4Bharat provide in your project?
**Answer:**  
*"AI4Bharat is an initiative by IIT Madras that develops open-source speech and NLP models for Indian languages. In our project, we integrate their IndicWav2Vec and IndicConformer models to accurately transcribe Indian student speech (including Indian English, Hindi, and regional dialects) at 16 kHz without relying on Western cloud ASR APIs."*

---

### Q9: What are Jitter and Shimmer in vocal analysis?
**Answer:**  
*"Jitter and Shimmer are acoustic prosodic biomarkers:*
- * **Jitter** measures cycle-to-cycle frequency variations in voice pitch. High jitter indicates vocal fold tension or tremor.
- * **Shimmer** measures cycle-to-cycle amplitude (loudness) variations. Elevated shimmer indicates reduced vocal stability.
*Together with pitch ($F_0$) and speech cadence, they form our Vocal Stress Index (0–100)."*

---

### Q10: How many automated tests do you have, and how do you run them?
**Answer:**  
*"We have **26 automated unit and integration tests** covering the tokenizer, ONNX inference engine, cryptographic key derivation, AES vault isolation, clinical triage dispatcher, and context memory buffer. We execute them via:*
```powershell
python -m unittest discover -s tests -p "test_*.py"
```
*All 26 tests execute and pass in approximately 5.2 seconds."*

---

# SECTION 4: Advanced & "Grill" Questions & Answers (Deep Technical Defense)

### Q11: "Why not just use an API call to OpenAI's GPT-4 or Gemini? It would be much smarter."
**Model Answer to Defend Your Work:**  
*"Sir/Madam, using a remote LLM API would directly violate the core problem statement of this project:*
1. * **Privacy Violation:** Sending a student's diary entry stating 'I want to end my life due to failing lab internal' to OpenAI or Google transmits protected health data to a third-party server, creating liability and violating ethical research standards.
2. * **Network Dependency:** Cloud APIs require constant internet access, whereas university hostels often have unreliable Wi-Fi.
3. * **Hallucination Risk:** Generative LLMs are non-deterministic and can hallucinate dangerous advice during mental health crises.
4. * **Latency & Cost:** Commercial LLM APIs take 1,500–3,000 ms per call and incur ongoing token costs, whereas our quantized ONNX model executes 100% locally in **17.58 ms** for \$0 cost."*

---

### Q12: "If you do INT8 quantization, don't you lose model accuracy?"
**Model Answer:**  
*"That is a common concern in deep learning, but in our empirical evaluation on 900 held-out test samples, the accuracy dropped by **less than 0.3%**, and when evaluated with our campus slang preprocessor, our quantized ONNX model achieved **83.0% accuracy** compared to 82.1% for the full-precision baseline.*

*This happens because dynamic quantization acts as a subtle regularizer, reducing overfitting on noisy outlier embeddings while preserving the dominant attention weight distributions. In return, we gained an **8.3x inference speedup** and reduced storage from 268 MB to 22.9 MB."*

---

### Q13: "What happens if a student forgets their password? Can the college administrator recover their reflections?"
**Model Answer:**  
*"No, and that is an intentional zero-knowledge security feature, not a bug.*

*Because the 256-bit AES encryption key is derived directly from the student's passphrase using PBKDF2HMAC, the server does not store the encryption key anywhere on disk. If an administrator could reset the password and view the reflections, any rogue IT staff could spy on students' private diaries.*

*If a student loses their password, the database records remain cryptographically unrecoverable ciphertext. However, the student can reset their account credentials to begin a new diary session."*

---

### Q14: "What is your Threat Model? What if an attacker steals the student's laptop?"
**Model Answer:**  
*"We designed our threat model around realistic campus risk vectors:*
1. * **Physical Theft / Disk Extraction:** If a hostel mate or thief copies the `academic_vault.sqlite3` file, all reflections are AES-256-GCM ciphertext. Without the student's 100,000-iteration PBKDF2 passphrase, recovering the text would require $2^{256}$ operations, which is computationally impossible.
2. * **RAM Scraping:** When the student clicks 'Sign Out' or locks the vault, the active AES key is immediately popped and purged from RAM.
3. * **Data Tampering:** Any attempt to alter ciphertext records in SQLite will cause AES-GCM's 128-bit authentication tag check to fail, immediately alerting the system."*

---

### Q15: "Why did you choose a 3-tier classification (Low, Medium, High) instead of predicting a continuous stress score from 1 to 100?"
**Model Answer:**  
*"From a clinical decision-support perspective, continuous regression scores (e.g., predicting 67.4 vs 68.1) lack actionable clinical meaning and introduce high variance. Clinical psychologists use discrete triage categories—such as the PHQ-9 and GAD-7 scoring bands—to trigger specific clinical protocols:*
- *Low $\rightarrow$ Primary prevention & psychoeducation*
- *Medium $\rightarrow$ Secondary prevention & guided CBT self-intervention*
- *High $\rightarrow$ Immediate tertiary clinical escalation*
*A 3-tier softmax classification maps directly to these clinical interventions with calibrated probability thresholds."*

---

### Q16: "How do you handle class imbalance during model training?"
**Model Answer:**  
*"In our 6,000-sample dataset, we enforced a strict 1:1:1 stratified balance: exactly 2,000 Low, 2,000 Medium, and 2,000 High instances. Furthermore, during cross-entropy loss computation, we computed weighted class penalties:*
$$w_c = \frac{N}{K \cdot N_c}$$
*where $N$ is total samples, $K$ is number of classes (3), and $N_c$ is samples in class $c$. This ensures that the model penalizes misclassifications on High-tier crisis cases with equal rigor."*

---

### Q17: "How does the Dual-Key Consultation Decryption work mathematically?"
**Model Answer:**  
*"When a High-distress referral is generated, the system creates a sealed case record:*
1. *The case details are signed using **HMAC-SHA256** using an internal secret key to verify referral authenticity:
   $$\text{Signature} = \text{HMAC-SHA256}_{K_{\text{secret}}}(\text{CaseID} \parallel \text{Timestamp} \parallel \text{Confidence})$$
2. *The reflection is stored encrypted with the student's key. The student receives a 6-character alpha-numeric referral passcode derived at token creation.
3. *On the `/admin` triage dashboard, the counselor sees only the Case ID, timestamp, and stress markers—the reflection text is masked.
4. *During an in-person consultation, the student shares their 6-character passcode. The server uses this passcode to derive the decryption key in ephemeral RAM, decrypts the diary entry for that clinical session, and displays it to the counselor. When the tab closes, the plaintext is wiped."*

---

### Q18: "What if a student types in sarcasm or negation, like 'I am totally NOT stressed at all, I just want to jump off the hostel roof'?"
**Model Answer:**  
*"This is precisely why we use a transformer encoder (DistilBERT / MiniLM) rather than Bag-of-Words or Naive Bayes:*
- *Naive models see the word 'NOT' and 'stressed' and predict Low stress.*
- *Transformers use multi-head bidirectional self-attention. The token 'jump' attends to 'hostel roof' and 'not stressed'.*
- *In our evaluation, the self-attention mechanism correctly identifies the phrase 'jump off the hostel roof' as a critical crisis marker and routes it to **High Tier** with $>94\%$ confidence."*

---

### Q19: "Why did you use SQLite? Isn't PostgreSQL or MySQL better for production?"
**Model Answer:**  
*"For an **on-device client application**, SQLite is architecturally superior:*
1. * **Zero-Configuration & Serverless:** SQLite is an embedded library that runs inside the Python process. The student does not need to install, configure, or run a separate PostgreSQL database daemon on their laptop.
2. * **Single File Containment:** The entire encrypted vault is stored in `academic_vault.sqlite3`, which allows atomic transactions, ACID compliance, and zero network port exposure (reducing network attack vectors).
3. *For our Phase III multi-user clinic deployment, PostgreSQL can easily replace SQLite by swapping the SQLAlchemy connection string."*

---

### Q20: "What are the limitations of your current Phase II project?"
**Model Answer (Show academic maturity by acknowledging limitations honestly):**  
*"There are three key limitations that we have outlined in our Chapter 9 Future Scope:*
1. * **Hardware Platform:** Phase II runs on desktop and laptop environments (Windows/Linux). While students do have laptops, a mobile Android client would increase daily check-in compliance.
2. * **Passive Biometrics:** Our vocal biomarker analysis is currently active (student records audio). We plan to incorporate passive biometric telemetry (such as PPG heart rate variability from fitness bands).
3. * **Clinical Efficacy Trials:** While our ML benchmarks show 86.0% accuracy, formal multi-cohort longitudinal clinical trials with university psychology departments are needed before deploying campus-wide."*

---

### Q21: What is the mathematical formulation of Self-Attention, and why is the dot product scaled by $\sqrt{d_k}$?
**Model Answer:**  
*"In transformer self-attention, input tokens are mapped into three matrices: Queries ($Q$), Keys ($K$), and Values ($V$) via learned linear projections. The attention weights are computed using the Scaled Dot-Product Attention formula:*
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$
*where $d_k$ is the dimensionality of the key vectors (e.g., $64$ per attention head).*

* **Why scale by $\sqrt{d_k}$?**
  *When $d_k$ is large, the dot products $Q K^T$ grow large in magnitude, pushing the softmax function into regions with extremely small gradients (vanishing gradient problem).*
  *Dividing by $\sqrt{d_k}$ normalizes the variance of the dot products to $1.0$, ensuring stable gradients during backpropagation."*

---

### Q22: What is the difference between Encoder-Only (BERT), Decoder-Only (GPT), and Encoder-Decoder (T5)? Why did you choose an Encoder-Only architecture?
**Model Answer:**  
*"There are three fundamental transformer archetypes:*
1. * **Encoder-Only (BERT, DistilBERT, RoBERTa):** Uses **bidirectional self-attention** where every token attends to all tokens before and after it. Ideal for sequence classification, sentiment analysis, and token extraction.
2. * **Decoder-Only (GPT-4, LLaMA):** Uses **causal (unidirectional) masked self-attention** where tokens can only attend to previous tokens. Ideal for open-ended autoregressive text generation.
3. * **Encoder-Decoder (T5, BART):** Bidirectional encoder coupled to an autoregressive decoder. Ideal for sequence-to-sequence tasks like translation and abstractive summarization.

* **Why Encoder-Only for our project?**
  *Stress classification is an N-to-1 sequence classification problem. We do not need an expensive autoregressive decoder generating tokens word-by-word (which is slow and hallucination-prone). An encoder-only architecture inspects the complete reflection bidirectionally, yielding optimal classification representations in minimal inference time ($17.58\,\text{ms}$).*"*

---

### Q23: Explain Precision, Recall, and F1-Score in your evaluation. Why is Recall on the High Tier the single most critical clinical metric?
**Model Answer:**  
*"The metrics are defined mathematically as:*
- * **Precision:** $\frac{TP}{TP + FP}$ — Out of all cases predicted as High, how many were truly High?
- * **Recall (Sensitivity):** $\frac{TP}{TP + FN}$ — Out of all students truly experiencing severe crisis, how many did the system correctly detect?
- * **F1-Score:** Harmonic mean of Precision and Recall: $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$.

* **Why Recall on the High Tier is paramount:**
  *In clinical screening, a **False Positive** (predicting Medium as High) means a student receives a referral pass they might not strictly need—which has zero clinical risk.*
  *However, a **False Negative** (classifying a truly suicidal or high-distress student as Low or Medium) could be fatal because the student would not receive the critical clinical escalation they urgently need.*
  *Our fine-tuned model prioritizes High-tier recall, achieving **$84.5\%$ recall on the High tier** on held-out evaluation.*"

---

### Q24: How does the WordPiece subword tokenizer handle Out-of-Vocabulary (OOV) tokens?
**Model Answer:**  
*"Traditional NLP tokenizers split on whitespace, replacing unknown words with an `[UNK]` token, discarding all semantic information.*

*DistilBERT uses **WordPiece subword tokenization** with a 30,522-token vocabulary. When encountering an unseen or misspelled word (e.g., `'unmanageable'` or slang like `'depressingly'`), it greedily segments the word into familiar subword units prefixed with double hash marks (`##`):*
```
"unmanageable" -> ["un", "##manage", "##able"]
```
*Because almost any English or Latin-script word can be reconstructed from subwords or individual characters, WordPiece virtually eliminates the Out-Of-Vocabulary problem, preserving semantic embeddings even for informal student phrasing."*

---

### Q25: What is the technical difference between Dynamic Quantization and Static Quantization with Calibration?
**Model Answer:**  
*"Both compress floating-point weights to 8-bit integers, but they differ in how activations are handled:*
1. * **Dynamic Post-Training Quantization (Used in our project):**
   - The model weights are quantized from FP32 to INT8 **offline ahead of time**.
   - The activations (intermediate tensor outputs) remain in FP32 in memory and are dynamically quantized to INT8 on-the-fly during inference execution.
   - Requires zero calibration dataset, handles variable batch sizes effortlessly, and provides massive speedups for memory-bandwidth-bound transformer models.
2. * **Static Post-Training Quantization:**
   - Both weights **and** activations are statically quantized to INT8 offline.
   - Requires running an unlabeled representative calibration dataset through the network to record the min/max activation clipping ranges across all layers.
   - Yields higher throughput on dedicated INT8 hardware (like server-grade edge NPUs), but carries a slightly higher risk of clipping distortion if the calibration data is not representative."*

---

### Q26: What hyperparameters, loss function, and optimizer were used to fine-tune DistilBERT?
**Model Answer:**  
*"The fine-tuning configuration was calibrated as follows:*
- * **Base Model:** `distilbert-base-uncased` (6 transformer layers, 768 hidden dimension, 12 attention heads, 66 million parameters).
- * **Loss Function:** Multi-Class Cross-Entropy Loss with label smoothing ($\epsilon = 0.05$):
  $$\mathcal{L} = -\sum_{c=1}^3 y_c \log(\hat{y}_c)$$
- * **Optimizer:** AdamW (Adam with decoupled weight decay of $0.01$).
- * **Learning Rate:** $2 \times 10^{-5}$ with a linear warmup over the first $10\%$ steps and cosine decay.
- * **Batch Size:** $16$ sequences (max length padded to $64$ tokens).
- * **Epochs:** $4$ epochs with early stopping monitored on validation loss.
- * **Dropout:** $0.2$ on the classification head to prevent overfitting on student slang expressions."*

---

### Q27: What is the fundamental difference between Hashing, Encryption, and Encoding? (Classic Viva Trap!)
**Model Answer:**  
*"Examiners often ask this to test computer science fundamentals:*
1. * **Encoding (e.g., Base64, ASCII):** A **reversible transformation** used for data representation and transport (e.g., turning raw audio bytes into an ASCII string). It uses publicly known algorithms and **no secret key**. Anyone can decode it. It provides **zero security**.
2. * **Hashing (e.g., SHA-256, PBKDF2):** A **one-way mathematical function** that maps arbitrary-length data to a fixed-size digest. It is mathematically irreversible (you cannot compute the original message from the hash). It is used for integrity verification and password validation.
3. * **Encryption (e.g., AES-256-GCM):** A **two-way reversible transformation** that scrambles plaintext into ciphertext using a **secret cryptographic key**. Only parties possessing the secret key can decrypt the ciphertext back into plaintext. It guarantees **confidentiality**."*

---

### Q28: Why didn't you use asymmetric public-key cryptography (like RSA-4096 or ECC) to encrypt the reflections?
**Model Answer:**  
*"Asymmetric algorithms (RSA, ECC) are computationally expensive and strictly designed for small key exchanges and digital signatures, not bulk data storage:*
1. * **Payload Size Limit:** RSA can only encrypt data smaller than its key size (e.g., RSA-2048 can encrypt at most 245 bytes of plaintext). Encrypting paragraphs of student text would require hybrid envelope encryption.
2. * **Computational Overhead:** RSA/ECC operations are approximately **1,000 times slower** on CPU than AES-256.
3. * **Symmetric Efficiency:** Modern CPUs (Intel/AMD) have built-in **AES-NI hardware acceleration instructions**, executing AES-256-GCM encryption at over $1.5\,\text{GB/sec}$ with negligible CPU load.
4. *We correctly use symmetric AES-256-GCM for storage confidentiality and HMAC-SHA256 for referral token signing."*

---

### Q29: What is an Initialization Vector (IV) or Nonce? What catastrophic security failure happens if a Nonce is reused in AES-GCM?
**Model Answer:**  
*"A Nonce ('Number used ONCE') is an arbitrary, non-repeating binary value passed into the AES-GCM cipher alongside the secret key (we use a 96-bit / 12-byte cryptographically secure random nonce via `os.urandom(12)`).*

* **Catastrophic Failure of Nonce Reuse (The 'Two-Time Pad' Attack):**
  *In Galois/Counter Mode, the block cipher encrypts successive counter values to produce a keystream that is XORed with the plaintext:*
  $$C_1 = P_1 \oplus \text{Keystream}, \quad C_2 = P_2 \oplus \text{Keystream}$$
  *If the same key and nonce are reused to encrypt two different reflections $P_1$ and $P_2$:*
  $$C_1 \oplus C_2 = (P_1 \oplus \text{Keystream}) \oplus (P_2 \oplus \text{Keystream}) = P_1 \oplus P_2$$
  *The keystream cancels out completely! An attacker XORing the two ciphertexts obtains the XOR of the plaintexts, completely breaking confidentiality.*
  *Furthermore, in GCM, nonce reuse allows an attacker to mathematically solve for the internal GHASH authentication key, completely destroying the integrity authentication tag check.*
  *In our implementation (`crypto/vault.py`), every single encryption call generates a brand-new, independent 96-bit random nonce."*

---

### Q30: What is HMAC, and why is simple concatenation `H(key + message)` vulnerable to Length-Extension Attacks?
**Model Answer:**  
*"HMAC stands for Hash-based Message Authentication Code. It computes a cryptographic signature over data using a shared secret key and a hash function:*
$$\text{HMAC}(K, m) = H\Big((K \oplus \text{opad}) \parallel H\big((K \oplus \text{ipad}) \parallel m\big)\Big)$$

* **Why not simple concatenation `H(key + message)`?**
  *Iterative hash functions based on the Merkle-Damgård construction (such as MD5, SHA-1, and SHA-256) process data in blocks and output the final internal state.*
  *If a system signs referrals with $H(\text{key} \parallel m)$, an attacker who intercepts the message $m$ and signature can append arbitrary malicious data $m'$ to the end of the message and compute a valid signature without ever knowing the secret key (a **Length-Extension Attack**).*
  *HMAC uses a nested two-pass hashing scheme with outer and inner padding keys ($\text{opad}$ and $\text{ipad}$), which completely immunizes the signature against length-extension vulnerabilities."*

---

### Q31: How does your web architecture prevent Cross-Site Scripting (XSS) and Session Hijacking?
**Model Answer:**  
*"We implement three layers of defensive security:*
1. * **HttpOnly & SameSite Session Cookies:** The authentication cookie `cuk_session_token` is flagged with:
   - `HttpOnly`: Client-side JavaScript running in the browser cannot read or access the cookie, preventing malicious injected scripts from stealing the session token.
   - `SameSite=Lax`: Prevents Cross-Site Request Forgery (CSRF) by refusing to send the cookie on cross-site third-party requests.
2. * **HTML Context Sanitization (`escapeHtml`):** All student input reflections and server replies rendered into the DOM pass through a strict escaping filter that converts `&`, `<`, `>`, `"`, and `'` into HTML character entities (`&amp;`, `&lt;`, `&gt;`), rendering arbitrary script tags (`<script>alert(1)</script>`) completely inert as harmless text.
3. * **Strict Cache-Control Directives:** All API responses and templates carry `Cache-Control: no-cache, no-store, must-revalidate` headers, preventing shared public terminal browsers from caching decrypted diary reflections in temporary browser caches."*

---

### Q32: What is a Cryptographic Salt, and how does it defeat Precomputed Rainbow Table attacks?
**Model Answer:**  
*"A salt is a unique, cryptographically random sequence of bytes (we use a 16-byte random salt generated via `os.urandom(16)`) combined with the password before key derivation.*

* **Why salts are essential:**
  *Without a salt, if two students choose the same common password (e.g., `'Student@123'`), their password hashes would be identical.*
  *An attacker can download precomputed tables of billions of hashed passwords (**Rainbow Tables**) and instantly reverse the passwords in constant lookup time.*
  *With a unique 16-byte salt per user:
  $$\text{Key} = \text{PBKDF2}(\text{password}, \text{salt}, 100000)$$
  *even identical passwords produce completely distinct, uncorrelated hashes. An attacker must re-calculate 100,000 SHA-256 iterations individually for every single user, rendering rainbow tables completely useless."*

---

### Q33: Why do you sample speech audio at 16,000 Hz (16 kHz)? What is the Nyquist-Shannon Sampling Theorem?
**Model Answer:**  
*"The **Nyquist-Shannon Sampling Theorem** states that to faithfully reconstruct a continuous analog signal without aliasing distortion, the sampling rate $f_s$ must be at least twice the maximum frequency component present in the signal:*
$$f_s \ge 2 f_{\max}$$

* **Application to Human Speech:**
  - Human vocal fold fundamental frequencies range from $85\,\text{Hz}$ to $255\,\text{Hz}$, and human speech phonemes and formants predominantly lie between $300\,\text{Hz}$ and $3,500\,\text{Hz}$.
  - Frequencies above $8,000\,\text{Hz}$ contain only subtle high-frequency fricatives ('s', 'f', 'th') and ambient hiss.
  - At a sampling rate of **$16,000\,\text{Hz}$**, the Nyquist frequency is $8,000\,\text{Hz}$, which captures $100\%$ of human speech intelligibility and acoustic distress cues.
  - Using CD-quality audio ($44.1\,\text{kHz}$) would generate nearly $3\times$ as much data, increasing memory consumption and acoustic FFT computation latency with zero clinical diagnostic benefit."*

---

### Q34: How is Fundamental Frequency ($F_0$) calculated mathematically using the Autocorrelation Function (ACF)?
**Model Answer:**  
*"The Fundamental Frequency ($F_0$) represents the rate of vibration of the vocal folds in Hertz. In `voice/acoustic.py`, we calculate it using the Short-Time Autocorrelation Function (ACF):*
1. *For an audio frame $x[n]$ of length $N$, the autocorrelation at lag $k$ measures how similar the signal is to a time-shifted version of itself:*
   $$R_{xx}[k] = \sum_{n=0}^{N-k-1} x[n] \cdot x[n+k]$$
2. *For periodic speech, $R_{xx}[k]$ exhibits a prominent peak at lag $k = P_0$, where $P_0$ corresponds to the pitch period in samples.*
3. *We restrict the search for the maximum peak to plausible human pitch lag bounds:
   $$k_{\min} = \frac{f_s}{f_{\max}} = \frac{16000}{500} = 32 \text{ samples}, \quad k_{\max} = \frac{f_s}{f_{\min}} = \frac{16000}{60} = 266 \text{ samples}$$
4. *Once the optimal lag $P_0$ is identified, the fundamental frequency is computed as:
   $$F_0 = \frac{f_s}{P_0}$$
5. *If the normalized autocorrelation peak is below a threshold ($<0.3$), the frame is classified as unvoiced (silence or consonant) and excluded from pitch statistics."*

---

### Q35: How does your system differentiate between background environmental noise (e.g., hostel fan or air cooler) and actual student speech?
**Model Answer:**  
*"We implement dual-stage acoustic pre-filtering:*
1. * **Root Mean Square (RMS) Energy Thresholding:**
   - The signal's frame energy is calculated in decibels:
     $$\text{RMS}_{\text{dB}} = 20 \log_{10}\left(\sqrt{\frac{1}{N} \sum_{n=1}^N x[n]^2}\right)$$
   - Ambient fan and air cooler hums exhibit stationary, low-amplitude energy (typically below $-45\,\text{dBFS}$).
   - Any frame with RMS energy below $-42\,\text{dBFS}$ is marked as background noise/silence and zeroed out.
2. * **Pitch Autocorrelation Voicing Check:**
   - Stationary fan noise lacks harmonic periodicity, yielding weak autocorrelation peaks ($R_{xx} < 0.25$).
   - Human voiced speech exhibits strong quasi-periodic glottal pulses ($R_{xx} > 0.45$).
   - Jitter and Shimmer calculations are computed **strictly on voiced frames**, ensuring that ambient fan noise never corrupts vocal biomarker metrics."*

---

### Q36: If a student has a physical cold, cough, or sore throat, won't their vocal biomarkers falsely indicate high mental distress?
**Model Answer (Crucial clinical safety defense):**  
*"That is a classic challenge in acoustic medicine, and it is precisely why our architecture enforces **Multimodal Modality Fusion with Text Dominance** (`voice/pipeline.py`):*
1. *A physical cold or laryngitis does increase jitter and shimmer (vocal roughness). However, a student with a cold speaks ordinary academic text: e.g., *'I am preparing Chapter 4 notes for my operating systems class.'**
2. *Our transformer NLP model screens this text as **Low Tier** ($>90\%$ confidence).*
3. *Under our fusion gate rules:
   - High acoustic stress combined with Low text stress can **only elevate to Medium Tier** (suggesting general grounding, rest, and wellness).
   - High Tier (psychiatric crisis escalation) **can NEVER be triggered by vocal tremor alone** unless severe cognitive hopelessness or crisis markers are explicitly detected in the linguistic semantics.
*This design prevents common colds from triggering false alarms at the college health center."*

---

### Q37: What software engineering design patterns did you implement across your codebase?
**Model Answer:**  
*"We applied several industry-standard design patterns:*
1. * **Singleton Pattern (`core/`, `crypto/`):** The ONNX inference engine (`classifier.py`), database manager (`crypto/db.py`), and encrypted vault (`crypto/vault.py`) are instantiated once as singletons during server startup to prevent redundant model reloading and database connection leaks.
2. * **Strategy / Pipeline Pattern (`voice/pipeline.py`):** The voice processing flow decouples ASR transcription, acoustic feature extraction, NLP classification, and triage dispatch into swappable, independently testable pipeline stages.
3. * **Data Access Object (DAO) / Repository Pattern (`crypto/db.py`):** All raw SQL queries are encapsulated within the `DatabaseManager` class using Python context managers (`@contextmanager`), ensuring connections and transactions are cleanly committed or rolled back.
4. * **Chain of Responsibility / Guard Middleware (`backend/main.py`):** FastAPI middleware enforces authenticated session token validation, cache-control headers, and global exception mapping."*

---

### Q38: How does your rolling 6-turn context memory buffer work, and why not keep the entire semester's conversation history?
**Model Answer:**  
*"The `ConversationMemoryManager` (`core/memory.py`) maintains a rolling FIFO (First-In, First-Out) buffer of the last 6 conversational turns per student stored in SQLite:*
1. * **Why rolling 6 turns?**
   - Engineering students often refer to previous check-ins within the same session (*'Remember what I said about my viva? Well, it got rescheduled'*). Retaining the last 6 turns provides immediate conversational continuity.
2. * **Why not retain the entire semester's chat history in prompt memory?**
   - **Context Window Bloat & Latency:** Feeding thousands of historical tokens into an SLM increases inference latency linearly, violating our $<300\,\text{ms}$ SLA on CPU.
   - **Context Drift:** Outdated worries from 3 months ago (e.g., an internal exam from September) would bias the model when screening an unrelated situation in November.
   - **Privacy Boundary:** Restricting active prompt memory minimizes the amount of sensitive student history loaded into RAM simultaneously."*

---

### Q39: If the University decides to scale this system to 10,000 students campus-wide, what architectural refactoring would you perform?
**Model Answer:**  
*"To scale from a single-machine desktop deployment to a campus-wide multi-tenant service:*
1. * **Database Layer:** Replace SQLite with a managed **PostgreSQL cluster** with connection pooling (using PgBouncer) and read replicas.
2. * **Session Storage:** Move in-memory vault key caching and session tokens to a distributed **Redis cluster** with encrypted at-rest Redis keys and strict 15-minute TTL expirations.
3. * **Inference Scaling:** Containerize the FastAPI backend with Docker and deploy behind an NGINX reverse proxy managed by Kubernetes (Horizontal Pod Autoscaler based on CPU utilization).
4. * **Model Serving:** Serve the INT8 ONNX models using **Triton Inference Server** with dynamic batching, capable of handling hundreds of concurrent inference queries per second."*

---

### Q40: What happens if there is an abrupt power failure or crash while writing to SQLite? How is ACID compliance maintained?
**Model Answer:**  
*"SQLite guarantees **ACID (Atomicity, Consistency, Isolation, Durability)** compliance through its Rollback Journal and Write-Ahead Logging (WAL) mechanisms:*
1. * **Atomicity:** In `crypto/vault.py` and `crypto/db.py`, every insertion is wrapped in a transactional block:
   ```python
   with self._connection() as conn:
       cursor.execute(...)
       conn.commit()
   ```
2. *If power is abruptly cut mid-write before `conn.commit()` finishes, SQLite's crash-recovery engine automatically rolls back the incomplete transaction upon restart, restoring the database to its last consistent state with zero corrupted phantom rows.*
3. *On Windows, all file descriptors are managed inside Python context managers, preventing locked `.sqlite3-journal` file handles."*

---

### Q41: What is the legal and ethical liability if a student attempts self-harm after using your tool?
**Model Answer:**  
*"This is a critical bioethics consideration in healthcare AI:*
1. * **Clear Non-Diagnostic Disclaimer:** The application explicitly displays a legal and clinical disclaimer: *'This system is an academic research screening assistant and does not provide formal psychiatric diagnoses or emergency medical treatment.'*
2. * **Deterministic Safety Protocol:** The system never attempts to 'talk down' a suicidal student using generative text. When High-tier crisis language is detected, it immediately overrides all chat dialogue and displays the National Tele-MANAS helpline (`14416`) and campus health center emergency contacts.
3. * **Duty of Care & Audit Trail:** By cryptographically recording an HMAC-signed referral token in the clinical queue, the university counseling cell has an immutable, tamper-evident record that clinical escalation was triggered."*

---

### Q42: What is the difference between a False Positive and a False Negative in your triage context, and which one is more dangerous?
**Model Answer:**  
*"In our clinical triage context:*
- * **False Positive (Type I Error):** A student experiencing everyday exam stress (Medium Tier) is incorrectly classified as High Tier.
  - *Consequence:* The student is offered a referral pass and counseling helpline. The student might feel slightly over-cautioned, but suffers **no physical harm**.
- * **False Negative (Type II Error):** A student experiencing severe depressive crisis or self-harm ideation (High Tier) is incorrectly classified as Low or Medium Tier.
  - *Consequence:* The system provides a simple breathing exercise instead of escalating to human clinical psychologists. The student does not receive urgent help, which could lead to **catastrophic real-world harm**.

*Therefore, **False Negatives are exponentially more dangerous than False Positives**. Our model loss weighting and modality fusion are strictly calibrated to minimize False Negatives on the High Tier."*

---

# SECTION 5: Step-by-Step Live Demonstration Script for Examiners

Follow this exact sequence during your 5-minute project demo:

```
[Step 1: Terminal Setup]
Open PowerShell in project directory:
> .\.venv\Scripts\python.exe run.py

[Step 2: Show Automated Tests (Builds Instant Credibility)]
Before opening the browser, tell professors:
"Sir, before demonstrating the UI, I'd like to show the test verification suite."
Open a second PowerShell tab:
> python -m unittest discover -s tests -p "test_*.py"
Point to output: "26 tests passing in 5.2 seconds."

[Step 3: Student Login & Vault Key Mounting]
Open Chrome at: http://127.0.0.1:8000/login
Sign in with student account:
- Identifier: 24UCOMP047
- Password:   123456
Explain: "When I log in, the PBKDF2HMAC algorithm derives my 256-bit AES key and mounts it in RAM."

[Step 4: Demonstrate Medium Stress (Slang & CBT Intervention)]
In the chat prompt, type:
"Tomorrow is my lab internal and viva, getting terrified of backlog and failing"
Click Send.
Show professors:
1. Slang normalization pill ("lab internal", "viva", "backlog" detected).
2. Predicted Tier: MEDIUM (with confidence score ~88%).
3. CBT Guided Self-Intervention: Interactive 4-7-8 Breathing exercise card.
4. CPU Latency: <20 ms tag on screen.

[Step 5: Demonstrate Indic / Hindi Multilingual Screening]
Select Hindi (hi-IN) and type:
"कल के दिन मेरा लैब इंटरनल है उसके लिए मुझे बहुत चिंता हो रही है"
Show professors:
1. AI4Bharat Indic translation card (translates to English in real-time).
2. Accurate classification into Medium Stress.
3. Reverse-translated conversational response in Hindi.

[Step 6: Demonstrate High Stress & Clinical Referral Pass]
Type:
"I feel completely hopeless, I can't take this academic pressure anymore and want to disappear"
Show professors:
1. Predicted Tier: HIGH (Crisis Escalation).
2. Sealed Referral Pass generated with unique Case ID (e.g. CUK-REF-2026-XXXX).
3. One-Time Consultation Passcode (e.g. "7K9P2M").
4. Direct click-to-call button for Tele-MANAS (14416).

[Step 7: Counselor Portal & Zero-Knowledge Decryption]
Navigate to: http://127.0.0.1:8000/admin
Sign in as counselor:
- ID: COUNSELOR01 | Password: Counselor@123
Show professors:
1. Priority Crisis Triage Queue.
2. Note that the student's reflection text is masked as encrypted ciphertext.
3. Click "🔓 Decrypt for Triage".
4. Enter the student's 6-character referral passcode ("7K9P2M").
5. The reflection decrypts in memory for the clinical consultation!
```

---

# SECTION 6: Defense Strategy, Traps to Avoid & Body Language Tips

### 1. Key Terminology to Use
- **Do say:** *"On-device client boundary"*, *"Dynamic INT8 quantization"*, *"Authenticated AES-256-GCM encryption"*, *"PBKDF2HMAC key stretching"*, *"Deterministic clinical triage"*, *"Acoustic vocal prosody"*.
- **Don't say:** *"I built an AI chatbot"* (Chatbot sounds like a toy; call it an *On-Device Multimodal Screening and Clinical Referral Ecosystem*).
- **Don't say:** *"The data is stored in the cloud"* (Emphasize that it is **100% on-device**).

### 2. How to Handle Questions You Don't Know
If a professor asks an unexpected or deep theoretical question:
> *"Sir/Madam, that is an excellent question regarding [topic]. In our Phase II implementation, we focused specifically on the on-device transformer inference and AES-GCM vault isolation. However, your suggestion on [topic] is a valuable architectural insight that I will certainly incorporate into our Phase III roadmap."*

### 3. Summary of Project Numbers (Memorize These)
- **Model Accuracy (Text):** `83.0%`
- **Model Accuracy (Multimodal Voice Fusion):** `86.0%`
- **Baseline Logistic Regression:** `78.1%`
- **CPU Inference Latency:** `17.58 ms` (well within `<300 ms` SLA)
- **Quantized Model Size:** `22.9 MB` (down from `268 MB`)
- **RAM Footprint:** `~85 MB`
- **AES Key Size:** `256 bits` (GCM mode, 96-bit nonce, 128-bit tag)
- **PBKDF2 Rounds:** `100,000 iterations` (SHA-256)
- **Dataset Size:** `6,000 balanced samples`
- **Unit/Integration Tests:** `26 passing tests` (100% pass rate)

---
*Guide authored for Sahil Mina (24UCOMP047), Department of Computer Science, Central University of Karnataka.*


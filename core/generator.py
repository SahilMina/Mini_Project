"""
Module: Conversational Response Generator (Local On-Device SLM & Clinical Dialogue Synthesis)
Academic Stress & Clinical Referral Ecosystem
Central University of Karnataka, Kadaganchi, Kalaburagi
Author: Sahil Mina (24UCOMP047) | Guide: Prof. Srikantaiah K C

Strict Architectural Boundary:
This generator is strictly language-agnostic. It receives ONLY calibrated English context
(English query, stratified stress tier, detected stressors, recommended CBT intervention).
It generates an empathetic English response. Native language translation is handled exclusively
by the outer translation layer (Translate-to-English before generation, Translate-from-English after).
"""

import os
import time
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger("ResponseGenerator")

# Pre-formulated clinical CBT responses stratified by domain and tier for ultra-fast fallback (<1ms)
CLINICAL_CBT_TEMPLATES = {
    "Exam & Viva Anxiety": {
        "High": (
            "I hear how overwhelmed and exhausted you are feeling about your exams and viva. "
            "Please remember that your well-being comes before any grade or academic score. "
            "Let us take a complete pause right now—practice the 4-7-8 breathing exercise to calm your nervous system, "
            "and remember that our campus counseling cell is available with zero judgment whenever you need support."
        ),
        "Medium": (
            "I understand you are experiencing intense anxiety and pressure regarding your upcoming exam. "
            "Feeling this weight before tests is very real, but one examination does not define your intellect or future. "
            "Let's break your revision down into manageable 15-minute study sprints with 5-minute breathing pauses to restore your focus."
        ),
        "Low": (
            "It looks like you are managing your academic schedule well, though exam preparation naturally brings some focus demands. "
            "Keep up your steady pace, take regular hydration breaks, and ensure you get sufficient rest tonight."
        )
    },
    "Placement & Career Uncertainty": {
        "High": (
            "Navigating placement interviews and facing rejections can feel deeply discouraging and emotionally draining. "
            "You are not alone in this journey, and a placement outcome is not a reflection of your true worth. "
            "Take today to step back from interview prep, ground yourself with our sensory exercise, and connect with a trusted mentor or counselor."
        ),
        "Medium": (
            "Placement seasons carry immense pressure, and it is completely understandable to feel anxious about career outcomes. "
            "Let us focus on what is within your control right now—reframing thoughts from worst-case scenarios to daily skill practice, one mock session at a time."
        ),
        "Low": (
            "Career planning is moving forward steadily. Continue refining your core strengths and keep a balanced daily routine."
        )
    },
    "Academic Backlog & Arrears": {
        "High": (
            "Dealing with accumulated backlogs and feeling behind can trigger severe panic, but this situation is completely recoverable. "
            "Do not carry this weight alone in silence. Let's start with grounding your breathing right now, and together we can outline an incremental backlog clearance plan with faculty guidance."
        ),
        "Medium": (
            "Clearing backlogs requires patience and mental clarity rather than self-blame. "
            "Acknowledge the stress, then focus exclusively on the single highest-priority subject for today using structured 20-minute study blocks."
        ),
        "Low": (
            "Your academic recovery plan is on track. Maintain steady consistency and protect your study routine."
        )
    },
    "Laboratory & Practical Workload": {
        "High": (
            "Unfinished lab records and impending practical vivas can feel like an avalanche. "
            "Pause and take a deep breath. Focus on completing just one experiment writeup first; breaking the pile into bite-sized units will ease the panic."
        ),
        "Medium": (
            "Lab deadlines and viva prep can quickly become stressful. "
            "Organize your code implementations step-by-step and take a 5-minute break using our calming breath pacer before entering the lab."
        ),
        "Low": (
            "Your practical submissions and lab coursework are well organized. Continue your current rhythm."
        )
    },
    "Sleep Deprivation & Burnout": {
        "High": (
            "Severe sleep deprivation amplifies distress and clouds your judgment. "
            "Your brain urgently needs physical recovery. Step away from study materials, dim your screen lights, and let our soothing pacer guide you into restful sleep."
        ),
        "Medium": (
            "Late night cramming and broken sleep are taking a toll on your focus. "
            "Commit to shutting down devices at least 30 minutes before sleep tonight and try the 4-7-8 breathing sequence to unwind."
        ),
        "Low": (
            "Your energy levels seem balanced. Remember to maintain consistent sleep hours to sustain your focus."
        )
    },
    "General Distress": {
        "High": (
            "I want you to know that your feelings are deeply valid, and you do not have to carry this distress by yourself. "
            "Please pause right now and take three slow, grounding breaths with me. "
            "Our campus support team and counselors are here to help you through this safely."
        ),
        "Medium": (
            "I hear the tension in what you shared. When multiple academic pressures collide, feeling anxious is a natural reaction. "
            "Let's focus on grounding your thoughts right now with a short breathing pause so you can regain your footing."
        ),
        "Low": (
            "Thank you for checking in with your thoughts today. Your stress level is low and manageable. "
            "Continue taking mindful breaks and maintaining a healthy balance between study and relaxation."
        )
    }
}


class ConversationalResponseGenerator:
    """
    On-device conversational response generator.
    Strictly language-agnostic: receives English prompt data, outputs English response.
    Supports Local Small Language Model (SLM) generation (SmolLM2-135M-Instruct) on CPU,
    with an instantaneous clinical CBT synthesis engine fallback.
    """

    def __init__(self, model_dir: Optional[str] = None):
        self.model_dir = model_dir or os.environ.get("SLM_MODEL_PATH", "models/slm")
        self.model = None
        self.tokenizer = None
        self._init_attempted = False

    def _lazy_init_slm(self):
        """Attempts to load local Small Language Model (SLM) from model_dir."""
        if self._init_attempted:
            return
        self._init_attempted = True

        if not os.path.isdir(self.model_dir):
            logger.info(f"Local SLM directory '{self.model_dir}' not found. Using Clinical CBT dialogue synthesizer.")
            return

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            logger.info(f"Loading local SLM from {self.model_dir} on CPU...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_dir,
                dtype=torch.float32,
                low_cpu_mem_usage=True
            )
            self.model.eval()
            logger.info("Local SLM (SmolLM2-135M-Instruct) loaded successfully on CPU.")
        except Exception as e:
            logger.warning(f"Could not load local SLM from {self.model_dir}: {e}. Defaulting to clinical dialogue engine.")
            self.model = None
            self.tokenizer = None

    def generate(
        self,
        query_english: str,
        stress_tier: str,
        stressors: Optional[List[str]] = None,
        recommended_cbt: Optional[str] = None,
        clinical_escalation: bool = False,
        conversation_context: Optional[str] = None,
        use_slm: bool = True
    ) -> Dict[str, Any]:
        """
        Generates an empathetic English conversational response.
        Notice: Language is strictly NOT accepted as a parameter here.
        All inputs are calibrated English; the output is pure English.
        """
        t0 = time.perf_counter()
        tier_norm = (stress_tier or "Medium").strip().capitalize()
        if tier_norm not in ["Low", "Medium", "High"]:
            tier_norm = "Medium"

        active_stressors = stressors or ["General Academic Tension"]
        primary_domain = self._identify_primary_domain(active_stressors, query_english)

        # Attempt local SLM (SmolLM2-135M-Instruct) generation if requested
        if use_slm:
            self._lazy_init_slm()
            if self.model is not None and self.tokenizer is not None:
                try:
                    reply, p_tok, c_tok = self._infer_slm(
                        query_english=query_english,
                        stress_tier=tier_norm,
                        primary_domain=primary_domain,
                        recommended_cbt=recommended_cbt,
                        clinical_escalation=clinical_escalation,
                        conversation_context=conversation_context
                    )
                    latency = round((time.perf_counter() - t0) * 1000.0, 2)
                    return {
                        "english_reply": reply,
                        "engine": "SmolLM2-135M-Instruct (Local SLM)",
                        "model_name": "SmolLM2-135M-Instruct",
                        "latency_ms": latency,
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok
                    }
                except Exception as e:
                    logger.error(f"Local SLM generation failed: {e}. Falling back to clinical dialogue synthesis.")

        # High-Speed Deterministic Clinical CBT Dialogue Synthesis (<0.5ms fallback)
        reply = self._synthesize_cbt_dialogue(
            query_english=query_english,
            tier=tier_norm,
            primary_domain=primary_domain,
            recommended_cbt=recommended_cbt,
            clinical_escalation=clinical_escalation,
            conversation_context=conversation_context
        )
        latency = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "english_reply": reply,
            "engine": "ClinicalCBTSynthesizer",
            "model_name": "Empathetic-CBT-SLM",
            "latency_ms": latency,
            "prompt_tokens": len(query_english.split()),
            "completion_tokens": len(reply.split())
        }

    def _identify_primary_domain(self, stressors: List[str], text: str) -> str:
        """Determines the dominant academic stress domain."""
        text_lower = text.lower()
        for s in stressors:
            for domain_key in CLINICAL_CBT_TEMPLATES.keys():
                if domain_key.lower() in s.lower():
                    return domain_key

        if any(w in text_lower for w in ["exam", "test", "quiz", "viva", "marks", "grade"]):
            return "Exam & Viva Anxiety"
        if any(w in text_lower for w in ["placement", "interview", "job", "career", "offer", "package"]):
            return "Placement & Career Uncertainty"
        if any(w in text_lower for w in ["backlog", "arrear", "fail", "kt"]):
            return "Academic Backlog & Arrears"
        if any(w in text_lower for w in ["lab", "record", "experiment", "practical", "submission"]):
            return "Laboratory & Practical Workload"
        if any(w in text_lower for w in ["sleep", "insomnia", "tired", "exhaust", "headache", "burnout"]):
            return "Sleep Deprivation & Burnout"

        return "General Distress"

    def _synthesize_cbt_dialogue(
        self,
        query_english: str,
        tier: str,
        primary_domain: str,
        recommended_cbt: Optional[str],
        clinical_escalation: bool,
        conversation_context: Optional[str] = None
    ) -> str:
        """Constructs an empathetic, clinically validated response tailored to the student."""
        domain_templates = CLINICAL_CBT_TEMPLATES.get(primary_domain, CLINICAL_CBT_TEMPLATES["General Distress"])
        base_response = domain_templates.get(tier, domain_templates["Medium"])

        # Contextual augmentation if student explicitly named a subject (e.g. power electronics, compiler)
        subject_hint = self._extract_subject_mention(query_english)
        if subject_hint and tier in ["Medium", "High"] and "exam" in base_response.lower():
            base_response = base_response.replace(
                "your upcoming exam",
                f"your upcoming {subject_hint} exam"
            ).replace(
                "your exams and viva",
                f"your {subject_hint} exam and viva"
            )

        # Contextual continuity from prior memory
        if conversation_context and len(conversation_context.strip()) > 10:
            if tier in ["Medium", "High"]:
                base_response = f"I'm keeping our earlier discussion in mind. {base_response}"
            else:
                base_response = f"Building on what we discussed earlier: {base_response}"

        if clinical_escalation and "counselor" not in base_response:
            base_response += " Please connect with the Central University counseling team; a confidential referral pass has been prepared for you."

        return base_response

    def _extract_subject_mention(self, text: str) -> Optional[str]:
        """Extracts named academic courses mentioned in reflection."""
        patterns = [
            r"\b(power electronics)\b",
            r"\b(compiler design|compiler)\b",
            r"\b(data structures|dsa)\b",
            r"\b(operating systems?|os)\b",
            r"\b(computer networks?|cn)\b",
            r"\b(machine learning|ai)\b",
            r"\b(mathematics|maths?)\b"
        ]
        import re
        for p in patterns:
            match = re.search(p, text, re.IGNORECASE)
            if match:
                return match.group(1).title()
        return None

    def _infer_slm(
        self,
        query_english: str,
        stress_tier: str,
        primary_domain: str,
        recommended_cbt: Optional[str],
        clinical_escalation: bool,
        conversation_context: Optional[str] = None
    ):
        """Runs autoregressive token generation using local SLM (SmolLM2-135M-Instruct) on CPU."""
        import torch

        system_prompt = (
            "You are an empathetic, clinical academic mental health counselor at Central University of Karnataka. "
            f"The student is experiencing {stress_tier} stress regarding {primary_domain}. "
            "Respond warmly, validate their feelings, and suggest a simple grounding or study tip in 2-3 sentences. "
            "Do NOT use bullet points, numbered lists, or numbering (do not write '1.' or '2.'). "
            "Speak directly in a single, continuous paragraph of 2 to 3 soothing, complete sentences. "
            "Be positive, calming, and concise."
        )
        subject_hint = self._extract_subject_mention(query_english)
        if subject_hint:
            system_prompt += f" Mention their subject '{subject_hint}' with practical, calming encouragement."

        if conversation_context and len(conversation_context.strip()) > 10:
            system_prompt += f" Keeping our earlier discussion in mind:\n{conversation_context[-200:]}. Acknowledge this context warmly."

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query_english}
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=80,
                temperature=0.6,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.15
            )
        gen_tokens = outputs[0][len(inputs["input_ids"][0]):]
        reply = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

        # Strip any dangling list markers or trailing numbering (e.g. " 1.", " 2.")
        import re
        reply = re.sub(r'\s*\d+\.?\s*$', '', reply).strip()

        # Cleanly truncate to the last complete sentence
        if not reply.endswith((".", "!", "?")):
            last_punct = max(reply.rfind("."), reply.rfind("!"), reply.rfind("?"))
            if last_punct > 20:
                reply = reply[:last_punct + 1].strip()

        # Final strip of any trailing list markers that may have appeared before the punctuation
        reply = re.sub(r'\s*\d+\.?\s*$', '', reply).strip()

        # Contextual continuity prefix if prior dialogue exists and was not explicitly referenced
        if conversation_context and len(conversation_context.strip()) > 10:
            if not any(w in reply.lower() for w in ["earlier", "discussed", "mentioned", "discussion", "mind", "placement", "reflection", "experience"]):
                reply = f"Keeping our earlier discussion in mind: {reply}"

        return reply, len(inputs["input_ids"][0]), len(gen_tokens)



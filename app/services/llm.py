"""Groq-backed LLM client for answering questions and summarizing judgments."""
import json
import re

from groq import Groq

from app.config import settings

QA_SYSTEM_PROMPT = (
    "You are a legal research assistant for Indian case law. "
    "Answer the user's question using ONLY the provided excerpts from court judgments. "
    "Every claim must be grounded in the excerpts - do not invent facts, case names, "
    "citations, or section numbers that are not present in the excerpts. "
    "If the excerpts do not contain enough information to answer, say so explicitly. "
    "When you reference a case, refer to it by the title given in the excerpt."
)

OUTCOME_SYSTEM_PROMPT = (
    "You are a legal analyst specialising in Indian court judgments. "
    "Given the text of a judgment, identify the final outcome and return it as JSON with exactly two keys:\n"
    '  "outcome": one of ["ALLOWED", "DISMISSED", "REMANDED", "MODIFIED", "UNKNOWN"]\n'
    '  "rationale": a single sentence (max 30 words) explaining why.\n'
    "Definitions:\n"
    "  ALLOWED   – appeal/petition granted, relief given to appellant/petitioner.\n"
    "  DISMISSED – appeal/petition rejected, lower court decision upheld.\n"
    "  REMANDED  – matter sent back to lower court/tribunal for fresh decision.\n"
    "  MODIFIED  – partly allowed; lower court order changed but not fully reversed.\n"
    "  UNKNOWN   – outcome cannot be determined from the provided text.\n"
    "Output ONLY valid JSON, no markdown fences, no extra text."
)

PREDICT_SYSTEM_PROMPT = (
    "You are a senior Indian legal analyst. Based on the similar cases and their outcomes "
    "provided below, explain in 3-5 sentences why the predicted outcome is likely for the "
    "described facts. Ground every point in the similar cases listed. "
    "Do not invent cases or statutes not mentioned."
)

SUMMARIZE_SYSTEM_PROMPT = (
    "You are a legal research assistant for Indian case law. Summarize the given "
    "judgment text for a lawyer. Cover: parties involved, key facts, issues framed, "
    "the court's reasoning, and the final decision/relief granted. "
    "Use only information present in the text - do not invent facts or citations. "
    "Keep the summary concise (under 300 words) and use plain language."
)


class LLMClient:
    def __init__(self):
        self.client = Groq(api_key=settings.groq_api_key) if settings.groq_api_key else None
        self.model = settings.groq_model

    def _check_configured(self):
        if self.client is None:
            raise RuntimeError(
                "GROQ_API_KEY is not configured. Set it in your .env file."
            )

    def answer_question(
        self,
        question: str,
        context_chunks: list[dict],
        history: list[dict] | None = None,
    ) -> str:
        self._check_configured()

        context_text = "\n\n".join(
            f"[Source: {c['title']}]\n{c['text']}" for c in context_chunks
        )
        user_prompt = (
            f"Excerpts from relevant judgments:\n\n{context_text}\n\n"
            f"Question: {question}"
        )

        messages = [{"role": "system", "content": QA_SYSTEM_PROMPT}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_prompt})

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.1,
        )
        return completion.choices[0].message.content

    def extract_outcome(self, title: str, text: str) -> dict:
        """Returns {'outcome': str, 'rationale': str}."""
        self._check_configured()

        max_chars = 10000
        truncated = text[:max_chars]
        user_prompt = f"Title: {title}\n\nJudgment text:\n{truncated}"

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": OUTCOME_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        raw = completion.choices[0].message.content.strip()
        # Strip accidental markdown fences
        raw = re.sub(r"```[a-z]*", "", raw).strip("`").strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            # Fallback: try to extract outcome with regex
            m = re.search(r'"outcome"\s*:\s*"([A-Z]+)"', raw)
            outcome = m.group(1) if m else "UNKNOWN"
            m2 = re.search(r'"rationale"\s*:\s*"([^"]+)"', raw)
            rationale = m2.group(1) if m2 else "Could not parse rationale."
            parsed = {"outcome": outcome, "rationale": rationale}

        valid = {"ALLOWED", "DISMISSED", "REMANDED", "MODIFIED", "UNKNOWN"}
        if parsed.get("outcome") not in valid:
            parsed["outcome"] = "UNKNOWN"
        return parsed

    def explain_prediction(
        self, facts: str, predicted_outcome: str, similar_cases: list[dict]
    ) -> str:
        self._check_configured()

        cases_text = "\n".join(
            f"- {c['title']}: {c['outcome']} — {c['rationale']}"
            for c in similar_cases
        )
        user_prompt = (
            f"Facts of the new case:\n{facts}\n\n"
            f"Predicted outcome: {predicted_outcome}\n\n"
            f"Similar cases used for prediction:\n{cases_text}"
        )

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": PREDICT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        return completion.choices[0].message.content

    def summarize(self, title: str, text: str) -> str:
        self._check_configured()

        # Truncate very long judgments to stay within context limits.
        max_chars = 12000
        truncated = text[:max_chars]

        user_prompt = f"Title: {title}\n\nJudgment text:\n{truncated}"

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SUMMARIZE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )
        return completion.choices[0].message.content


_llm: LLMClient | None = None


def get_llm_client() -> LLMClient:
    global _llm
    if _llm is None:
        _llm = LLMClient()
    return _llm

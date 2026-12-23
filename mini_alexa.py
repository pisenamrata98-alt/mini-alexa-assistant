import datetime
import json
import math
import os
import re
from pathlib import Path

LOG_FILE = Path("assistant_logs.jsonl")


class IntentClassifier:
    """Lightweight ML intent classifier with a deterministic rule fallback."""

    TRAINING_DATA = [
        ("what time is it", "time"),
        ("tell me the current time", "time"),
        ("clock please", "time"),
        ("what is today's date", "date"),
        ("date today", "date"),
        ("what day is it", "date"),
        ("calculate 12 * 8", "calc"),
        ("math 45 + 19", "calc"),
        ("solve 100 / 4", "calc"),
        ("add a note buy milk", "note_add"),
        ("remember to submit assignment", "note_add"),
        ("show my notes", "note_list"),
        ("list notes", "note_list"),
        ("tell me a study tip", "tip"),
        ("motivate me", "tip"),
        ("hello", "greet"),
        ("hi there", "greet"),
        ("help", "help"),
        ("what can you do", "help"),
    ]

    def __init__(self) -> None:
        self.model = None
        self._fit_if_available()

    def _fit_if_available(self) -> None:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline

            texts = [t for t, _ in self.TRAINING_DATA]
            labels = [y for _, y in self.TRAINING_DATA]
            self.model = make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2)),
                LogisticRegression(max_iter=500),
            )
            self.model.fit(texts, labels)
        except ImportError:
            self.model = None

    def predict(self, text: str) -> tuple[str, float, str]:
        cleaned = text.lower().strip()

        # Fast deterministic overrides for unambiguous commands
        if re.search(r"\b(time|clock)\b", cleaned) and "date" not in cleaned:
            return "time", 0.99, "rule"
        if re.search(r"\b(date|today|day)\b", cleaned) and "time" not in cleaned:
            return "date", 0.99, "rule"
        if re.search(r"[0-9]+\s*[\+\-\*\/\^]\s*[0-9]+", cleaned) or cleaned.startswith(("calc ", "math ", "solve ")):
            return "calc", 0.99, "rule"

        if self.model is not None:
            probs = self.model.predict_proba([cleaned])[0]
            best_idx = int(probs.argmax())
            intent = str(self.model.classes_[best_idx])
            confidence = float(probs[best_idx])
            if confidence >= 0.45:
                return intent, confidence, "ml"

        if any(k in cleaned for k in ("note", "remind", "remember")):
            if any(w in cleaned for w in ("show", "list", "view", "read")):
                return "note_list", 0.75, "rule"
            return "note_add", 0.75, "rule"
        if any(k in cleaned for k in ("hi", "hello", "hey")):
            return "greet", 0.80, "rule"
        if "help" in cleaned or "can you do" in cleaned:
            return "help", 0.85, "rule"
        return "unknown", 0.0, "fallback"


class MiniAlexa:
    def __init__(self, notes_file: str = "notes.json") -> None:
        self.classifier = IntentClassifier()
        self.notes_path = Path(notes_file)
        self.notes = self._load_notes()

    def _load_notes(self) -> list[str]:
        if not self.notes_path.exists():
            return []
        try:
            data = json.loads(self.notes_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []

    def _save_notes(self) -> None:
        self.notes_path.write_text(json.dumps(self.notes, indent=2), encoding="utf-8")

    @staticmethod
    def _safe_calc(expression: str) -> str:
        expr = re.sub(r"^(calculate|math|solve)\s+", "", expression.strip(), flags=re.I)
        expr = expr.replace("^", "**")
        if not re.fullmatch(r"[0-9\.\+\-\*\/\(\)\s]+", expr):
            return "I can only safely calculate basic numbers and +, -, *, /, ^, and parentheses."
        try:
            allowed_names = {"math": math}
            result = eval(expr, {"__builtins__": {}}, allowed_names)
            return f"Result: {result}"
        except ZeroDivisionError:
            return "Cannot divide by zero."
        except Exception:
            return "Couldn't parse that math expression."

    def handle(self, user_input: str) -> str:
        text = user_input.strip()
        if not text:
            return "Say something—like 'time', 'date', 'calc 24 * 7', or 'help'."

        intent, confidence, source = self.classifier.predict(text)
        now = datetime.datetime.now()

        if intent == "greet":
            reply = "Hi! I'm Mini Alexa. Ask me for the time, date, math, or notes."
        elif intent == "time":
            reply = f"Current time: {now.strftime('%I:%M:%S %p')}"
        elif intent == "date":
            reply = f"Today's date: {now.strftime('%A, %d %B %Y')}"
        elif intent == "calc":
            reply = self._safe_calc(text)
        elif intent == "note_add":
            note_text = re.sub(
                r"^(add a note|note|remind me to|remember to)\s+", "", text, flags=re.I
            ).strip()
            if not note_text:
                note_text = text
            self.notes.append(note_text)
            self._save_notes()
            reply = f"Saved note #{len(self.notes)}: {note_text}"
        elif intent == "note_list":
            if not self.notes:
                reply = "You don't have any saved notes yet."
            else:
                lines = [f"{i + 1}. {n}" for i, n in enumerate(self.notes)]
                reply = "Your notes:\n" + "\n".join(lines)
        elif intent == "tip":
            reply = "Break study blocks into 25-minute sprints and write a 3-line summary after each."
        elif intent == "help":
            reply = (
                "Commands you can try:\n"
                "- time / date\n"
                "- calc 18 * 6 + 4\n"
                "- note submit lab report\n"
                "- show notes\n"
                "- exit"
            )
        else:
            reply = "I didn't recognize that command. Type 'help' to see supported tasks."

        self._log(text, intent, confidence, source, reply)
        return f"{reply}  [{source}:{intent} {confidence:.2f}]"

    @staticmethod
    def _log(user_input: str, intent: str, confidence: float, source: str, reply: str) -> None:
        record = {
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "input": user_input,
            "intent": intent,
            "confidence": round(confidence, 3),
            "source": source,
            "reply": reply,
        }
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


def main() -> None:
    bot = MiniAlexa()
    print("Mini Alexa started. Type 'exit' to quit.")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if user_input.lower() in {"exit", "quit", "bye"}:
            print("Mini Alexa: Goodbye!")
            break
        print(f"Mini Alexa: {bot.handle(user_input)}")


if __name__ == "__main__":
    if os.environ.get("MINI_ALEXA_SELFTEST") == "1":
        bot = MiniAlexa(notes_file="test_notes.json")
        for sample in ["hi", "what time is it", "calc 12 * 3", "note finish report", "show notes"]:
            print(bot.handle(sample))
    else:
        main()

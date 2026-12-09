"""LangChain chatbot that routes questions to reservation / cancellation / menu / hours / general.

Assignment 4 additions:
  • LLM-based intent classifier with two new routes: reservation and cancellation
  • _handle_reservation  — LLM extracts name/date/time/party size → saved in SQLite
  • _handle_cancellation — finds the booking ID → marks it cancelled in SQLite
  • _notify_n8n          — fires a webhook to n8n on every booking AND cancellation

LLM: OpenAI (gpt-4o-mini) if OPENAI_API_KEY is set, otherwise free local Ollama (llama3.2).
"""

import json
import os
import re
import urllib.request
from datetime import date
from typing import List, Optional

import requests
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from restaurant_db import (
    book_reservation, cancel_reservation, get_reservation,
    get_restaurant_details_and_hours, search_menu_items,
)

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

VALID_ROUTES = {"reservation", "cancellation", "menu", "hours", "general"}


def _ollama_is_running() -> bool:
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        return True
    except Exception:
        return False


def _load_llm(model_name: str):
    """OpenAI if a key exists, else local Ollama if it is running, else None."""
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model_name, temperature=0), f"OpenAI {model_name}"
    if _ollama_is_running():
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            from langchain_community.chat_models import ChatOllama
        model = os.getenv("OLLAMA_MODEL", "llama3.2")
        return ChatOllama(model=model, temperature=0), f"Ollama {model}"
    return None, "no LLM (keyword fallback)"


def _parse_json(raw: str) -> dict:
    """Small local models sometimes wrap JSON in ```json fences or add text — find the {...}."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise json.JSONDecodeError("No JSON object found", raw, 0)
    return json.loads(match.group(0))


class RestaurantChatbot:
    """RAG-style restaurant assistant backed by SQLite tables."""

    def __init__(self, db_path: str, model_name: str = "gpt-4o-mini") -> None:
        self.db_path = db_path
        self.llm, self.llm_name = _load_llm(model_name)
        self.last_notification: Optional[str] = None   # n8n's reply, shown in the UI

        # ── ANSWER PROMPT ────────────────────────────────────────────────
        self.answer_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful restaurant assistant. Use only the provided context. "
                    "If context does not contain the answer, say you are not sure and ask a clarifying question. "
                    "Never ask which restaurant the user means.",
                ),
                ("human", "Question: {question}\n\nContext:\n{context}"),
            ]
        )

    # ═════════════════════════════════════════════════════════════════════
    # CLASSIFIER — the LLM decides the intent (5 categories)
    # ═════════════════════════════════════════════════════════════════════
    def classify_question(self, question: str) -> str:
        """Use the LLM to classify the user's intent."""
        if not self.llm:
            return self._keyword_route(question)

        classify_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a router for a restaurant chatbot. "
             "Classify the user message into exactly one of these categories:\n"
             "  reservation   — user wants to book a table\n"
             "  cancellation  — user wants to cancel an existing booking\n"
             "  menu          — questions about food, drinks, or prices\n"
             "  hours         — questions about opening hours or location\n"
             "  general       — anything else\n"
             "Return ONLY the single category word. No punctuation, no explanation."),
            ("human", "{question}")
        ])
        chain = classify_prompt | self.llm | StrOutputParser()
        result = chain.invoke({"question": question}).strip().lower().strip(".'\"` ")
        if result in VALID_ROUTES:
            return result
        # Safety net: small models sometimes answer "Category: reservation" or a sentence
        for route in VALID_ROUTES:
            if route in result:
                return route
        return "general"

    @staticmethod
    def _keyword_route(question: str) -> str:
        """Backup routing when no LLM is available (same idea as the original keyword fallback)."""
        q = question.lower()
        if any(k in q for k in ["cancel", "call off"]):
            return "cancellation"
        if any(k in q for k in ["book", "reserve", "reservation", "table for"]):
            return "reservation"
        if any(k in q for k in ["menu", "dish", "food", "price", "vegan", "vegetarian", "spicy", "drink"]):
            return "menu"
        if any(k in q for k in ["hour", "open", "close", "address", "phone", "location", "email", "website"]):
            return "hours"
        return "general"

    # ═════════════════════════════════════════════════════════════════════
    # Original context builders (menu + details)
    # ═════════════════════════════════════════════════════════════════════
    def _build_menu_context(self, question: str) -> tuple[str, bool]:
        rows = search_menu_items(self.db_path, question)
        if not rows:
            return "No menu records matched the question.", False
        lines: List[str] = []
        for row in rows:
            veg    = "vegetarian" if row["is_vegetarian"] else "non-vegetarian"
            spicy  = "spicy"      if row["is_spicy"]      else "not spicy"
            status = "available"  if row["is_available"]  else "currently unavailable"
            lines.append(
                f"- {row['item_name']} ({row['category']}): {row['description']} | "
                f"${row['price']:.2f} | {veg}, {spicy}, {status}"
            )
        return "\n".join(lines), True

    def _build_details_context(self) -> str:
        details, hours = get_restaurant_details_and_hours(self.db_path)
        if not details:
            return "No restaurant details found."
        details_text = (
            f"Name: {details['name']}\n"
            f"Address: {details['address']}\n"
            f"Phone: {details['phone']}\n"
            f"Email: {details['email']}\n"
            f"Website: {details['website']}"
        )
        hours_lines = [
            f"- {h['day_of_week']}: {h['open_time']} to {h['close_time']}"
            + (f" ({h['notes']})" if h.get("notes") else "")
            for h in hours
        ]
        return details_text + "\n\nOpening Hours:\n" + "\n".join(hours_lines)

    # ═════════════════════════════════════════════════════════════════════
    # NEW: reservation handler — LLM extracts details → SQLite → n8n
    # ═════════════════════════════════════════════════════════════════════
    def _handle_reservation(self, question: str) -> str:
        if not self.llm:
            return "Please call us directly to make a reservation!"

        extract_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Extract reservation details from the message. "
             "Return ONLY valid JSON with keys: "
             "customer_name, date, time, party_size, contact. "
             "Use null for missing fields. No explanation.\n"
             "Rules: date as YYYY-MM-DD (today is {today}; if a weekday like 'Friday' is "
             "given, use the next such date), time as HH:MM in 24-hour format, "
             "party_size as a number."),
            ("human", "{question}")
        ])
        chain = extract_prompt | self.llm | StrOutputParser()
        raw = chain.invoke({"question": question, "today": date.today().isoformat()})

        try:
            details = _parse_json(raw)
            required = ["customer_name", "date", "time", "party_size"]
            if not all(details.get(k) for k in required):
                return ("I need your name, date, time, and party size. "
                        "Example: 'Table for 2 on Friday at 7pm, name is Sara'")

            res_id = book_reservation(
                self.db_path,
                details["customer_name"], details["date"],
                str(details["time"]), int(details["party_size"]),
                details.get("contact")
            )
            self._notify_n8n({**details, "id": res_id}, event="reservation")
            return (f"✅ Reservation confirmed!\n"
                    f"Name: {details['customer_name']}\n"
                    f"Date: {details['date']} at {details['time']}\n"
                    f"Party of {details['party_size']} · Booking #{res_id}")
        except (json.JSONDecodeError, ValueError, TypeError):
            return "Sorry, I couldn't process that. Please try again."

    # ═════════════════════════════════════════════════════════════════════
    # NEW: cancellation handler — booking ID → SQLite → n8n
    # ═════════════════════════════════════════════════════════════════════
    def _handle_cancellation(self, question: str) -> str:
        match = re.search(r"\b(\d+)\b", question)
        if not match:
            return "Please provide your booking ID number to cancel."

        res_id = int(match.group(1))
        booking = get_reservation(self.db_path, res_id)
        if not cancel_reservation(self.db_path, res_id):
            return f"I couldn't find an active reservation #{res_id}. Please check the number."

        # send the booking details too, so n8n can write a personal message
        self._notify_n8n({"id": res_id,
                          "customer_name": booking["customer_name"],
                          "date": booking["date"],
                          "time": booking["time"],
                          "party_size": booking["party_size"]},
                         event="cancellation")
        return f"❌ Reservation #{res_id} has been cancelled."

    # ═════════════════════════════════════════════════════════════════════
    # NEW: webhook to n8n
    # ═════════════════════════════════════════════════════════════════════
    def _notify_n8n(self, data: dict, event: str) -> None:
        """Fire-and-forget webhook to n8n. Never crashes the chatbot."""
        self.last_notification = None
        # Read from .env; if it's not set, use the default local n8n address
        webhook_url = os.getenv("N8N_WEBHOOK_URL", "http://localhost:5678/webhook/restaurant")
        try:
            response = requests.post(
                webhook_url,
                json={**data, "event": event},
                timeout=5
            )
            # With a "Respond to Webhook" node, n8n sends the notification text back
            self.last_notification = response.text.strip()
            print(f"[n8n] {event} sent → HTTP {response.status_code}")
            print(f"[n8n] notification: {self.last_notification}")
        except Exception as e:
            print(f"[n8n] could not reach n8n ({e.__class__.__name__}) — chatbot continues")

    # ═════════════════════════════════════════════════════════════════════
    # Main entry point
    # ═════════════════════════════════════════════════════════════════════
    def answer(self, question: str) -> str:
        """Route question, run the right handler, and generate an answer."""
        category = self.classify_question(question)
        print(f"[router] '{question}' → {category}")

        if category == "reservation":
            return self._handle_reservation(question)
        elif category == "cancellation":
            return self._handle_cancellation(question)
        elif category == "menu":
            context, has_match = self._build_menu_context(question)
            if not has_match:
                return ("I could not find that item in the current menu. "
                        "Ask me to list available mains, starters, desserts, or drinks.")
        elif category == "hours":
            context = self._build_details_context()
        else:
            return ("I can help with menu items, prices, opening hours, "
                    "and table reservations or cancellations.")

        if not self.llm:
            return f"(Local fallback, no LLM available)\n{context}"

        chain = self.answer_prompt | self.llm | StrOutputParser()
        return chain.invoke({"question": question, "context": context})

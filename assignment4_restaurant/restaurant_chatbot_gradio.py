"""Gradio web UI for the SQLite + LangChain restaurant chatbot (with reservations + n8n)."""

from dotenv import load_dotenv
import gradio as gr

from restaurant_chatbot import RestaurantChatbot
from restaurant_db import initialize_database


def create_bot(db_path: str = "restaurant.sqlite") -> RestaurantChatbot:
    load_dotenv()                     # OPENAI_API_KEY (optional) + N8N_WEBHOOK_URL
    initialize_database(db_path)      # creates all tables, including reservations
    return RestaurantChatbot(db_path=db_path)


def build_demo(bot: RestaurantChatbot) -> gr.Blocks:
    def chat_handler(message: str, history: list[dict]) -> tuple[list[dict], str]:
        history = history or []
        user_text = (message or "").strip()
        if not user_text:
            return history, ""
        bot.last_notification = None
        answer = bot.answer(user_text)
        # Show the message n8n sent back (from the "Respond to Webhook" node)
        if bot.last_notification:
            answer += f"\n\n📨 n8n notification: {bot.last_notification}"
        updated_history = history + [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": answer},
        ]
        return updated_history, ""

    with gr.Blocks(title="Restaurant Chatbot") as demo:
        gr.Markdown("## 🍽️ Sunset Bistro Chatbot\n"
                    f"Ask about the menu and opening hours, or book / cancel a table. "
                    f"_(LLM: {bot.llm_name})_")
        try:
            chatbot = gr.Chatbot(label="Conversation", height=450, type="messages")  # Gradio 4–5
        except TypeError:
            chatbot = gr.Chatbot(label="Conversation", height=450)                   # Gradio 6+
        message_box = gr.Textbox(
            label="Your question",
            placeholder="e.g., I'd like a table for 2 on Friday at 7pm, my name is Sara",
        )
        with gr.Row():
            send_btn = gr.Button("Send", variant="primary")
            clear_btn = gr.Button("Clear")

        send_btn.click(chat_handler, inputs=[message_box, chatbot], outputs=[chatbot, message_box])
        message_box.submit(chat_handler, inputs=[message_box, chatbot], outputs=[chatbot, message_box])
        clear_btn.click(lambda: [], outputs=chatbot, queue=False)

        gr.Examples(
            examples=[
                "I'd like a table for 3 on Saturday June 20 at 8pm. My name is Alex.",
                "Please cancel reservation 1",
                "What vegetarian dishes do you have?",
                "What are your opening hours?",
            ],
            inputs=message_box,
        )
    return demo


def main() -> None:
    bot = create_bot()
    demo = build_demo(bot)
    demo.launch(inbrowser=True)


if __name__ == "__main__":
    main()

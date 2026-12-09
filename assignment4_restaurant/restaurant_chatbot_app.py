"""CLI entrypoint for the LangChain + SQLite restaurant chatbot."""

# load_dotenv() reads the .env file (OPENAI_API_KEY, N8N_WEBHOOK_URL) into the environment.
from dotenv import load_dotenv

from restaurant_chatbot import RestaurantChatbot
from restaurant_db import initialize_database


def main() -> None:
    load_dotenv()
    db_path = "restaurant.sqlite"
    initialize_database(db_path)          # creates all tables, including reservations
    bot = RestaurantChatbot(db_path=db_path)

    print(f"Restaurant chatbot is ready ({bot.llm_name}). Type 'exit' to quit.")
    print("Try: 'I'd like a table for 3 on Saturday June 20 at 8pm. My name is Alex.'")
    print("     'Please cancel reservation 1'\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Bot: Goodbye!")
            break
        reply = bot.answer(user_input)
        print(f"Bot: {reply}\n")


if __name__ == "__main__":
    main()

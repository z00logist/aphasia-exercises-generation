import os
import pandas as pd
import google.generativeai as genai
import random
import time
import csv
import re

GOOGLE_API_KEY = os.environ["GOOGLE_API_KEY"]
genai.configure(api_key=GOOGLE_API_KEY)

TARGET_STORY_COUNT = 1500
OUTPUT_CSV_FILE = "data/generated_stories_raw.csv"

CATEGORIES = [
    "Автотранспортные средства",
    "Дикие и домашние животные",
    "Дом и сад",
    "Игры",
    "Интернет и телекоммуникации",
    "Искусство и развлечения",
    "Компьютеры и электроника",
    "ИИ",
    "Красота и фитнес",
    "Путешествия",
    "Экологичность",
    "Хобби",
]

MAIN_CHARACTERS = [
    "Мужчина", "Женщина", "Мальчик", "Девочка",
    "Старик", "Старушка", "Сосед", "Друг", "Девушка", "Парень",
]

KEY_OBJECTS = [
    "Красный мяч", "Большая книга", "Старый ключ", "Деревянная коробка",
    "Тяжелый камень", "Важное письмо", "Старая фотография", "Желтый цветок",
    "Синяя чашка", "Зеленое яблоко", "Новая шляпа",
]

PROMPT_TEMPLATE = """
**Role:** You are an expert linguist and storyteller creating therapeutic reading exercises in Russian.
**Objective:** Generate 5 (five) short stories **in Russian** based on the numbered instructions below. Each story must strictly follow the specified style and complexity level.
---
**CRITICAL RULES:**
1.  **NO TITLES:** DO NOT add any titles or headers like "**Theme, Character, Object**" to the beginning of the stories. Start the story text directly.
2.  **Follow Complexity:** Strictly follow the specified style and complexity level for each story.
---
**Required Level of Complexity and Style:**
{complexity_description}
---
**Instructions for Generation:**
You must generate exactly 5 numbered stories. For each story, use ONLY the corresponding components listed below. Do NOT add any extra commentary, introductions, or Python code. Start directly with "1. [First story text]".
{instructions}
"""

COMPLEXITY_LEVELS = {
    "short": """
    **Style: Short text.**
    - **Length:** A very short story, 5-7 simple sentences.
    - **Grammar:** Use only simple sentences (subject-verb-object). Can be joined by "и". Use only the past tense. NO adverbs, participles, or gerunds.
    - **Plot:** Extremely simple. A character performs an action with an object, leading to a simple outcome.
    - **Dialogue:** No dialogue.
    """,
    "medium": """
    **Style: Medium text.**
    - **Length:** A coherent short story of 2-3 paragraphs.
    - **Grammar:** You can use simple adverbs (e.g., быстро, тихо, весело) and simple subordinate clauses (with "который", "чтобы", "когда").
    - **Plot:** Must have a beginning, a middle, and an end. The story should feel like a small narrative.
    - **Dialogue:** You can include 1-2 short lines of dialogue to make the story more lively.
    """,
    "long": """
    **Style: Long text (A Parable).**
    - **Length:** A full story or parable of several paragraphs. This is the longest and most detailed option.
    - **Grammar:** Complex sentence structures typical of literary language are allowed. Use descriptive language extensively.
    - **Plot:** A story with a deeper meaning, an explicit or implicit moral. Personification (animals or objects speaking and thinking) can be used.
    - **Dialogue:** Dialogue is encouraged and can be a crucial part of the plot.
    """,
}


def load_existing_combinations(filename):
    if not os.path.exists(filename):
        return set()
    try:
        df = pd.read_csv(filename)
        if df.empty:
            return set()
        return set(
            tuple(row)
            for row in df[["category", "main_character", "key_object"]].to_numpy()
        )
    except Exception:
        return set()


def append_to_csv(data_rows, filename):
    if not data_rows:
        return
    header_exists = os.path.exists(filename) and os.path.getsize(filename) > 0
    with open(filename, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        if not header_exists:
            writer.writerow([
                "category", "main_character", "key_object",
                "complexity_level", "generated_text",
            ])
        writer.writerows([
            [r["category"], r["main_character"], r["key_object"],
             r["level"], r["generated_text"]]
            for r in data_rows
        ])


def parse_and_clean_response(response_text, params_list):
    stories = re.split(r"\n?\d+\.\s*", response_text)
    results = []
    story_index = 0
    for text in stories:
        cleaned_text = text.strip()
        if not cleaned_text:
            continue
        cleaned_text = re.sub(r"\*\*.*?\*\*\s*", "", cleaned_text)
        if story_index < len(params_list):
            params = params_list[story_index]
            results.append({
                "category": params["theme"],
                "main_character": params["character"],
                "key_object": params["object"],
                "level": params["level"],
                "generated_text": cleaned_text,
            })
            story_index += 1
    return results


def main():
    model = genai.GenerativeModel("gemini-1.5-flash-latest")
    seen_combinations = load_existing_combinations(OUTPUT_CSV_FILE)
    max_possible_combos = len(CATEGORIES) * len(MAIN_CHARACTERS) * len(KEY_OBJECTS)

    while len(seen_combinations) < TARGET_STORY_COUNT:
        if len(seen_combinations) >= max_possible_combos:
            break

        chosen_level = random.choice(list(COMPLEXITY_LEVELS.keys()))

        batch_params = []
        temp_seen = set()
        attempts = 0
        while len(batch_params) < 5 and attempts < 500:
            cat = random.choice(CATEGORIES)
            char = random.choice(MAIN_CHARACTERS)
            obj = random.choice(KEY_OBJECTS)
            combo = (cat, char, obj)
            if combo not in seen_combinations and combo not in temp_seen:
                batch_params.append({
                    "theme": cat, "character": char,
                    "object": obj, "level": chosen_level,
                })
                temp_seen.add(combo)
            attempts += 1

        if not batch_params:
            break

        instructions_list = [
            f"{i+1}. Theme: {p['theme']}, Character: {p['character']}, Object: {p['object']}"
            for i, p in enumerate(batch_params)
        ]
        full_prompt = PROMPT_TEMPLATE.format(
            complexity_description=COMPLEXITY_LEVELS[chosen_level],
            instructions="\n".join(instructions_list),
        )

        try:
            safety_settings = [
                {"category": c, "threshold": "BLOCK_NONE"}
                for c in [
                    "HARM_CATEGORY_HARASSMENT",
                    "HARM_CATEGORY_HATE_SPEECH",
                    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    "HARM_CATEGORY_DANGEROUS_CONTENT",
                ]
            ]
            response = model.generate_content(full_prompt, safety_settings=safety_settings)
            generated_data = parse_and_clean_response(response.text, batch_params)
            if generated_data:
                append_to_csv(generated_data, OUTPUT_CSV_FILE)
                for row in generated_data:
                    seen_combinations.add((
                        row["category"], row["main_character"], row["key_object"]
                    ))
        except Exception as e:
            print(f"API error: {e}")
            time.sleep(15)
            continue

        time.sleep(5)


if __name__ == "__main__":
    main()

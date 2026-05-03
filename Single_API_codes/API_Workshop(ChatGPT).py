import os
import requests

# 1. Setup
# Ensure your Secret key in environment is named 'CHATGPT_API_KEY'
api_key = os.environ.get('CHATGPT_API_KEY')

if not api_key:
    print("Error: 'CHATGPT_API_KEY' not found in environment variables.")
    exit()

# 2. User Input
user_prompt = input("\nWhat do you want to ask ChatGPT? \n> ")

# 3. Prepare Request
url = "https://api.gptsapi.net/v1/chat/completions"

headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_key}"
}

payload = {
    "model": "gpt-4o-mini",   # 推荐便宜稳定模型
    "messages": [
        {"role": "user", "content": user_prompt}
    ],
    "temperature": 0.7,
    "max_tokens": 800
}

# 4. Send & Process
print("\nThinking...")

try:
    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()

    data = response.json()

    # 5. Extract Text
    try:
        answer = data["choices"][0]["message"]["content"]

        print("\n--- ChatGPT Response ---")
        print(answer)
        print("------------------------")

    except (KeyError, IndexError):
        print("\nError: Unexpected API response format.")

except requests.exceptions.RequestException as e:
    print(f"\nConnection Error: {e}")

    if 'response' in locals():
        print("Details:", response.text)
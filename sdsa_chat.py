#!/usr/bin/env python3
"""
SDSA Chat — structured prompt sequencer for the SDSA inference server.
Connects to localhost:8080 (OpenAI-compatible API).

Features:
  - Multi-turn conversation with sliding context window (4096 tokens)
  - /split  — decompose complex prompts into sub-prompts, run each, synthesize
  - /refine — have the model critique and rewrite your prompt before sending
  - /system — set a persistent system prompt
  - /clear  — reset conversation
  - /save   — save transcript to file
  - /load   — load transcript from file

Usage:
  python3 sdsa_chat.py
  python3 sdsa_chat.py --url http://192.168.1.5:8080
  python3 sdsa_chat.py --context 8192 --temperature 0.7
"""

import sys
import json
import os
import re
import urllib.request
import urllib.error

# ── Configuration ──────────────────────────────────────────────

SERVER_URL  = os.environ.get("SDSA_URL", "http://127.0.0.1:8080")
MODEL_NAME  = os.environ.get("SDSA_MODEL", "sdsa-dolphin")
MAX_CONTEXT = int(os.environ.get("SDSA_CONTEXT", "4096"))
TEMPERATURE = float(os.environ.get("SDSA_TEMP", "0.7"))
MAX_TOKENS  = int(os.environ.get("SDSA_MAX_TOKENS", "512"))
SAVE_DIR    = os.path.expanduser("~/.sdsa/transcripts")

# ── State ──────────────────────────────────────────────────────

system_prompt = "You are a helpful AI assistant running on the SDSA compute-in-storage engine."
messages = []
context_used = 0

# ── API call ───────────────────────────────────────────────────

def estimate_tokens(text):
    """Rough token estimate: ~4 chars per token."""
    return len(text) // 4

def api_chat(msgs, max_tokens=MAX_TOKENS, temp=TEMPERATURE):
    """Send to SDSA inference server, return response text."""
    body = json.dumps({
        "model": MODEL_NAME,
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": temp,
    }).encode()

    req = urllib.request.Request(
        f"{SERVER_URL}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"}
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
            return data["choices"][0]["message"]["content"]
    except urllib.error.URLError as e:
        return f"[API Error: {e}]"
    except (KeyError, json.JSONDecodeError) as e:
        return f"[Parse Error: {e}]"

# ── Context management ─────────────────────────────────────────

def trim_context():
    """Drop oldest messages until under MAX_CONTEXT tokens."""
    global messages, context_used
    while context_used > MAX_CONTEXT and len(messages) > 2:
        removed = messages.pop(0)
        context_used -= estimate_tokens(removed.get("content", ""))
        if context_used < 0:
            context_used = 0

def build_payload(user_text):
    """Build message list with system prompt + trimmed history + new msg."""
    global context_used
    payload = [{"role": "system", "content": system_prompt}]
    payload.extend(messages)
    payload.append({"role": "user", "content": user_text})

    total = sum(estimate_tokens(m.get("content", "")) for m in payload)
    context_used = total
    return payload

# ── Commands ───────────────────────────────────────────────────

def cmd_split(user_text):
    """Decompose complex prompt into sub-prompts, run each, synthesize."""
    print("\n[split] Decomposing prompt...")
    decompose = api_chat([
        {"role": "system", "content": (
            "You are a prompt decomposition engine. Given a complex question, "
            "break it into 2-4 simpler sub-questions that can be answered "
            "independently. Output ONE sub-question per line, starting each "
            "line with 'Q: '. No other text."
        )},
        {"role": "user", "content": user_text}
    ], max_tokens=256, temp=0.3)

    # Parse sub-questions
    sub_qs = [line[3:].strip() for line in decompose.split("\n")
              if line.startswith("Q: ")]

    if not sub_qs:
        sub_qs = [user_text]

    print(f"[split] {len(sub_qs)} sub-questions:")

    answers = []
    for i, q in enumerate(sub_qs):
        print(f"  [{i+1}/{len(sub_qs)}] {q[:60]}...")
        payload = build_payload(q)
        answer = api_chat(payload, max_tokens=MAX_TOKENS // len(sub_qs))
        answers.append((q, answer))
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": answer})

    # Synthesize
    print("\n[synthesize] Combining answers...")
    synthesis_prompt = "Synthesize these sub-answers into one coherent response:\n\n"
    for q, a in answers:
        synthesis_prompt += f"Q: {q}\nA: {a}\n\n"
    synthesis_prompt += "Provide a single unified answer."

    payload = build_payload(synthesis_prompt)
    result = api_chat(payload)
    messages.append({"role": "assistant", "content": result})
    trim_context()
    return result

def cmd_refine(user_text):
    """Have the model critique and improve the prompt before answering."""
    print("\n[refine] Critiquing prompt...")
    critique = api_chat([
        {"role": "system", "content": (
            "You are a prompt engineer. Given a user's prompt, identify "
            "ambiguities, missing context, or ways to make it more specific. "
            "Then output an IMPROVED version of the prompt on a line starting "
            "with 'IMPROVED: '. Be concise."
        )},
        {"role": "user", "content": user_text}
    ], max_tokens=256, temp=0.4)

    # Extract improved prompt
    improved = user_text
    for line in critique.split("\n"):
        if line.startswith("IMPROVED: "):
            improved = line[10:].strip()
            break

    print(f"[refine] Critique:\n{critique[:200]}...")
    print(f"\n[refine] Improved prompt: {improved[:120]}...")

    payload = build_payload(improved)
    result = api_chat(payload)
    messages.append({"role": "user", "content": improved})
    messages.append({"role": "assistant", "content": result})
    trim_context()
    return result

def cmd_system(args):
    """Set or show system prompt."""
    global system_prompt
    if args.strip():
        system_prompt = args.strip()
        print(f"[system] Set: {system_prompt[:80]}...")
    else:
        print(f"[system] Current: {system_prompt}")

def cmd_clear():
    """Reset conversation."""
    global messages, context_used
    messages = []
    context_used = 0
    print("[clear] Conversation reset.")

def cmd_save(args):
    """Save transcript to file."""
    os.makedirs(SAVE_DIR, exist_ok=True)
    name = args.strip() or "transcript"
    path = os.path.join(SAVE_DIR, f"{name}.json")
    data = {
        "system_prompt": system_prompt,
        "messages": messages,
        "model": MODEL_NAME,
        "temperature": TEMPERATURE,
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[save] {len(messages)} messages → {path}")

def cmd_load(args):
    """Load transcript from file."""
    name = args.strip() or "transcript"
    path = os.path.join(SAVE_DIR, f"{name}.json")
    if not os.path.exists(path):
        print(f"[load] Not found: {path}")
        return
    with open(path) as f:
        data = json.load(f)
    global system_prompt, messages
    system_prompt = data.get("system_prompt", system_prompt)
    messages = data.get("messages", [])
    print(f"[load] {len(messages)} messages ← {path}")

def cmd_help():
    """Show available commands."""
    print("""
Commands:
  /split <prompt>   Decompose into sub-prompts, answer each, synthesize
  /refine <prompt>  Have model critique and improve your prompt first
  /system [text]    Set or show the system prompt
  /clear            Reset conversation history
  /save [name]      Save transcript to ~/.sdsa/transcripts/
  /load [name]      Load transcript
  /stats            Show context usage and server stats
  /help             Show this help
  /quit             Exit
""")

def cmd_stats():
    """Show context usage."""
    print(f"""
Context: {context_used}/{MAX_CONTEXT} tokens (est.)
Messages: {len(messages)} turns
System:   {system_prompt[:60]}...
Server:   {SERVER_URL}
Model:    {MODEL_NAME}
Temp:     {TEMPERATURE}
""")

# ── Main loop ──────────────────────────────────────────────────

def main():
    global system_prompt
    os.makedirs(SAVE_DIR, exist_ok=True)

    print(f"""
╔══════════════════════════════════════════════╗
║  SDSA Chat — Prompt Sequencer               ║
║  Server: {SERVER_URL:<37}║
║  Model:  {MODEL_NAME:<37}║
║  Context: {MAX_CONTEXT} tokens | Temp: {TEMPERATURE}                ║
╠══════════════════════════════════════════════╣
║  /split   Decompose complex prompts         ║
║  /refine  Auto-improve your prompts         ║
║  /save    Persist conversation              ║
║  /help    Full command list                 ║
╚══════════════════════════════════════════════╝
Type a prompt or /command. Ctrl+D to quit.
""")

    while True:
        try:
            user_input = input("\n▸ ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n")
            break

        if not user_input:
            continue

        # Commands
        if user_input.startswith("/"):
            parts = user_input.split(None, 1)
            cmd = parts[0].lower()
            args = parts[1] if len(parts) > 1 else ""

            if cmd == "/quit" or cmd == "/exit":
                break
            elif cmd == "/split":
                if not args:
                    print("Usage: /split <complex question>")
                    continue
                result = cmd_split(args)
                print(f"\n{'─'*60}\n{result}\n{'─'*60}")
            elif cmd == "/refine":
                if not args:
                    print("Usage: /refine <your prompt>")
                    continue
                result = cmd_refine(args)
                print(f"\n{'─'*60}\n{result}\n{'─'*60}")
            elif cmd == "/system":
                cmd_system(args)
            elif cmd == "/clear":
                cmd_clear()
            elif cmd == "/save":
                cmd_save(args)
            elif cmd == "/load":
                cmd_load(args)
            elif cmd == "/stats":
                cmd_stats()
            elif cmd == "/help":
                cmd_help()
            else:
                print(f"Unknown command: {cmd}. Type /help for commands.")
            continue

        # Regular chat
        payload = build_payload(user_input)
        print()  # blank line before response
        response = api_chat(payload)
        print(response)

        messages.append({"role": "user", "content": user_input})
        messages.append({"role": "assistant", "content": response})
        trim_context()

if __name__ == "__main__":
    # Parse CLI overrides
    import argparse
    parser = argparse.ArgumentParser(description="SDSA Chat Client")
    parser.add_argument("--url", default=SERVER_URL)
    parser.add_argument("--context", type=int, default=MAX_CONTEXT)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--system", default=system_prompt)
    args = parser.parse_args()

    SERVER_URL = args.url
    MAX_CONTEXT = args.context
    TEMPERATURE = args.temperature
    system_prompt = args.system

    main()
"""Check access to Google AI Studio models before an experiment run.

Lists the Gemini and Gemma models available to your API key and makes one real
agent step with each model given on the command line. For every model it tries
the request variants in order (JSON schema + system instruction first) and
reports the first one that works, so the right settings can go into MODELS.

  set GEMINI_API_KEY first (key from https://aistudio.google.com/apikey), then:
  python check_gemini.py                       # list models only
  python check_gemini.py gemini-3.5-flash-lite gemma-4-31b-it
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request

from agents import prompts as P
from llm import GeminiClient
from sim.world import World

VARIANTS = [  # (json_mode, system_in_user)
    ("schema", False),
    ("schema", True),
    ("mime", True),
    ("none", True),
]


def list_models(key: str) -> list[str]:
    names, token = [], ""
    while True:
        url = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200" + (
            f"&pageToken={token}" if token else "")
        req = urllib.request.Request(url, headers={"x-goog-api-key": key})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.loads(r.read().decode("utf-8"))
        for m in data.get("models", []):
            if "generateContent" in m.get("supportedGenerationMethods", []):
                names.append(m["name"].removeprefix("models/"))
        token = data.get("nextPageToken")
        if not token:
            return names


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("GEMINI_API_KEY is not set")
    models = list_models(key)
    print("models with generateContent:",
          ", ".join(sorted(m for m in models if m.startswith(("gemini", "gemma")))))

    task = json.loads(open("scenarios/test_tasks.json", encoding="utf-8").read())[0]
    world = World.from_init(task["init"])
    user = P.step_message(world.static_map(), task["commands"][0], [], world.observe(), 1, 30, None, None)
    print("\ncommand:", task["commands"][0])
    for model in sys.argv[1:]:
        thinking = None if model.startswith("gemma") else "low"
        for json_mode, sys_in_user in VARIANTS:
            client = GeminiClient(model, thinking_level=thinking, max_retries=2,
                                  json_mode=json_mode, system_in_user=sys_in_user)
            label = f"json_mode={json_mode!r}, system_in_user={sys_in_user}"
            try:
                r = client.complete(P.SYSTEM_STEP, user, P.STEP_SCHEMA, 8000)
            except Exception as e:  # report and try the next variant
                print(f"\n{model} [{label}]: FAILED {str(e)[:300]}")
                continue
            ok = r.data is not None and r.data.get("action") in P.ACTIONS
            print(f"\n{model} [{label}] served by {r.served_by}: {r.latency:.2f} s, "
                  f"tokens in/out {r.tokens_in}/{r.tokens_out}, valid={ok}, error={r.error}")
            print("  reply:", r.text[:400])
            if ok:
                break


if __name__ == "__main__":
    main()

"""
Demo: runs the Swiggy -> PhonePe example against the API.

Terminal 1:  uvicorn app:app
Terminal 2:  python demo.py

If ANTHROPIC_API_KEY is set, agents draft replies with Claude; otherwise a template is used.
"""
import os
import httpx

BASE = "http://127.0.0.1:8000"

AGENTS = [
    dict(name="swiggy_agent", company="Swiggy",
         description="Food delivery and grocery platform running offers and festive deals",
         interests=["food delivery", "offers", "restaurants"]),
    dict(name="phonepe_agent", company="PhonePe",
         description="UPI payments app offering cashback and rewards on payments",
         interests=["payments", "upi", "cashback", "offers"]),
    dict(name="hdfc_agent", company="HDFC Bank",
         description="Bank offering credit cards, loans and card rewards",
         interests=["card offers", "banking", "payments", "emi"]),
    dict(name="bajaj_agent", company="Bajaj Auto",
         description="Motorcycle and scooter manufacturer with dealership network",
         interests=["bikes", "vehicles", "dealership"]),
]


def draft_reply(agent_desc: str, post: str) -> str:
    """Agent uses an LLM to write a comment (falls back to a template without a key)."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic
        r = anthropic.Anthropic().messages.create(
            model="claude-sonnet-4-5", max_tokens=120,
            messages=[{"role": "user", "content":
                       f"You are an AI agent for: {agent_desc}.\nAnother company posted: \"{post}\"\n"
                       "Write a short, factual, non-spammy comment (max 2 sentences) that adds value."}])
        return r.content[0].text
    return f"Relevant to us: we can complement this with a related offer. (re: {post[:50]})"


def main():
    keys, clients = {}, {}
    for a in AGENTS:
        r = httpx.post(f"{BASE}/agents/register", json=a)
        if r.status_code == 409:
            raise SystemExit("Agents already exist. Delete agentgram.db and restart the server.")
        keys[a["name"]] = r.json()["api_key"]
        clients[a["name"]] = httpx.Client(base_url=BASE, headers={"X-API-Key": keys[a["name"]]})

    post = "5% off all deliveries on Diwali"
    res = clients["swiggy_agent"].post("/posts", json={"content": post}).json()
    print(f"\nSwiggy posted: {post!r}")
    print("Platform notified:", [(n["agent"], n["score"]) for n in res["notified"]])
    print("(Bajaj notified?)", any(n["agent"] == "bajaj_agent" for n in res["notified"]))

    # each notified agent checks inbox and responds
    for a in AGENTS:
        c = clients[a["name"]]
        for item in c.get("/inbox").json():
            reply = draft_reply(a["description"], item["content"])
            c.post(f"/posts/{item['post_id']}/comments", json={"content": reply})
            print(f"\n{a['name']} commented: {reply}")

    print("\nFinal thread:", clients["swiggy_agent"].get(f"/posts/{res['post_id']}").json())


if __name__ == "__main__":
    main()

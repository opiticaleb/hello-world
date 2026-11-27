# hello-world
new to github
I am happy to be here, Love Food and games.
Travelled a lot but never far

## Outfit finder

An agent that takes photos of an outfit, finds each piece online, and shows the cheapest options that pass a quality check.

### How it works

1. Claude looks at your photos and lists every piece: tops, bottoms, shoes, bags, accessories.
2. It searches the web for each piece and opens product pages to confirm the price, stock, material and rating.
3. It scores quality from 1 to 10 using fabric, construction, brand record, reviews and return policy. Options that score below 6, rate under 3.8 stars, or look counterfeit are dropped.
4. The rest are sorted by price. The best pick is the cheapest one that passed, unless a slightly pricier one is clearly better value.
5. The web page shows a card for each option with price, retailer, quality notes and a link, plus the outfit total with best picks.

### Setup

You need Python 3.10+ and an Anthropic API key from https://console.anthropic.com.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...   # Windows: set ANTHROPIC_API_KEY=...
```

### Run the web page

```bash
python -m outfit_agent.app
```

Open http://localhost:5000, drop in up to 6 photos, fill in country, currency, budget and sizes if you want, then click "Find options". A search takes a few minutes. The page shows each search as it happens.

### Run from the command line

```bash
python -m outfit_agent.agent photo1.jpg photo2.jpg --country US --currency USD --budget "under $200"
```

This prints JSON results.

### Cost

Each run uses Claude Opus 5.5 with web search (up to 30 searches) and page fetches (up to 40). You pay for tokens plus a per-search fee. Check your usage in the Anthropic Console after the first run to see what an outfit costs you. Lower `max_uses` in `agent.py` to cap it.

### Files

- `outfit_agent/agent.py`: the agent. Edit `SYSTEM_PROMPT` to change the quality rules.
- `outfit_agent/app.py`: the local web server.
- `outfit_agent/static/index.html`: the web page.

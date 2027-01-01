---
title: Newsletter RAG Bot
emoji: 📚
colorFrom: purple
colorTo: blue
sdk: docker
pinned: false
---

# Newsletter RAG Bot: ask your newsletters a question (my first version)

Ask questions across newsletters you subscribe to, and see which articles the answer came from.

> **This is the May 2026 prototype, kept so you can see where I started.** What I learned here went into [Ask My Notes](https://github.com/Karthikram398/ask-my-notes), which runs on your own computer and checks its answers. Start there if you want to build something.

I subscribe to several product and AI newsletters. I'd remember reading something about pricing and couldn't find which issue. So I built a chat app that searches about 1,200 articles and podcast transcripts and answers with its sources. Finding the right passage turned out to be the easier half. I'd skipped checking whether the answer was true to it.

## Why I built it

Grok can search my bookmarks on X. I wanted the same for newsletters. I looked at custom GPTs, Gemini Gems and NotebookLM first, and none of them fit a library this size at the time.

## How it works

1. **Sort the question.** A simple question gets one search. A comparison gets one search for each side.
2. **Search two ways.** One search matches exact words and the other matches meaning. They miss different things, so I merge the results.
3. **Re-rank.** A second model reads the top results beside the question and keeps the best eight.
4. **Answer.** DeepSeek writes the answer from those passages and shows source cards.

## What went wrong, and what I did next

| What I found | What I changed in the next version |
| --- | --- |
| It answered questions my newsletters never covered | It refuses before calling the model |
| It showed sources, but nothing checked that they backed up the answer | Every quote and number is checked in code |
| I had no test questions, so "better" was a feeling | Test questions come first |
| Every question went to a cloud model | The model runs on my Mac |

## Run it yourself

You need Python 3.11 or newer, a [DeepSeek API key](https://platform.deepseek.com/), and articles you're allowed to keep a copy of, saved as Markdown.

```sh
git clone https://github.com/Karthikram398/newsletter-rag-bot.git
cd newsletter-rag-bot
pip install -r requirements.txt
cp .env.example .env        # add your key
```

Put your articles in folders, and list those folders under `SOURCE_MAP` in `ingest.py`. Then:

```sh
python ingest.py            # read and index the articles
streamlit run app.py        # open http://localhost:8501
```

There are no articles in this repo. They belong to the people who wrote them. If you host your own copy, keep the app **and** its data private, because the index contains the full article text.

## What I used

| Part | Choice |
| --- | --- |
| App | Streamlit |
| Word search | BM25 |
| Meaning search | bge-small embeddings, in ChromaDB or FAISS |
| Re-ranking | ms-marco MiniLM |
| Answers | DeepSeek |

<details>
<summary><b>Security settings</b></summary>

- The upload scripts refuse to send data to a dataset that isn't private. They can't change a dataset that is already public, so check yours on Hugging Face.
- Saved chat history is off by default. Turn on `RAG_ENABLE_SESSION_HISTORY` only when you're the only person who can open the app, because it has no sign-in.
- The app loads index files that could run code if someone tampered with them. Only use ones you built.
- Run the security tests with `python -m unittest discover -s tests -v`.

</details>

Thanks to [Lenny Rachitsky](https://www.lennysnewsletter.com/), [Nate](https://natesnewsletter.substack.com/) and [Aakash Gupta](https://www.news.aakashg.com/), whose writing I wanted to search in the first place.

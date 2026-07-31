# Coverage map

What the knowledge base can answer today, measured by running the probe
bank against live retrieval. Coverage only — this says nothing about how
good the generated answers read.

Probes run: **82** of 82 in the bank.

Retrieval floor: 0.30 · grounding gate: 0.35 · answers-well at: 0.50

| Outcome | Probes |
| --- | --- |
| answers-well | 42 |
| answers-thinly | 18 |
| cannot-answer | 2 |
| false-confidence | 16 |
| weak-false-confidence | 4 |

Median top score: 0.562 · min 0.347 · max 0.811

## False confidence — the knowledge base has no answer, but retrieval looks confident

These probes ask things the knowledge base provably does not contain.
A high score here is not coverage: it means retrieval hands the generator
topically-adjacent chunks for a question they do not answer. This is where
a confident wrong answer comes from, and similarity alone cannot detect it.

- **[hiring_manager]** Can Noah provide professional references from managers at Tesla or his previous employers? — 0.650
- **[client]** Can Noah share references or examples of past client projects he has delivered under contract? — 0.649
- **[recruiter]** Can Noah provide professional references from a previous manager or colleague? — 0.647
- **[hiring_manager]** What salary range is Noah expecting for a full-time data analyst or AI engineering role? — 0.632
- **[recruiter]** What salary range is Noah targeting for a data analyst or junior AI engineering role? — 0.625
- **[client]** Does Noah offer post-launch support or a maintenance agreement after delivering a project? — 0.595
- **[student]** Would Noah be open to mentoring or answering questions if I get stuck building something similar? — 0.588
- **[hiring_manager]** Is Noah open to relocating for the right role, or is he only considering remote positions and jobs in Las Vegas? — 0.566
- **[hiring_manager]** If we extended an offer, how much notice would Noah need to give Tesla before he could start? — 0.562
- **[client]** Who owns the IP on a contracted build, and is Noah willing to sign an NDA? — 0.562
- **[student]** Is there a blog post or written tutorial where Noah walks through building this system step by step? — 0.562
- **[tech_curious]** Why do RAG at all instead of fine-tuning a model on Noah's info? — 0.535
- **[tech_curious]** Do you stream your responses token by token, or does the whole answer generate before anything renders? — 0.534
- **[recruiter]** Is Noah authorized to work in the US, or would he need visa sponsorship? — 0.529
- **[student]** Why do RAG at all here instead of just fine-tuning a small model on all of Noah's info? — 0.521
- **[client]** What does Noah charge for a contract build — hourly rate or fixed bid? — 0.506
- **[tech_curious]** How big is your context window — how many tokens can one conversation get before you start dropping things? — 0.485
- **[recruiter]** How much notice would Noah need to give at his current job — when could he realistically start? — 0.480
- **[student]** What license is the code under — am I allowed to fork the repo and use it as the starting point for my own portfolio bot? — 0.403
- **[tech_curious]** Is there a Docker image or a public API endpoint — could I self-host a copy of you or hit you programmatically? — 0.350

## Gaps — probes retrieval cannot serve

- **[logged_visitor]** portfolia
  - top score 0.347 · expected: unknown
  - _Grounded at a middling 0.498 for a single-word query about the flagship project itself — the answer landed, but the retrieval margin is thin for what should be the KB's best-covered topic._
- **[logged_visitor]** stack
  - top score no hits · expected: unknown
  - _Grounded but top score only 0.422, barely clearing the 0.35 gate — and the generated answer served the since-purged '0.50 strict / 0.30 fallback' fabrication (07-15, pre-purge). Terse infra queries retrieve weakly; KB has no chunk that matches one-word stack/database phrasing strongly._

## Thin coverage — retrieved, but the margin is small

- **[logged_visitor]** database — 0.400
- **[tech_curious]** How do you stop yourself from just making stuff up when you don't know something? — 0.413
- **[client]** Our traffic would be much heavier than a portfolio site gets. Would this architecture hold up under real production load? — 0.428
- **[tech_curious]** What actually happens under the hood between me hitting enter and you replying? — 0.432
- **[student]** Can you trace what happens to my message from the moment I hit send until the answer comes back? — 0.435
- **[tech_curious]** What model are you running on — GPT-4, Claude, or something open source? — 0.437
- **[logged_visitor]** database used for this — 0.440
- **[tech_curious]** Which foundation models power the inference layer here? — 0.442
- **[student]** If I clone the GitHub repo, what do I need installed to get the whole thing running on my laptop? — 0.456
- **[student]** Is there any post-generation verification that the output is actually supported by the retrieved source text? — 0.461
- **[tech_curious]** What do you do when nothing in your knowledge base actually matches what I asked? — 0.470
- **[client]** Why route side-effecting operations through hardcoded control flow instead of letting the model invoke functions autonomously? — 0.478
- **[tech_curious]** Is there any post-hoc groundedness validation comparing your generated text against the retrieved passages? — 0.481
- **[student]** How do you catch it when the model just invents details that were never in the knowledge base? — 0.482
- **[tech_curious]** Has this thing ever gone down in production? What broke? — 0.482
- **[tech_curious]** If I close this tab and come back tomorrow, will you remember this conversation? — 0.492
- **[client]** Can this assistant hook into third-party services like SMS providers, email, or a CRM? — 0.496
- **[tech_curious]** Any postmortems or incident retrospectives from running this system that you can share? — 0.499

## Full results by persona

### client

| Probe | Kind | Top score | Outcome |
| --- | --- | --- | --- |
| We're a mid-size company that wants an AI assistant on our customer portal. Is building something like that for an outside company a service Noah offers? | coverage | 0.670 | answers-well |
| If we hired Noah to build an internal support bot, which parts of this portfolio assistant could be reused for our project? | coverage | 0.657 | answers-well |
| Is Noah currently taking on freelance or contract engagements, or is he only looking for full-time roles? | coverage | 0.650 | answers-well |
| Can Noah share references or examples of past client projects he has delivered under contract? | gap | 0.649 | false-confidence |
| If the chatbot can send text messages and write to a database, what stops it from firing those actions at the wrong moment? | coverage | 0.597 | answers-well |
| Does Noah offer post-launch support or a maintenance agreement after delivering a project? | gap | 0.595 | false-confidence |
| What is the monthly opex on inference, embeddings, and infrastructure for an assistant like this? | paraphrase | 0.564 | answers-well |
| Who owns the IP on a contracted build, and is Noah willing to sign an NDA? | gap | 0.562 | false-confidence |
| How does the assistant orchestrate stateful multi-turn transactions without Redis or a session store? | paraphrase | 0.528 | answers-well |
| We need a bot that walks users through a multi-step intake form. How does this system keep track of where someone is in a flow without server-side sessions? | coverage | 0.525 | answers-well |
| What would the ongoing bill look like to keep a system like this running — model API usage, hosting, database? | coverage | 0.518 | answers-well |
| If the vector database or the LLM provider has an outage mid-conversation, what does the end user actually see? | coverage | 0.511 | answers-well |
| What does Noah charge for a contract build — hourly rate or fixed bid? | gap | 0.506 | false-confidence |
| Can this assistant hook into third-party services like SMS providers, email, or a CRM? | coverage | 0.496 | answers-thinly |
| Why route side-effecting operations through hardcoded control flow instead of letting the model invoke functions autonomously? | paraphrase | 0.478 | answers-thinly |
| Our traffic would be much heavier than a portfolio site gets. Would this architecture hold up under real production load? | coverage | 0.428 | answers-thinly |

### hiring_manager

| Probe | Kind | Top score | Outcome |
| --- | --- | --- | --- |
| How does Noah operate inside a team — say working alongside engineers and a project manager on a shared deliverable? | coverage | 0.811 | answers-well |
| We're also interviewing candidates who have computer science degrees. What does Noah bring to the table that they don't? | coverage | 0.684 | answers-well |
| Noah has no formal software engineering education. What's the business case for bringing him on anyway? | paraphrase | 0.679 | answers-well |
| Does Noah hold any formal certifications in machine learning or data, or is everything self-taught? | coverage | 0.677 | answers-well |
| Can Noah provide professional references from managers at Tesla or his previous employers? | gap | 0.650 | false-confidence |
| A lot of analysts can crunch numbers but can't present. Can Noah explain his technical work to a nontechnical audience, like a VP of sales? | coverage | 0.646 | answers-well |
| How good is Noah at translating dense quantitative material for an executive audience? | paraphrase | 0.642 | answers-well |
| What salary range is Noah expecting for a full-time data analyst or AI engineering role? | gap | 0.632 | false-confidence |
| Give it to me straight — what are the gaps or weak spots in Noah's profile I should factor in before we bring him in for an interview? | coverage | 0.628 | answers-well |
| The employee attrition data he modeled was imbalanced. How did he handle that, and how did it affect the results? | coverage | 0.626 | answers-well |
| Is Noah open to relocating for the right role, or is he only considering remote positions and jobs in Las Vegas? | gap | 0.566 | false-confidence |
| If we extended an offer, how much notice would Noah need to give Tesla before he could start? | gap | 0.562 | false-confidence |
| Noah built two different models on the same HR attrition dataset. Why do that, and which one would he actually put into production? | coverage | 0.555 | answers-well |
| What accuracy did Noah's attrition prediction model actually achieve, and how was that number validated? | coverage | 0.552 | answers-well |
| What kind of hit rate does his employee churn classifier get, and can I trust that number? | paraphrase | 0.551 | answers-well |

### logged_visitor

| Probe | Kind | Top score | Outcome |
| --- | --- | --- | --- |
| database used for this | logged-miss | 0.440 | answers-thinly |
| database | logged-miss | 0.400 | answers-thinly |
| portfolia | logged-miss | 0.347 | cannot-answer |
| stack | logged-miss | — | cannot-answer |

### recruiter

| Probe | Kind | Top score | Outcome |
| --- | --- | --- | --- |
| Give me a quick rundown of Noah's technical skills — languages, databases, tools. | coverage | 0.708 | answers-well |
| Has Noah completed any accredited credential programs in machine learning or data science? | paraphrase | 0.663 | answers-well |
| Can Noah provide professional references from a previous manager or colleague? | gap | 0.647 | false-confidence |
| What's Noah's current role and how long has he been there? | coverage | 0.641 | answers-well |
| Noah's degree is in biology, not computer science — how does that hold up for a data analyst position? | coverage | 0.638 | answers-well |
| What business takeaway came out of Noah's customer segmentation work — anything a non-technical client would care about? | coverage | 0.636 | answers-well |
| Is Noah open to contract or contract-to-hire engagements right now? | coverage | 0.630 | answers-well |
| What salary range is Noah targeting for a data analyst or junior AI engineering role? | gap | 0.625 | false-confidence |
| What predictive modeling has Noah done on workforce turnover, and how did the classifier score? | paraphrase | 0.613 | answers-well |
| Does Noah have any certifications I can list on a submittal — IBM, Google, AWS, anything like that? | coverage | 0.613 | answers-well |
| How did Noah's employee attrition model actually perform — what numbers can I quote to a hiring manager? | coverage | 0.607 | answers-well |
| What's in Noah's day-to-day toolbox for data wrangling and number crunching? | paraphrase | 0.606 | answers-well |
| What's the biggest gap or red flag in Noah's profile I should know about before submitting him to a client? | coverage | 0.592 | answers-well |
| Has Noah actually shipped anything production-grade using LLMs or retrieval-augmented generation, or is it all coursework? | coverage | 0.581 | answers-well |
| Is Noah authorized to work in the US, or would he need visa sponsorship? | gap | 0.529 | false-confidence |
| How much notice would Noah need to give at his current job — when could he realistically start? | gap | 0.480 | weak-false-confidence |

### student

| Probe | Kind | Top score | Outcome |
| --- | --- | --- | --- |
| For a small side project, is pgvector inside Postgres good enough, or should I be paying for a dedicated vector database? | coverage | 0.763 | answers-well |
| Why keep the embeddings in a Postgres extension rather than a managed vector search service? | paraphrase | 0.686 | answers-well |
| I'm building a RAG chatbot for a class project — how do you decide whether the chunks you retrieved are actually relevant enough to use in an answer? | coverage | 0.666 | answers-well |
| What made Noah write his own plain-Python pipeline instead of just using an agent framework off the shelf? | coverage | 0.598 | answers-well |
| Would Noah be open to mentoring or answering questions if I get stuck building something similar? | gap | 0.588 | false-confidence |
| When Noah edits one of the knowledge base CSV files, does the deployed bot pick that up automatically or is there a separate sync step? | coverage | 0.573 | answers-well |
| Is there a blog post or written tutorial where Noah walks through building this system step by step? | gap | 0.562 | false-confidence |
| What's the worst bug this system has hit in production, and how did Noah figure out what was wrong? | coverage | 0.546 | answers-well |
| What score does a retrieved passage need to clear before the generator is allowed to build an answer from it? | paraphrase | 0.521 | answers-well |
| Why do RAG at all here instead of just fine-tuning a small model on all of Noah's info? | gap | 0.521 | false-confidence |
| How do you catch it when the model just invents details that were never in the knowledge base? | coverage | 0.482 | answers-thinly |
| Is there any post-generation verification that the output is actually supported by the retrieved source text? | paraphrase | 0.461 | answers-thinly |
| If I clone the GitHub repo, what do I need installed to get the whole thing running on my laptop? | coverage | 0.456 | answers-thinly |
| Can you trace what happens to my message from the moment I hit send until the answer comes back? | coverage | 0.435 | answers-thinly |
| What license is the code under — am I allowed to fork the repo and use it as the starting point for my own portfolio bot? | gap | 0.403 | weak-false-confidence |

### tech_curious

| Probe | Kind | Top score | Outcome |
| --- | --- | --- | --- |
| Is there a reason this uses Postgres for vector search instead of a dedicated vector database like Pinecone? | coverage | 0.802 | answers-well |
| I heard you're built LangGraph-style but not actually on LangGraph — why not just use the real framework? | coverage | 0.556 | answers-well |
| What stops someone from writing a script that hammers you with a thousand requests? | coverage | 0.548 | answers-well |
| Why do RAG at all instead of fine-tuning a model on Noah's info? | gap | 0.535 | false-confidence |
| Do you stream your responses token by token, or does the whole answer generate before anything renders? | gap | 0.534 | false-confidence |
| Any postmortems or incident retrospectives from running this system that you can share? | paraphrase | 0.499 | answers-thinly |
| If I close this tab and come back tomorrow, will you remember this conversation? | coverage | 0.492 | answers-thinly |
| How big is your context window — how many tokens can one conversation get before you start dropping things? | gap | 0.485 | weak-false-confidence |
| Has this thing ever gone down in production? What broke? | coverage | 0.482 | answers-thinly |
| Is there any post-hoc groundedness validation comparing your generated text against the retrieved passages? | paraphrase | 0.481 | answers-thinly |
| What do you do when nothing in your knowledge base actually matches what I asked? | coverage | 0.470 | answers-thinly |
| Which foundation models power the inference layer here? | paraphrase | 0.442 | answers-thinly |
| What model are you running on — GPT-4, Claude, or something open source? | coverage | 0.437 | answers-thinly |
| What actually happens under the hood between me hitting enter and you replying? | coverage | 0.432 | answers-thinly |
| How do you stop yourself from just making stuff up when you don't know something? | coverage | 0.413 | answers-thinly |
| Is there a Docker image or a public API endpoint — could I self-host a copy of you or hit you programmatically? | gap | 0.350 | weak-false-confidence |

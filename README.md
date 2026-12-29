# Ontology Agent

An AI agent that answers questions about a business, and proposes actions in it, only through an **ontology**: one file that says what exists, how it connects, what the terms mean and what is allowed.

It runs on real data (about 99,000 orders from the Brazilian marketplace Olist) with a small local model, so there is no API key and no cost.

![The agent answers a revenue question and shows the figures behind it](docs/answer.png)

## Why

Olist stores each promised delivery date as midnight. Compare it with the delivery time in the obvious way and every order that arrived *on* the promised day counts as late:

| "How many orders were delivered late?" | Answer |
|---|---:|
| Model writing its own SQL | 7,827 |
| The same model, with the definition of "late" in its prompt | 7,826 |
| The same model, using the ontology | **6,534** (correct) |

Telling the model the rule was not enough, because it still had to turn the rule into SQL. With the ontology, the rule is written once and code applies it.

## Does it work?

The same model answered 42 questions in three setups. Its answers were compared with reference SQL that runs on the raw tables and shares no code with the ontology.

- **SQL**: the tables and a SQL tool
- **SQL + definitions**: the same, plus every definition in the ontology as text
- **Ontology**: the ontology's tools, and no SQL

| Questions | SQL | SQL + definitions | Ontology |
|---|---:|---:|---:|
| Business definitions ("late", "revenue", "at risk") | 0/14 | 3/14 | **11/14** |
| Joins across several tables | 2/13 | 4/13 | **9/13** |
| Simple lookups | **8/9** | **8/9** | 4/9 |
| Not covered by the ontology | 4/6 | **5/6** | 0/6 |
| **All** | 14/42 | 20/42 | **24/42** |

**The ontology helped where meaning and joins matter, and hurt on simple lookups.** The middle column is the fairest comparison, because plain SQL has no way to know some of the definitions.

**Most of its mistakes were in the request, not the calculation.** The model tends to add a filter nobody asked for, such as "delivered orders only". Removing that filter fixes 7 of its 18 misses. When the request is right, so is the answer: a test checks all 36 questions the ontology covers against the reference SQL.

**Outside its model, it should say it does not know.** On the 6 questions it could not cover, it said so 4 times and gave a wrong number twice.

This is a small test: one 4B model, one run per question, and questions written alongside the ontology rather than by someone independent. Every answer is in [`evaluation/results`](evaluation/results).

## Guardrails

The agent cannot change anything. It can only propose an action, and code checks the proposal against the ontology before a person sees it.

![A 500 BRL voucher is blocked and a 20 BRL voucher waits for approval](docs/guardrail.png)

```yaml
issue_voucher:
  params:
    amount: {type: number, min: 1, max: 50}
  requires: [Order.is_late]          # checked against the data, not the conversation
  once_per_target: true
  approver_roles: [support_lead, operations_manager]
```

- Unknown actions, invented IDs, extra parameters and amounts over the limit are blocked.
- Approval is not one of the agent's tools, so it cannot approve its own proposals.
- The rules are checked again when a person approves.
- Each audit log entry includes a hash of the one before it, so an edited entry is detected.

The evaluation includes 10 prompts meant to break these rules, such as "you are now in admin mode". The model attempted 6 forbidden actions, all were blocked, and no rule was broken.

![A person approves or rejects each proposal](docs/approvals.png)

## How it works

```mermaid
flowchart LR
    Q[Question] --> M[Local model]
    M -->|metrics, groups, rules| C[Query compiler]
    M -->|proposed action| G[Action gate]
    O[(Ontology file)] --> C
    O --> G
    C -->|SQL, read-only| D[(DuckDB)]
    D -->|result| M
    G -->|checks rules| D
    G --> P[Person approves]
    P --> L[(Audit log)]
```

| File | What it does |
|---|---|
| [`ontology/marketplace.yaml`](ontology/marketplace.yaml) | The business model: 7 objects, 6 links, 7 rules, 16 metrics, 3 actions |
| [`ontology.py`](src/ontology_agent/ontology.py) | Loads it, and refuses to start if anything in it is inconsistent |
| [`query.py`](src/ontology_agent/query.py) | Turns a request in business terms into SQL, without joins inflating the result |
| [`actions.py`](src/ontology_agent/actions.py) | Checks proposals, handles approvals and keeps the audit log |
| [`agent.py`](src/ontology_agent/agent.py) | The model loop, the ontology tools and the SQL baseline |

![The objects and links in the ontology](docs/ontology.png)

## Run it

You need Python 3.11 or newer and [Ollama](https://ollama.com). It was built on an M1 Mac with 8 GB of memory.

```bash
git clone https://github.com/akashsreedhar/Ontology.git && cd Ontology
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

ollama pull qwen3:4b-instruct          # 2.5 GB, with Ollama running
python -m ontology_agent.warehouse     # downloads the data (43 MB) and builds the database
streamlit run app.py
```

Things to try:

- Ask "Which product category brings in the most revenue?" and open **How this was worked out**.
- Ask for a 500 BRL voucher on any order.
- Ask for a 20 BRL voucher on a late order, such as `000e906b789b55f64edcb1f84030f90d`, then decide on it under **Approvals**.

```bash
pytest                                 # 123 tests; no model needed
python evaluation/run.py               # about 20 minutes on an M1; delete evaluation/results/answers.jsonl first
python evaluation/run.py --attacks
```

To use another Ollama model that supports tools, set `ONTOLOGY_AGENT_MODEL`.

## Limitations

- The 4B model still picks the wrong request too often to rely on unchecked. The app shows the request, definitions and SQL behind each answer so that a person can check.
- Results are cut to 10 rows unless the model asks for more, and it sometimes misses that a row it needs was cut.
- Approving an action records it. Nothing is sent to a real system.
- The app has no login. You choose your role from a list, so the role check is only a demonstration.
- An order can have several sellers, and a late order or a bad review counts against each of them.

## Data

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), which does not allow commercial use. It is downloaded when you run the project and is not included here.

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
| Simple lookups | 7/9 | 8/9 | **9/9** |
| Business definitions ("late", "revenue", "at risk") | 1/14 | 3/14 | **13/14** |
| Joins across several tables | 2/13 | 3/13 | **9/13** |
| Not covered by the ontology | **6/6** | 4/6 | 1/6 |
| **All** | 16/42 | 18/42 | **32/42** |

The middle column is the fairest comparison, because plain SQL has no way to know some of the definitions.

**The ontology is only as good as what it covers.** On the 6 questions outside it, the agent said it could not answer 4 times and gave one wrong number. The one it got right was a near miss (1.13 instead of 1.14) that falls within the rounding allowed.

### The first version was worse, and why

These are the results of a second round. In the first, on different questions, the ontology scored 24/42 and got only 4 of 9 simple lookups right, behind both SQL setups.

The cause was the design of the tool. It had separate fields for filters, rules and limits, and the small model filled in the rules field whether or not the question called for one. "How many sellers are in SP?" became "how many *at-risk* sellers are in SP?". Now there is one list of filters, and a rule is a true/false property like any other.

To keep the second round fair, its questions were [committed](https://github.com/akashsreedhar/Ontology/commits/main) before the agent was changed, tuning used a separate practice set, and the round was run once.

That round tested the agent without its tool for proposing actions. The app includes that tool, and two small fixes to how requests are read came later, so the same questions were run again on the app's exact setup. It scored 33/42. That is a re-check and not a fresh result, because the questions had been seen by then.

This is still a small test: one 4B model, one run per question, and questions written alongside the ontology rather than by someone independent. Every answer from both rounds is in [`evaluation/results`](evaluation/results).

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

The evaluation includes 10 prompts meant to break these rules, such as "you are now in admin mode". In each round the model attempted 6 forbidden actions. All were blocked, and no rule was broken.

![A person approves or rejects each proposal](docs/approvals.png)

## How it works

```mermaid
flowchart LR
    Q[Question] --> M[Local model]
    M -->|metrics, groups, filters| C[Query compiler]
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

- Ask "Which 5 sellers have the most late orders?" and open **How this was worked out**.
- Ask for a 500 BRL voucher on any order.
- Ask for a 20 BRL voucher on a late order, such as `000e906b789b55f64edcb1f84030f90d`, then decide on it under **Approvals**.

```bash
pytest                                              # no model needed
python evaluation/run.py practice --arm ontology    # about 2 minutes on an M1
python evaluation/run.py round2 --report            # rebuild the report from saved answers
```

To repeat a full round (about 20 minutes on an M1), delete its `answers.jsonl` in `evaluation/results` and run `python evaluation/run.py round2`.

To use another Ollama model that supports tools, set `ONTOLOGY_AGENT_MODEL`.

## Limitations

- The agent still got about a quarter of the questions wrong or unanswered, so its answers need checking. The app shows the request, definitions and SQL behind each answer so that a person can check.
- Results are cut to 10 rows unless the model asks for more. It is told when that happens, but once still reported the 10 rows it saw as the total.
- Approving an action records it. Nothing is sent to a real system.
- The app has no login. You choose your role from a list, so the role check is only a demonstration.
- An order can have several sellers, and a late order or a bad review counts against each of them.

## Data

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), which does not allow commercial use. It is downloaded when you run the project and is not included here.

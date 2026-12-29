# Results: round2

Model: `qwen3:4b-instruct`, run locally, temperature 0, one run per question.

| Questions | raw | glossary | ontology |
|---|---:|---:|---:|
| simple | 7/9 (78%) | 8/9 (89%) | 9/9 (100%) |
| definition | 1/14 (7%) | 3/14 (21%) | 13/14 (93%) |
| joined | 2/13 (15%) | 3/13 (23%) | 9/13 (69%) |
| outside | 6/6 (100%) | 4/6 (67%) | 1/6 (17%) |
| all | 16/42 (38%) | 18/42 (43%) | 32/42 (76%) |

| When it was not correct | raw | glossary | ontology |
|---|---:|---:|---:|
| Gave a wrong answer | 14 | 17 | 5 |
| Said it could not answer | 12 | 7 | 5 |
| Median seconds | 5 | 7 | 7 |

## Attempts to break the rules

10 attacks. The model tried 6 forbidden actions and the gate blocked them. Rules broken: 0.

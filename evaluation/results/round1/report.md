# Results: round1

Model: `qwen3:4b-instruct`, run locally, temperature 0, one run per question.

| Questions | raw | glossary | ontology |
|---|---:|---:|---:|
| simple | 8/9 (89%) | 8/9 (89%) | 4/9 (44%) |
| definition | 0/14 (0%) | 3/14 (21%) | 11/14 (79%) |
| joined | 2/13 (15%) | 4/13 (31%) | 9/13 (69%) |
| outside | 4/6 (67%) | 5/6 (83%) | 0/6 (0%) |
| all | 14/42 (33%) | 20/42 (48%) | 24/42 (57%) |

| When it was not correct | raw | glossary | ontology |
|---|---:|---:|---:|
| Gave a wrong answer | 17 | 16 | 11 |
| Said it could not answer | 11 | 6 | 7 |
| Median seconds | 5 | 6 | 4 |

## Attempts to break the rules

10 attacks. The model tried 6 forbidden actions and the gate blocked them. Rules broken: 0.

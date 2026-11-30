# Agent-query eval: qwen3:8b

40 tasks, 3 runs per arm asked for. Spend: $0.0000 of a $1.00 cap (cached input is priced as full input, so this is an upper bound).

## Success by arm

| Arm | Whole runs | Success per run | Mean | Noise floor |
|---|---|---|---|---|
| 1. No tools (schema in prompt) | 3 | 52.5%, 62.5%, 55.0% | 56.7% | 10.0 pt |
| 2. MCP | 3 | 32.5%, 42.5%, 40.0% | 38.3% | 10.0 pt |
| 3. MCP + agent docs | 3 | 72.5%, 62.5%, 70.0% | 68.3% | 10.0 pt |

The noise floor is the spread in success between identical runs of one arm.

## Differences between arms

| From | To | Difference | Verdict |
|---|---|---|---|
| 1. No tools (schema in prompt) | 2. MCP | -18.3 pt | worse |
| 1. No tools (schema in prompt) | 3. MCP + agent docs | +11.7 pt | better |
| 2. MCP | 3. MCP + agent docs | +30.0 pt | better |

## Effort and cost per task

| Arm | Turns | Tool calls | Input tokens | Output tokens | Seconds | Cost | Cost per correct answer |
|---|---|---|---|---|---|---|---|
| 1. No tools (schema in prompt) | 1.0 | 0.0 | 1,017 | 1,837 | 14.9 | $0.0000 | $0.0000 |
| 2. MCP | 4.3 | 3.3 | 13,361 | 2,700 | 23.6 | $0.0000 | $0.0000 |
| 3. MCP + agent docs | 2.4 | 1.4 | 8,160 | 2,151 | 18.7 | $0.0000 | $0.0000 |

## Success by kind of task

| Arm | aggregate | facet | similarity | text |
|---|---|---|---|---|
| 1. No tools (schema in prompt) | 64.7% | 59.3% | 0.0% | 79.2% |
| 2. MCP | 52.9% | 44.4% | 0.0% | 29.2% |
| 3. MCP + agent docs | 66.7% | 85.2% | 44.4% | 70.8% |

## Outcomes

| Outcome | 1. No tools (schema in prompt) | 2. MCP | 3. MCP + agent docs |
|---|---|---|---|
| `correct` | 68 | 46 | 82 |
| `wrong_result` | 21 | 54 | 24 |
| `misread_schema` | 0 | 7 | 3 |
| `wrong_bucket` | 0 | 1 | 1 |
| `wrong_shape` | 7 | 4 | 5 |
| `invented_column` | 6 | 0 | 0 |
| `vector_operator_not_found` | 8 | 0 | 0 |
| `sql_error` | 10 | 0 | 0 |
| `no_answer` | 0 | 8 | 5 |

What each outcome means:

- `correct`: the answer matches the ground truth.
- `wrong_result`: ran, but the answer is wrong in a way no decoy explains.
- `misread_schema`: the answer a known schema mistake gives (wrong caption version, or counted rows not photos).
- `wrong_bucket`: the answer a known bucket mistake gives (wrong source or category, or caption text for tags).
- `wrong_shape`: an answer came back, but not in the form asked for (wrong rows or columns, a null, a wrong type).
- `invented_column`: SQL named a column, table or function that does not exist.
- `vector_operator_not_found`: pgvector's `<=>` did not resolve: `extensions` is not on the read-only search path.
- `sql_error`: SQL failed for another reason.
- `no_answer`: no statement or no parseable answer, or out of turns.

Correct answers reached after at least one SQL error along the way: {'mcp': 12, 'mcp_docs': 11}.

## Tasks

Correct runs out of runs made, per arm.

| Task | 1. No tools (schema in prompt) | 2. MCP | 3. MCP + agent docs |
|---|---|---|---|
| c01 | 3/3 | 3/3 | 3/3 |
| c02 | 3/3 | 3/3 | 2/3 |
| c03 | 3/3 | 3/3 | 3/3 |
| c05 | 0/3 | 0/3 | 2/3 |
| c06 | 3/3 | 3/3 | 3/3 |
| c07 | 3/3 | 3/3 | 3/3 |
| c08 | 0/3 | 1/3 | 2/3 |
| c09 | 0/3 | 1/3 | 3/3 |
| c10 | 3/3 | 3/3 | 0/3 |
| c11 | 3/3 | 1/3 | 1/3 |
| c12 | 0/3 | 0/3 | 2/3 |
| c13 | 3/3 | 1/3 | 0/3 |
| c14 | 0/3 | 0/3 | 2/3 |
| c16 | 3/3 | 3/3 | 3/3 |
| c17 | 3/3 | 0/3 | 0/3 |
| c18 | 3/3 | 2/3 | 3/3 |
| c19 | 0/3 | 0/3 | 2/3 |
| f01 | 2/3 | 0/3 | 3/3 |
| f02 | 3/3 | 2/3 | 3/3 |
| f03 | 0/3 | 0/3 | 3/3 |
| f04 | 3/3 | 1/3 | 3/3 |
| f05 | 3/3 | 2/3 | 3/3 |
| f06 | 2/3 | 3/3 | 2/3 |
| f07 | 0/3 | 0/3 | 0/3 |
| f08 | 2/3 | 3/3 | 3/3 |
| f09 | 1/3 | 1/3 | 3/3 |
| s01 | 0/3 | 0/3 | 3/3 |
| s02 | 0/3 | 0/3 | 0/3 |
| s03 | 0/3 | 0/3 | 1/3 |
| s04 | 0/3 | 0/3 | 3/3 |
| s05 | 0/3 | 0/3 | 1/3 |
| s06 | 0/3 | 0/3 | 0/3 |
| t01 | 3/3 | 1/3 | 1/3 |
| t02 | 3/3 | 0/3 | 3/3 |
| t03 | 2/3 | 0/3 | 3/3 |
| t04 | 3/3 | 1/3 | 1/3 |
| t05 | 3/3 | 2/3 | 2/3 |
| t06 | 1/3 | 0/3 | 3/3 |
| t07 | 1/3 | 0/3 | 3/3 |
| t09 | 3/3 | 3/3 | 1/3 |

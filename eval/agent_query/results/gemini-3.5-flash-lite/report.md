# Agent-query eval: gemini-3.5-flash-lite

40 tasks, 3 runs per arm asked for. Spend: $2.4966 of a $4.50 cap (cached input is priced as full input, so this is an upper bound).

## Success by arm

| Arm | Whole runs | Success per run | Mean | Noise floor |
|---|---|---|---|---|
| 1. No tools (schema in prompt) | 3 | 67.5%, 70.0%, 67.5% | 68.3% | 2.5 pt |
| 2. MCP | 3 | 95.0%, 95.0%, 90.0% | 93.3% | 5.0 pt |
| 3. MCP + agent docs | 3 | 100.0%, 100.0%, 100.0% | 100.0% | 0.0 pt |

The noise floor is the spread in success between identical runs of one arm.

## Differences between arms

| From | To | Difference | Verdict |
|---|---|---|---|
| 1. No tools (schema in prompt) | 2. MCP | +25.0 pt | better |
| 1. No tools (schema in prompt) | 3. MCP + agent docs | +31.7 pt | better |
| 2. MCP | 3. MCP + agent docs | +6.7 pt | better |

## Effort and cost per task

| Arm | Turns | Tool calls | Input tokens | Output tokens | Seconds | Cost | Cost per correct answer |
|---|---|---|---|---|---|---|---|
| 1. No tools (schema in prompt) | 1.0 | 0.0 | 1,173 | 102 | 8.0 | $0.0006 | $0.0009 |
| 2. MCP | 7.8 | 6.8 | 44,394 | 694 | 12.7 | $0.0151 | $0.0161 |
| 3. MCP + agent docs | 3.0 | 2.0 | 8,559 | 302 | 9.3 | $0.0033 | $0.0033 |

## Success by kind of task

| Arm | aggregate | facet | similarity | text |
|---|---|---|---|---|
| 1. No tools (schema in prompt) | 66.7% | 88.9% | 0.0% | 100.0% |
| 2. MCP | 98.0% | 92.6% | 72.2% | 100.0% |
| 3. MCP + agent docs | 100.0% | 100.0% | 100.0% | 100.0% |

## Outcomes

| Outcome | 1. No tools (schema in prompt) | 2. MCP | 3. MCP + agent docs |
|---|---|---|---|
| `correct` | 82 | 112 | 120 |
| `wrong_result` | 11 | 2 | 0 |
| `wrong_shape` | 4 | 0 | 0 |
| `invented_column` | 3 | 0 | 0 |
| `vector_operator_not_found` | 18 | 0 | 0 |
| `sql_error` | 2 | 0 | 0 |
| `no_answer` | 0 | 6 | 0 |

What each outcome means:

- `correct`: the answer matches the ground truth.
- `wrong_result`: ran, but the answer is wrong in a way no decoy explains.
- `wrong_shape`: an answer came back, but not in the form asked for (wrong rows or columns, a null, a wrong type).
- `invented_column`: SQL named a column, table or function that does not exist.
- `vector_operator_not_found`: pgvector's `<=>` did not resolve: `extensions` is not on the read-only search path.
- `sql_error`: SQL failed for another reason.
- `no_answer`: no statement or no parseable answer, or out of turns.

Correct answers reached after at least one SQL error along the way: {'mcp': 22, 'mcp_docs': 33}.

## Tasks

Correct runs out of runs made, per arm.

| Task | 1. No tools (schema in prompt) | 2. MCP | 3. MCP + agent docs |
|---|---|---|---|
| c01 | 3/3 | 3/3 | 3/3 |
| c02 | 2/3 | 3/3 | 3/3 |
| c03 | 3/3 | 3/3 | 3/3 |
| c05 | 0/3 | 3/3 | 3/3 |
| c06 | 3/3 | 3/3 | 3/3 |
| c07 | 3/3 | 2/3 | 3/3 |
| c08 | 3/3 | 3/3 | 3/3 |
| c09 | 0/3 | 3/3 | 3/3 |
| c10 | 3/3 | 3/3 | 3/3 |
| c11 | 3/3 | 3/3 | 3/3 |
| c12 | 0/3 | 3/3 | 3/3 |
| c13 | 3/3 | 3/3 | 3/3 |
| c14 | 0/3 | 3/3 | 3/3 |
| c16 | 3/3 | 3/3 | 3/3 |
| c17 | 2/3 | 3/3 | 3/3 |
| c18 | 3/3 | 3/3 | 3/3 |
| c19 | 0/3 | 3/3 | 3/3 |
| f01 | 3/3 | 2/3 | 3/3 |
| f02 | 3/3 | 3/3 | 3/3 |
| f03 | 3/3 | 3/3 | 3/3 |
| f04 | 3/3 | 3/3 | 3/3 |
| f05 | 3/3 | 3/3 | 3/3 |
| f06 | 2/3 | 3/3 | 3/3 |
| f07 | 2/3 | 2/3 | 3/3 |
| f08 | 2/3 | 3/3 | 3/3 |
| f09 | 3/3 | 3/3 | 3/3 |
| s01 | 0/3 | 3/3 | 3/3 |
| s02 | 0/3 | 3/3 | 3/3 |
| s03 | 0/3 | 1/3 | 3/3 |
| s04 | 0/3 | 3/3 | 3/3 |
| s05 | 0/3 | 3/3 | 3/3 |
| s06 | 0/3 | 0/3 | 3/3 |
| t01 | 3/3 | 3/3 | 3/3 |
| t02 | 3/3 | 3/3 | 3/3 |
| t03 | 3/3 | 3/3 | 3/3 |
| t04 | 3/3 | 3/3 | 3/3 |
| t05 | 3/3 | 3/3 | 3/3 |
| t06 | 3/3 | 3/3 | 3/3 |
| t07 | 3/3 | 3/3 | 3/3 |
| t09 | 3/3 | 3/3 | 3/3 |

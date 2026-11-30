# Agent-query eval: claude-haiku-5-5

40 tasks, 3 runs per arm asked for. Spend: $0.6030 of a $5.00 cap (cached input is priced as full input, so this is an upper bound).

## Success by arm

| Arm | Whole runs | Success per run | Mean | Noise floor |
|---|---|---|---|---|
| 1. No tools (schema in prompt) | 3 | 75.0%, 77.5%, 77.5% | 76.7% | 2.5 pt |
| 2. MCP | 3 | 100.0%, 100.0%, 100.0% | 100.0% | 0.0 pt |
| 3. MCP + agent docs | 3 | 100.0%, 100.0%, 100.0% | 100.0% | 0.0 pt |

The noise floor is the spread in success between identical runs of one arm.

## Differences between arms

| From | To | Difference | Verdict |
|---|---|---|---|
| 1. No tools (schema in prompt) | 2. MCP | +23.3 pt | better |
| 1. No tools (schema in prompt) | 3. MCP + agent docs | +23.3 pt | better |
| 2. MCP | 3. MCP + agent docs | +0.0 pt | insufficient (within the noise floor) |

## Effort and cost per task

| Arm | Turns | Tool calls | Input tokens | Output tokens | Seconds | Cost | Cost per correct answer |
|---|---|---|---|---|---|---|---|
| 1. No tools (schema in prompt) | 1.0 | 0.0 | 1,962 | 639 | 3.6 | $0.0005 | $0.0007 |
| 2. MCP | 4.6 | 4.7 | 24,874 | 1,159 | 8.2 | $0.0032 | $0.0032 |
| 3. MCP + agent docs | 2.4 | 1.8 | 9,075 | 600 | 4.5 | $0.0013 | $0.0013 |

## Success by kind of task

| Arm | aggregate | facet | similarity | text |
|---|---|---|---|---|
| 1. No tools (schema in prompt) | 80.4% | 100.0% | 0.0% | 100.0% |
| 2. MCP | 100.0% | 100.0% | 100.0% | 100.0% |
| 3. MCP + agent docs | 100.0% | 100.0% | 100.0% | 100.0% |

## Outcomes

| Outcome | 1. No tools (schema in prompt) | 2. MCP | 3. MCP + agent docs |
|---|---|---|---|
| `correct` | 92 | 120 | 120 |
| `wrong_result` | 9 | 0 | 0 |
| `wrong_shape` | 1 | 0 | 0 |
| `vector_operator_not_found` | 18 | 0 | 0 |

What each outcome means:

- `correct`: the answer matches the ground truth.
- `wrong_result`: ran, but the answer is wrong in a way no decoy explains.
- `wrong_shape`: an answer came back, but not in the form asked for (wrong rows or columns, a null, a wrong type).
- `vector_operator_not_found`: pgvector's `<=>` did not resolve: `extensions` is not on the read-only search path.

Correct answers reached after at least one SQL error along the way: {'mcp': 24, 'mcp_docs': 7}.

## Tasks

Correct runs out of runs made, per arm.

| Task | 1. No tools (schema in prompt) | 2. MCP | 3. MCP + agent docs |
|---|---|---|---|
| c01 | 3/3 | 3/3 | 3/3 |
| c02 | 3/3 | 3/3 | 3/3 |
| c03 | 3/3 | 3/3 | 3/3 |
| c05 | 0/3 | 3/3 | 3/3 |
| c06 | 3/3 | 3/3 | 3/3 |
| c07 | 3/3 | 3/3 | 3/3 |
| c08 | 3/3 | 3/3 | 3/3 |
| c09 | 3/3 | 3/3 | 3/3 |
| c10 | 3/3 | 3/3 | 3/3 |
| c11 | 3/3 | 3/3 | 3/3 |
| c12 | 2/3 | 3/3 | 3/3 |
| c13 | 3/3 | 3/3 | 3/3 |
| c14 | 0/3 | 3/3 | 3/3 |
| c16 | 3/3 | 3/3 | 3/3 |
| c17 | 3/3 | 3/3 | 3/3 |
| c18 | 3/3 | 3/3 | 3/3 |
| c19 | 0/3 | 3/3 | 3/3 |
| f01 | 3/3 | 3/3 | 3/3 |
| f02 | 3/3 | 3/3 | 3/3 |
| f03 | 3/3 | 3/3 | 3/3 |
| f04 | 3/3 | 3/3 | 3/3 |
| f05 | 3/3 | 3/3 | 3/3 |
| f06 | 3/3 | 3/3 | 3/3 |
| f07 | 3/3 | 3/3 | 3/3 |
| f08 | 3/3 | 3/3 | 3/3 |
| f09 | 3/3 | 3/3 | 3/3 |
| s01 | 0/3 | 3/3 | 3/3 |
| s02 | 0/3 | 3/3 | 3/3 |
| s03 | 0/3 | 3/3 | 3/3 |
| s04 | 0/3 | 3/3 | 3/3 |
| s05 | 0/3 | 3/3 | 3/3 |
| s06 | 0/3 | 3/3 | 3/3 |
| t01 | 3/3 | 3/3 | 3/3 |
| t02 | 3/3 | 3/3 | 3/3 |
| t03 | 3/3 | 3/3 | 3/3 |
| t04 | 3/3 | 3/3 | 3/3 |
| t05 | 3/3 | 3/3 | 3/3 |
| t06 | 3/3 | 3/3 | 3/3 |
| t07 | 3/3 | 3/3 | 3/3 |
| t09 | 3/3 | 3/3 | 3/3 |

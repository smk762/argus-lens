# Agent-query eval: claude-opus-5-5

10 tasks, 1 runs per arm asked for. Spend: $2.5749 of a $5.00 cap (cached input is priced as full input, so this is an upper bound).

## Success by arm

| Arm | Whole runs | Success per run | Mean | Noise floor |
|---|---|---|---|---|
| 1. No tools (schema in prompt) | 1 | 30.0% | 30.0% | - |
| 2. MCP | 1 | 100.0% | 100.0% | - |
| 3. MCP + agent docs | 1 | 100.0% | 100.0% | - |

The noise floor is the spread in success between identical runs of one arm.

## Differences between arms

| From | To | Difference | Verdict |
|---|---|---|---|
| 1. No tools (schema in prompt) | 2. MCP | +70.0 pt | insufficient (fewer than two whole runs of an arm, so no noise floor) |
| 1. No tools (schema in prompt) | 3. MCP + agent docs | +70.0 pt | insufficient (fewer than two whole runs of an arm, so no noise floor) |
| 2. MCP | 3. MCP + agent docs | +0.0 pt | insufficient (fewer than two whole runs of an arm, so no noise floor) |

## Effort and cost per task

| Arm | Turns | Tool calls | Input tokens | Output tokens | Seconds | Cost | Cost per correct answer |
|---|---|---|---|---|---|---|---|
| 1. No tools (schema in prompt) | 1.0 | 0.0 | 1,978 | 1,133 | 11.0 | $0.0325 | $0.1085 |
| 2. MCP | 5.8 | 5.9 | 30,750 | 1,256 | 14.1 | $0.1560 | $0.1560 |
| 3. MCP + agent docs | 3.4 | 2.6 | 12,383 | 754 | 8.4 | $0.0689 | $0.0689 |

## Success by kind of task

| Arm | aggregate | facet | similarity |
|---|---|---|---|
| 1. No tools (schema in prompt) | 25.0% | 100.0% | 20.0% |
| 2. MCP | 100.0% | 100.0% | 100.0% |
| 3. MCP + agent docs | 100.0% | 100.0% | 100.0% |

## Outcomes

| Outcome | 1. No tools (schema in prompt) | 2. MCP | 3. MCP + agent docs |
|---|---|---|---|
| `correct` | 3 | 10 | 10 |
| `wrong_result` | 3 | 0 | 0 |
| `sql_error` | 4 | 0 | 0 |

What each outcome means:

- `correct`: the answer matches the ground truth.
- `wrong_result`: ran, but the answer is wrong in a way no decoy explains.
- `sql_error`: SQL failed for another reason.

Correct answers reached after at least one SQL error along the way: {'mcp': 5, 'mcp_docs': 1}.

## Tasks

Correct runs out of runs made, per arm.

| Task | 1. No tools (schema in prompt) | 2. MCP | 3. MCP + agent docs |
|---|---|---|---|
| c05 | 0/1 | 1/1 | 1/1 |
| c12 | 1/1 | 1/1 | 1/1 |
| c14 | 0/1 | 1/1 | 1/1 |
| c19 | 0/1 | 1/1 | 1/1 |
| f07 | 1/1 | 1/1 | 1/1 |
| s01 | 0/1 | 1/1 | 1/1 |
| s02 | 0/1 | 1/1 | 1/1 |
| s03 | 1/1 | 1/1 | 1/1 |
| s05 | 0/1 | 1/1 | 1/1 |
| s06 | 0/1 | 1/1 | 1/1 |

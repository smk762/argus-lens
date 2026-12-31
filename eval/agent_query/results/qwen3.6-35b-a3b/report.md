# Agent-query eval: qwen3.6:35b-a3b

40 tasks, 3 runs per arm asked for. Cost: not measured (the model ran locally with no price assigned).

## Success by arm

| Arm | Whole runs | Success per run | Mean | Mean, infra as misses | Noise floor |
|---|---|---|---|---|---|
| 1. No tools (schema in prompt) | 3 | 66.7%, 71.4%, 73.5% | 70.5% | 61.7% | 6.9 pt |
| 2. MCP | 3 | 77.5%, 80.0%, 82.5% | 80.0% | 80.0% | 5.0 pt |
| 3. MCP + agent docs | 3 | 100.0%, 100.0%, 95.0% | 98.3% | 98.3% | 5.0 pt |

The noise floor is the spread in success between identical runs of one arm.

## Similarity

Reported on its own, before any verdict. A missing pgvector operator or type is an `infra_error`:
`extensions` is not on the read-only search path, so the failure is the database, not the model.
Those runs are left out of every success rate below, including the differences between arms.

| Arm | Graded | Correct | infra_error | Success |
|---|---|---|---|---|
| 1. No tools (schema in prompt) | 3 | 0 | 15 | 0.0% (too few graded) |
| 2. MCP | 18 | 3 | 0 | 16.7% |
| 3. MCP + agent docs | 18 | 17 | 0 | 94.4% |

Rates below leave out `infra_error` (see Similarity). A missing operator is not a wrong answer.
`too few graded` marks a kind where fewer than half of an arm's runs were graded: don't compare arms on it.

## Differences between arms

| From | To | Difference | Infra as misses | Verdict |
|---|---|---|---|---|
| 1. No tools (schema in prompt) | 2. MCP | +9.5 pt | +18.3 pt | better |
| 1. No tools (schema in prompt) | 3. MCP + agent docs | +27.8 pt | +36.7 pt | better |
| 2. MCP | 3. MCP + agent docs | +18.3 pt | +18.3 pt | better |

This comparison is incomplete, because the arms were not graded on the same tasks: 1. No tools (schema in prompt) was graded on 105 of 120 runs. The rest were `infra_error`.

Note: verdicts compare |delta| against max(noise_floors), must hold both with infra errors left out and with them counted as misses, and are indicative only with small run counts (not a formal statistical significance test or confidence interval).

## Effort per task

| Arm | Turns | Tool calls | Input tokens | Output tokens | Seconds |
|---|---|---|---|---|---|
| 1. No tools (schema in prompt) | 1.0 | 0.0 | 1,505 | 2,639 | 19.1 |
| 2. MCP | 6.0 | 5.1 | 35,426 | 1,146 | 11.6 |
| 3. MCP + agent docs | 3.0 | 2.0 | 12,584 | 816 | 7.0 |

## Success by kind of task

| Arm | aggregate | facet | similarity | text |
|---|---|---|---|---|
| 1. No tools (schema in prompt) | 70.6% | 66.7% | 0.0% (15 infra, too few graded) | 83.3% |
| 2. MCP | 94.1% | 81.5% | 16.7% | 95.8% |
| 3. MCP + agent docs | 100.0% | 100.0% | 94.4% | 95.8% |

## Outcomes

| Outcome | 1. No tools (schema in prompt) | 2. MCP | 3. MCP + agent docs |
|---|---|---|---|
| `correct` | 74 | 96 | 118 |
| `wrong_result` | 21 | 9 | 1 |
| `misread_schema` | 0 | 0 | 1 |
| `wrong_shape` | 2 | 0 | 0 |
| `invented_column` | 3 | 0 | 0 |
| `infra_error` | 15 | 0 | 0 |
| `sql_error` | 3 | 0 | 0 |
| `no_answer` | 2 | 14 | 0 |
| `api_error` | 0 | 1 | 0 |

What each outcome means:

- `correct`: the answer matches the ground truth.
- `wrong_result`: ran, but the answer is wrong in a way no decoy explains.
- `misread_schema`: the answer a known schema mistake gives (wrong caption version, or counted rows not photos).
- `wrong_shape`: an answer came back, but not in the form asked for (wrong rows or columns, a null, a wrong type).
- `invented_column`: SQL named a column, table or function that does not exist.
- `infra_error`: the database or harness failed (a missing extension or operator, such as pgvector's `<=>` when `extensions` is not on the read-only search path); left out of every success rate.
- `sql_error`: SQL failed for another reason.
- `no_answer`: no statement or no parseable answer, or out of turns.
- `api_error`: the model provider returned an error; counted as a miss.

Correct answers reached after at least one SQL error along the way: {'mcp': 5, 'mcp_docs': 8}.

## Tasks

Correct runs out of runs made, per arm. A parenthetical is how many of those runs were `infra_error` and were left out of the success rates above.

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
| c12 | 0/3 | 3/3 | 3/3 |
| c13 | 3/3 | 3/3 | 3/3 |
| c14 | 0/3 | 0/3 | 3/3 |
| c16 | 3/3 | 3/3 | 3/3 |
| c17 | 1/3 | 3/3 | 3/3 |
| c18 | 2/3 | 3/3 | 3/3 |
| c19 | 0/3 | 3/3 | 3/3 |
| f01 | 1/3 | 1/3 | 3/3 |
| f02 | 3/3 | 3/3 | 3/3 |
| f03 | 0/3 | 1/3 | 3/3 |
| f04 | 3/3 | 3/3 | 3/3 |
| f05 | 3/3 | 2/3 | 3/3 |
| f06 | 3/3 | 3/3 | 3/3 |
| f07 | 1/3 | 3/3 | 3/3 |
| f08 | 3/3 | 3/3 | 3/3 |
| f09 | 1/3 | 3/3 | 3/3 |
| s01 | 0/3 (2 infra) | 1/3 | 3/3 |
| s02 | 0/3 (3 infra) | 0/3 | 3/3 |
| s03 | 0/3 (3 infra) | 0/3 | 3/3 |
| s04 | 0/3 (3 infra) | 1/3 | 3/3 |
| s05 | 0/3 (3 infra) | 1/3 | 3/3 |
| s06 | 0/3 (1 infra) | 0/3 | 2/3 |
| t01 | 3/3 | 3/3 | 2/3 |
| t02 | 3/3 | 3/3 | 3/3 |
| t03 | 2/3 | 3/3 | 3/3 |
| t04 | 2/3 | 3/3 | 3/3 |
| t05 | 2/3 | 3/3 | 3/3 |
| t06 | 2/3 | 2/3 | 3/3 |
| t07 | 3/3 | 3/3 | 3/3 |
| t09 | 3/3 | 3/3 | 3/3 |

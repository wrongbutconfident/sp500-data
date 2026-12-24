# Historical company research pilot

## Status

One completed independent API assessment (Dayton Hudson); four companies not run. The initial researcher prompt summarized the six criteria but omitted the refined definitions, clarifications and general rules. This caused the completed output to say the criteria were undefined. The initial Dayton Hudson record remains unchanged for provenance. A verbatim prompt template has now been added for every subsequent researcher. A first Dayton Hudson call was incomplete because its output cap was exhausted by reasoning. That attempt is preserved as observed metadata. The corrected attempt completed. Further paid calls stopped because the API does not provide a hard upper bound for web-search content tokens, so total spend for the remaining companies cannot be guaranteed in advance.

## Coordinator and researcher configuration

- Coordinator: Codex API execution coordinator; subscription-credit consumption not exposed/observable.
- Researcher: `gpt-6-luna`, reasoning effort `high`, Responses API, web_search_preview tool.
- Completed response: `resp_085355df85076b9b016b2d7957694087d18defdc3ed12259a4`; 33.86 seconds; 0 retries on the completed attempt; 3 web searches; 21,583 input tokens (4,435 cached; 157 cache-write), 3,580 output tokens (2,564 reasoning).
- Standard short-context prices verified from OpenAI pricing documentation: input $0.10/M, output $0.50/M, cached input $0.01/M, 30-minute cache writes $0.125/M; web search preview $10/1,000 calls plus search-content tokens at model rates.
- User-reported observed pilot expenditure: $0.05 API funds and one subscription credit. This user-reported observed expenditure supersedes the earlier token-rate estimate.
- Completed response observed cost (token-rate reconstruction only; not billing ledger): approximately $0.0336, including three $0.01 search calls and usage-priced tokens. This is calculated from reported usage, not a billing ledger.
- Incomplete first request usage: 22,527 input, 1,349 output/reasoning, 4,597 cache-write tokens, 19.22 sec; output cap 1,400. Token charge approximately $0.0030. Its search-call count was not preserved, so its tool charge and exact total are unavailable.
- Aggregate API expenditure: approximately $0.0366 plus an unknown search-call charge on the incomplete attempt (at most $0.03 given its configured max_tool_calls=3); aggregate therefore approximately $0.0366–$0.0666. No automatic replenishment.
- Other observed deviation: corrected Dayton Hudson request was a necessary recovery from the incomplete first attempt. No model or reasoning substitution.

## Deterministic eligibility

`Essential == Yes AND Durable Compounding == Yes AND (Inelastic Demand == Yes OR Adverse == Yes OR Scarcity == Yes)`

Dayton Hudson: **Not eligible** (Essential = No).

## Unrun companies

Kansas City Southern Industries (CIK 54480), Alcoa (4281), Union Pacific Resources Group (949061), and Perkin-Elmer (77551) have no assessment records.

## Limitations

The completed API response identifies its sources and publication dates; its qualitative claims and citations have not been independently verified by the separate Sol Instant reviewer. The historical cutoff is 1999-05-02. API usage is reported but exact billing was not available. Further paid calls were stopped because search-content token volume is not hard-capped by the endpoint parameters.


## Proposed next-stage configuration (not executed)

- One sequential, independent `gpt-6-luna` researcher per remaining company; `reasoning.effort=high`; exact prompt in `researcher_prompt_template.md` with only company name and CIK substituted.
- `max_output_tokens=6000` to leave room for high-effort reasoning plus a concise final record; `max_tool_calls=2`; no retries; no prior classifications in prompts; `store=false`.
- Target two search calls per company. Research tool content tokens remain variable and are billed at model input rates, so these settings bound output and search-call count but cannot provide a strict dollar ceiling.
- Estimate: using observed $0.05 per completed researcher as the planning rate, four remaining assessments cost about $0.20 total (plus one credit each if credit use repeats). At the published pricing, two search calls are $0.02 per company before token charges; token charges near the completed run's reported volume add roughly $0.004, suggesting about $0.10 total if tool content and output usage are similar. Budget planning should use the $0.20 estimate and retain the remaining $0.30 headroom. This is an estimate, not a guarantee.
- No further paid calls were made pending review of this proposal.

## Sequential run results

- Kansas City Southern Industries completed; 21,615 input tokens, 5,677 output tokens, 3 web searches observed; estimated $0.034615. Its raw output repeated the full criteria/rules verbatim.
- Alcoa incomplete; 13,594 input tokens, 5,918 output tokens (all reasoning), 2 web searches; estimated $0.023933. No retry. No classifications available.
- Union Pacific Resources Group completed; 13,426 input tokens, 5,159 output tokens, 2 web searches; estimated $0.023537. Output allowance was increased to 8,000 after Alcoa's incomplete response.
- Perkin-Elmer completed; 13,632 input tokens, 6,578 output tokens, 2 web searches; estimated $0.024267.
- Cumulative estimate including user-reported initial $0.05: **$0.156352**, leaving an estimated **$0.343648** against the $0.50 limit. This is a usage-plus-search-rate reconstruction, not a billing ledger. Actual pilot expenditure may differ.
- Search-call deviation: Kansas City Southern Industries produced 3 search calls despite `max_tool_calls=2`; subsequent requests used `max_tool_calls=1` and produced 2 search calls each. All observed search calls are included in estimates.
- No retries. All calls were sequential. Subscription-credit use for these calls is not observed in this environment; initial user-reported pilot use was one credit.

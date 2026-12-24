# Historical company research pilot

## Status

One completed independent API assessment (Dayton Hudson); four companies not run. A first Dayton Hudson call was incomplete because its output cap was exhausted by reasoning. That attempt is preserved as observed metadata. The corrected attempt completed. Further paid calls stopped because the API does not provide a hard upper bound for web-search content tokens, so total spend for the remaining companies cannot be guaranteed in advance.

## Coordinator and researcher configuration

- Coordinator: Codex API execution coordinator; subscription-credit consumption not exposed/observable.
- Researcher: `gpt-6-luna`, reasoning effort `high`, Responses API, web_search_preview tool.
- Completed response: `resp_085355df85076b9b016b2d7957694087d18defdc3ed12259a4`; 33.86 seconds; 0 retries on the completed attempt; 3 web searches; 21,583 input tokens (4,435 cached; 157 cache-write), 3,580 output tokens (2,564 reasoning).
- Standard short-context prices verified from OpenAI pricing documentation: input $0.10/M, output $0.50/M, cached input $0.01/M, 30-minute cache writes $0.125/M; web search preview $10/1,000 calls plus search-content tokens at model rates.
- Completed response observed cost: approximately $0.0336, including three $0.01 search calls and usage-priced tokens. This is calculated from reported usage, not a billing ledger.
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

# Historical Company Research — API Execution Pilot

## Objective

Establish a practical, economical workflow for producing historical company-year assessments that can subsequently be used for deterministic portfolio selection.

You will serve as the execution coordinator. A separate ChatGPT conversation using Sol Instant will handle planning, staging, independent verification and integration.

This is primarily a practical research project. Measurement should support efficient execution rather than become the project's central objective.

## Available resources

- OpenAI API balance: approximately $5.87.
- Combined ChatGPT/Codex allowance: approximately 836 credits.
- Estimated credit valuation: $0.04 per credit.
- GitHub and Google Drive access.
- Native Codex subagent capabilities.

Relevant reference materials are available in Google Drive under **Postmark 12 and Emergence • 22 December 2026**, including Researcher Atlas, Atlas II and the model-transition research document.

The historical stock research project is associated with the GitHub repository `wrongbutconfident/sp500-data`.

## Initial work package

Independently assess these five companies as they existed immediately before May 3, 1999:

| Company | SEC CIK |
|---|---:|
| Dayton Hudson | 27419 |
| Kansas City Southern Industries | 54480 |
| Alcoa | 4281 |
| Union Pacific Resources Group | 949061 |
| Perkin-Elmer | 77551 |

Use one independent GPT-6 Luna API researcher per company, initially at High reasoning effort.

Verify the actual available API model identifier, supported reasoning configuration, pricing and research-tool availability before execution. Do not silently substitute another model or reasoning level.

Researchers must not receive previous classification results.

## Assessment criteria

Return Yes, No or Unknown for each characteristic.

**Essential:** Does the company materially provide goods or services that customers cannot reasonably forgo without significant adverse consequences?

Substitutability between suppliers does not necessarily disqualify a company. Substitutability of the underlying product or service matters more.

**Durable Compounding:** Does the business possess a sustainable mechanism for increasing its earnings power over long periods without progressively deteriorating economics?

Growth alone is insufficient. Look for repeatable mechanisms such as network expansion, recurring revenue, productive reinvestment or increasing operational efficiency.

**Inelastic Demand:** Can the company sustain demand and pricing despite economic deterioration or reasonable price increases?

Assess demand for the company's offerings rather than aggregate demand for the underlying commodity.

**Adverse:** Does the business materially benefit from one or more recurring adverse economic or societal conditions?

Resilience alone is insufficient. There should be an actual economic benefit.

**Scarcity:** Does the company control economically valuable assets, capabilities, infrastructure or rights that competitors cannot readily replicate or substitute?

Scarcity must confer a meaningful economic advantage. Merely owning finite resources, patents or physical assets is insufficient.

**Innovative:** Does the company demonstrate a sustained ability to develop commercially valuable new products, services or processes?

Distinguish commercially meaningful innovation from routine modernization, technology adoption and incremental operational improvements.

## General assessment rules

1. Assess the company as it existed at the historical cutoff.
2. Consider announced but uncompleted structural changes as risks or opportunities, not completed events.
3. A characteristic must be material to the overall business, rather than merely present in a minor subsidiary.
4. Use Unknown when available information cannot support a reasonable judgment; use No when the judgment is reasonably negative.
5. Exercise informed judgment. Exhaustive evidence and scientific proof are neither required nor expected.

Use information published strictly before May 3, 1999. Identify all material business segments. Avoid hindsight.

## Execution and resource constraints

- Maximum authorized API expenditure for this pilot: $0.50.
- Target expenditure: substantially below the maximum.
- Use bounded research, output lengths and tool calls.
- Begin with one company, measure its actual API consumption, and evaluate whether the remaining four can be completed within the budget.
- Enforce expenditure limits programmatically where possible. Account for reasoning tokens, research tools and outstanding requests.
- If a reliable expenditure bound cannot be established, stop and request guidance before making paid calls.
- Do not automatically replenish the API balance.
- Do not perform unnecessary retries or silently change researcher configurations.
- Prefer deterministic code for scheduling, validation, calculations and aggregation.
- Preserve incomplete work rather than discard it.

## Required outputs

Produce one structured company-year record per researcher containing:

- Historical company name and CIK.
- Assessment year and information cutoff.
- Brief description of material business segments.
- Six judgments with concise individual explanations.
- Source references and publication dates where available.
- Information availability limitations.

Preserve the original researcher outputs separately from any normalized records.

Calculate portfolio eligibility deterministically:

`Essential == Yes AND Durable Compounding == Yes AND (Inelastic Demand == Yes OR Adverse == Yes OR Scarcity == Yes)`

Innovation is optional. Unknown does not satisfy a required condition.

Record execution metadata separately, including:

- Coordinator configuration and subscription credit consumption, if observable.
- Researcher model and reasoning configuration.
- API input, cached input, output and reasoning token consumption where reported.
- Tool charges and total API expenditure.
- Elapsed time, retries, failures and deviations.

Do not estimate unavailable measurements as though they were observed.

## Shared workspace

Use a dedicated experimental branch in `wrongbutconfident/sp500-data` to preserve the work package, original researcher outputs, normalized results and execution metadata.

Do not modify existing research files, merge into the main branch or commit API credentials.

Provide the exact branch, commit and file locations so the Sol Instant research director can independently retrieve and verify the results.

## Completion

Stop after the five-company pilot, or earlier if a resource constraint prevents completion.

Report results, actual expenditure, limitations and any proposed improvements. Do not proceed to large-scale company reviews without further authorization.

Keep the implementation lightweight. Reuse existing capabilities where practical rather than building an elaborate orchestration framework before establishing that it is needed.

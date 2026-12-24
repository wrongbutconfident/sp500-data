# Independent historical company researcher prompt template

Assess **{{HISTORICAL_COMPANY_NAME}}** (SEC CIK **{{CIK}}**) as it existed immediately before May 3, 1999. Use only information published strictly before May 3, 1999. Identify all material business segments. Treat announced but uncompleted structural changes as risks or opportunities, not completed events. Avoid hindsight.

Return Yes, No, or Unknown for each characteristic. Include a concise individual explanation for each judgment, source references and publication dates where available, and information availability limitations.

## Assessment criteria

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

## Output shape

Return one structured company-year record containing historical company name and CIK, assessment year and information cutoff, brief description of material business segments, six judgments with concise individual explanations, source references and publication dates where available, and information availability limitations. Do not omit or paraphrase the criteria or their clarifications above. Do not say that the criteria are undefined.

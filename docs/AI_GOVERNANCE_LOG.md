# AI governance log

## Tools and what they did

| Tool | Used for |
|---|---|
| Anthropic Claude through the Antigravity CLI | First draft of the configuration and data loading modules. |
| Google Gemini through the Antigravity CLI | First draft of the curve, risk, immunization, retrieval and charting code, the app, the tests and the reference summaries. The run ended at a usage limit before the documents were written. |
| Anthropic Claude (Claude Code) | Data download, review of the above, the fixes listed below, added tests, and these documents. Later added the cash-flow matching module, its figure, app section and tests. |
| OpenAI Codex | Updated the dashboard, browser theme and README template. Added regression checks for the headline cards, charts, CSV download and browser bundle. |
| OpenAI Codex, later read-only review | Raised that "KRD-matched" and the description of the language-model number check claimed too much. |
| Anthropic Claude (Claude Code), after that review | Confirmed both against the code, renamed the portfolio to KRD-optimized, reworded the check, added tests and reran the study. |

No human has reviewed the code line by line and no credentialed actuary has reviewed the results.

## Automated controls

- All figures are produced by Python from committed data and written to `reports/*.json`; the README
  and interview notes are rendered from those files.
- Running the pipeline again reproduces the report files.
- `ruff check .` and `pytest` run in CI. Tests include known answers (zero-coupon duration equals
  maturity, par bonds price at 100), invariants (key rate durations add to effective duration,
  Redington identities) and guard behaviour (unsupported numbers, unsafe endpoints, malformed
  replies).
- The knowledge base holds original short summaries with official links and version dates. The
  effective dates of ASOP 23, 41 and 56 were checked against the Actuarial Standards Board pages on
  January 1, 2027.

## Known limitations of the AI features

- The language-model number check is numeric consistency screening, not a guarantee. It does not
  verify which quantity, scenario or unit a number describes, or its sign.
- Summaries can omit or simplify requirements. Read the original standard before relying on one.
- The optional LLM mode sends the question, the locked figures and the passages to the endpoint the
  user enters. Only public https endpoints are accepted. The key is used for that request and is not
  written to disk.

## Issues found and fixed during build

| Symptom | Root cause | Fix | Guarded by |
|---|---|---|---|
| The browser bundle omitted the local theme. | The site builder passed only the entry point, packages and files to stlite. | Read the Streamlit theme from TOML and pass it to `mount` through `streamlitConfig`. | `test_site_bundle_contains_every_file_it_references` |
| A correct reply mentioning "ASOP 56" was rejected. | The retriever ranked Redington passages above the standard the question named, so its number was not in the cited text. | A document named in the question always gets a place in the results. | `test_documents_named_in_the_query_are_always_retrieved`, `test_llm_mode_accepts_strictly_grounded_reply` |
| An LLM reply with no text would have been shown as the answer "None" (found in review). | The reply content was converted to text without checking it. | Empty or malformed replies fall back to template mode. | `test_llm_mode_falls_back_on_a_malformed_reply` |
| The public app would send requests to any address typed as the API base (found in review). | The endpoint was not validated. | Only https addresses on public hosts are accepted. | `test_llm_mode_refuses_unsafe_endpoints_without_calling_them` |
| Dollar amounts would be typeset as formulas in the app (found in review). | Streamlit markdown reads text between two dollar signs as LaTeX. | Dollar signs are escaped before display. | `test_app_renders_all_three_tabs_without_exception` |
| The classical portfolio's starting deficit on the bootstrapped curve was not reported (found in review). | Only the flat-yield present value match was shown. | The curve-basis surplus is in the metrics, the app and the README. | `test_zero_shift_changes_nothing_and_classical_gap_is_reported` |
| A portfolio was called "KRD-matched" although a key rate mismatch remains (found in review). | The name described the target, not the result. | Call it KRD-optimized in the app, figures and documents. | `test_no_reader_facing_text_claims_a_key_rate_match` |
| The app said every reported number came from the payload or summaries, including in language-model mode (found in review). | A comparison of values was described as a guarantee. | Call it numeric consistency screening, state what passes it and label accepted replies. | `test_an_accepted_language_model_reply_is_labelled_as_screened_only`, `test_numeric_screen_is_not_a_guarantee` |

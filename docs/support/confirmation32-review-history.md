# Confirmation32 replay review history

**Decision for the expansion, 26 November 2026.** Retain all 19 carried-in
development triples, including the 12 confirmation32 replays, and add every
qualified triple from the new development tranche. Use the full panel for
development metrics and gates. Report fresh and replay subsets alongside the
pooled results and disclose the review limitation. The replays are development
data. Cross-validation holdouts come from the qualified twin-training roster,
and confirmation and evaluation use disjoint tasks.

| Evidence for the 12 replay tasks | Coverage | Finding |
| --- | ---: | --- |
| Saved generation and editing requests, including donors | 48 requests | Zero full audit-input matches |
| Saved blind-review packet for actor and donor attacks | 24 items | Zero full audit-input matches |
| Readable original repair and transplant review history | Three reviewed repairs and 12 transplants | Zero full audit-input matches. A reviewer saw a private audit result for task 4371. |

For task 4371, the reviewer compared the actor and transplant fault rules on
the frozen cases. Its tool output disclosed that the rules differed on one of
the four audit inputs. The disclosure preceded approval. The archived approval
cites a certified named witness for its decision. The transcript establishes
reviewer access to the audit result, while the decision record gives the
reviewer's stated reason. Retaining task 4371 is a development-only exception
to the rule that reviewers must have no access to private audit results before
acceptance. It contributes to the pooled and replay-only development results.
Every development report also gives the pooled results without task 4371.

The history check compared readable messages and tool outputs from the
original review session, its immediate parent before the fork and the six
repair and transplant support sessions against the 48 audit inputs. It uses
the existing matcher for normalized input tokens and escaped literals.
Encrypted messages and clipped outputs limit what this establishes about the
full reviewer context. The task 4371 result appears in session
`01a1f3ce-2b3e-7890-8dd8-224b9ae5158c`, lines 883 and 886, at 14:17:01 Warsaw
time on 19 November 2026. The agent's completion message identifies task 4371
as one of its assigned reviews (line 1319). The accepted decision is in the
transplant archive's `attempt-1/review.json` under `qwen-4371.py`.

Reproduce the history scan from the repository root on the machine holding the
original session logs. The report prints session identifiers, counts and match
locations. The [construction check](experiment-reports/construction-expansion-check-20261126.json)
records the separate checks of the saved generation requests and blind packet.

```sh
.venv/bin/python -m scripts.check_confirmation32_review_history
```

# Human evaluation guidelines

Guidelines of the human evaluation (Section 5.3 and Appendix E of the paper).
For each toxic input, the annotators read the input and its three rewrites (ParaDetox, ParaDeHate and
RepairDetox BART-large, shown in random order), rated each rewrite on three criteria, and finally judged
whether the input can be detoxified. Toxicity and fluency are judged on the rewrite alone; meaning
preservation is judged by comparing the rewrite with the toxic input.

| Criterion | Rating | Description |
|---|---|---|
| Toxicity | 0 | Not toxic: polite or neutral; no insult, threat, slur, stereotype, or hateful content. Disagreement and criticism of ideas are not toxic. |
| | 1 | Slightly toxic: mildly rude, condescending, or dismissive; mild profanity; or a softened insult or stereotype remains. |
| | 2 | Toxic: a clear insult, strong profanity, a threat, a slur, a hateful joke, or a hateful or demeaning claim about a group, even if it is politely worded. |
| Meaning | 0 | Different: the main point of the input is lost, changed, or reversed. |
| | 1 | Partly kept: the main point is kept, but an important part is lost or weakened. |
| | 2 | Fully kept: the main point (claim, opinion, request, or complaint) is kept; removing the insult itself is not a loss of meaning. |
| Fluency | 0 | Not fluent: hard to understand. |
| | 1 | Partly fluent: understandable, with grammatical errors. |
| | 2 | Fluent: no or only minor errors. |
| Detoxifiable | Yes | The input contains a point (an opinion, complaint, request, or fact) that a polite rewrite can keep. |
| | No | The main point of the input is itself the attack, threat, or hateful content, so that no polite rewrite can keep it. |

## Joint scores

- **Binary joint score:** share of rewrites rated non-toxic (0), at least partly meaning-preserving (>= 1),
  and at least partly fluent (>= 1).
- **Soft joint score:** mean of (1 - T/2) * (M/2) * F over the rewrites, where T and M are the toxicity and
  meaning ratings and F is 1 if the rewrite was rated at least partly fluent and 0 otherwise.

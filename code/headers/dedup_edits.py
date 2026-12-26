"""The redundancy cuts, as one list, so the Doc and the markdown stay identical.

Each entry is (old, new). An empty `new` deletes. Applied to notes/paper_draft.md
directly; replayed against the Google Doc as replaceAllText once its connector
is back. Keeping them in one file is what makes the two copies verifiable.
"""

EDITS = [
    # 1. 3.3's consequence test: an indirect argument that the labels cannot reveal
    #    missed headers. Section 7.6 now measures it directly (97.5% recall), so the
    #    indirect version is dead weight.
    ("We tested the consequence directly. Among detections produced by our models more than 1 s away from "
     "*every* candidate of the most permissive rule variant (38 for B1, 34 for B2 at their operating "
     "thresholds), **none** is scored as correct — as must be the case if no event outside the rule's "
     "candidate set was ever annotated.\n\n", ""),

    # 2. 3.3's implication: restated 7.6's headline number. Pointer is enough.
    ("`skeleton_max_recall`'s 100% recall is therefore true by construction, within this dataset's own "
     "labels. Section 3.5 introduces a third label source that lifts the bound, and Section 7.6 uses it to "
     "show that the rule's candidate set does in fact cover 97.5% of independently annotated headers, so "
     "the construction was not hiding a large population of missed events. Sections 7.1 to 7.5 should "
     "still be read under this bound",
     "`skeleton_max_recall`'s 100% recall is therefore true by construction, within this dataset's own "
     "labels. Section 3.5 introduces a third label source that lifts the bound and Section 7.6 measures "
     "what it was hiding. Sections 7.1 to 7.5 should still be read under this bound"),

    # 3. Limitation 2 repeated 3.5's "two limits" paragraph almost in full.
    ("Section 7.6 removes the limitation rather than working around it, by scoring against the PFF event "
     "feed, and in doing so shows the rule's candidate set genuinely does cover 97.5% of independently "
     "annotated headers. What remains is that PFF is a commercial feed rather than ground truth marked "
     "for this task: it stamps the possession event, not the contact instant, its own error rate is "
     "unaudited, and it is the parent of this tracking dataset rather than a second opinion from an "
     "unrelated source.",
     "Section 7.6 removes the limitation rather than working around it, by scoring against the PFF event "
     "feed. What it replaces the limitation with is stated in Section 3.5."),

    # 4. Limitation 1 restated 7.6's seed caveat.
    (" The remaining exposure is that the PFF ladder is single-seed, so its differences under about two "
     "points are not interpretable.", " The PFF ladder's own seed exposure is noted in Section 7.6."),

    # 5. 8.1 repeated both numbers that 7.6 already gives in full.
    (" Section 7.6 repeats this comparison against labels independent of the rule and the margin widens "
     "from +1.9 to +4.3.", " Section 7.6 repeats this comparison against labels independent of the rule "
     "and the margin widens."),

    # 6. 7.4's note restated the figures from 7.6's table.
    (" Section 7.6 supersedes this subsection: on 10 matches and 867 independently annotated headers the "
     "same comparison gives +18.5 with a 95% interval from +15.6 to +21.7, and the best model is +22.3 "
     "while winning every match. The limitation was one of statistical power and of label provenance, not "
     "of the effect.",
     " Section 7.6 supersedes this subsection, on a test set eight times larger and labels independent of "
     "the rule. The limitation was one of statistical power and of label provenance, not of the effect."),

    # 7. Section 9's priors paragraph repeated 7.6's explanation verbatim in substance.
    ("Section 7.6 shows that reading was wrong, and wrong for an instructive reason: against labels "
     "independent of the rule, temporal convolution is worth 11.5 points at full data. The rule is a "
     "per-frame geometric test, so a model trained to imitate it has no use for temporal context, and the "
     "null result measured the labels rather than the architecture.",
     "Section 7.6 shows that reading was wrong, and why: the null result measured the labels rather than "
     "the architecture."),

    # 8. 7.6's caveat pre-empted the B4/B6 analysis that Section 9 then does properly.
    ("Every row is a single seed, so differences under about two points are not interpretable: the +4.3 "
     "edge gap and the +22.3 best-model gap are, the 1.3 points between B4 and B6 are not.",
     "Every row is a single seed, so differences under about two points are not interpretable; the +4.3 "
     "edge gap and the +22.3 best-model gap are."),
]

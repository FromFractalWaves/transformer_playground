# Text generation from saved checkpoints

How do the stories models generate change as validation loss falls? Validation loss remains the primary quantitative measure. As a secondary analysis, compare continuations from different architectures at the same training step and at similar validation losses.

Begin implementation and testing only after both production stages are complete and the full checkpoint inventory has been verified. Load every preserved production checkpoint for every architecture and training seed, including initialization. Run generation separately so it cannot affect training time or the sequence of training windows. For the proposed 10,000-step budget, compare steps 0, 1, 5, 10, 25, 50, 100, 250, 500, 1,000, 2,500, 5,000, 7,500 and 10,000.

Use the same ten prompts for every checkpoint.

| Probe | Exact input |
|---|---|
| Story opening | `Once upon a time,` |
| Character introduction | `There was a little girl named` |
| Dialogue | `Mommy said, "` |
| Cause and effect | `The boy started crying because` |
| Physical events | `The glass fell off the table and` |
| Emotions | `She was very happy because` |
| Counting | `One, two, three,` |
| Repetition | `The cat sat on the mat. The cat` |
| Narrative consistency | `Tom had a red ball. He gave it to` |
| Unconditional generation | End-of-story token only |

For each prompt, generate one greedy continuation and three sampled continuations at temperature 0.8 without top-k or top-p filtering. Reuse the same three sampling seeds across checkpoints and models, independently of training seeds. Use a sliding context of 256 tokens and stop at the end-of-story token or 256 new characters, whichever comes first.

Save all 40 continuations per checkpoint with the architecture, training seed, step, validation loss, prompt, decoding settings and sampling seed where applicable. Compare word formation, spacing, punctuation, sentence structure, repetition and narrative consistency across samples. Fluent completions alone do not establish reasoning ability.

Under the proposed [training plan](PLAN.md), 462 checkpoints give 4,620 prompt–checkpoint pairs and 18,480 continuations. These counts and generation costs are separate from the training workload.

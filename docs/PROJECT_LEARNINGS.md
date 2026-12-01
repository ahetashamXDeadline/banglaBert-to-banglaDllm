# Learnings from the Bangla Masked Diffusion Language Model Project

**Researcher:** Ahetasham Shifat  
**Program:** Computer Science, BRAC University  
**Date:** 13 August 2026

This document summarizes the practical lessons learned while developing and evaluating an experimental Bangla masked diffusion language model (MDLM) from BanglaBERT.

## 1. Do Not Use Raw Wikipedia Data Directly

- Wikipedia is useful, but raw dumps should not be passed directly into training.
- Articles contain markup, tables, references, navigation text, repeated headings, lists, fragments, and metadata.
- Wiki text often uses a narrow encyclopedic writing style.
- Training heavily on that style can make generation sound like an article, notice, or formal definition.
- Repeated article structures can become repeated generation templates.
- Clean extraction is required before tokenization.
- Very short fragments, broken sentences, reference-only lines, and markup-heavy sections should be removed.
- Duplicate and near-duplicate passages should be filtered.
- Wikipedia should be mixed with other sources instead of being the complete training distribution.
- A balanced corpus should include educational, literary, conversational, news, and general explanatory Bangla where licences permit.
- Data licences and redistribution conditions must be checked before training or publishing a model.

## 2. Data Quality Matters More Than Simply Adding More Data

- A large corpus is not automatically a good corpus.
- Repeated low-quality text can influence the model more strongly than a smaller amount of diverse text.
- Corpus statistics should be measured before training.
- Important measurements include duplicate documents, repeated paragraphs, repeated n-grams, document length, source balance, and language quality.
- Automatically generated or translated text should be identified where possible.
- A few high-frequency phrases can dominate generation even when the training loss looks normal.
- Better filtering may provide more improvement than additional training steps.

## 3. Use Document-Level Deduplication

- Exact duplicate removal alone is not enough.
- Near-duplicate articles and paragraphs can still contain almost identical wording.
- Deduplication should happen before creating training sequences.
- Train, validation, and test splits should be separated at the document level.
- Splitting after chunking may place different parts of the same document in both training and validation data.
- Evaluation contamination can make reconstruction scores look better than true generalization.

## 4. Template Bias Can Develop Without Direct Memorization

- The model repeatedly produced expressions similar to:

  > গুরুত্বপূর্ণ ভূমিকা পালন করে

  > নিশ্চিত করতে হবে

  > সাহায্য করে

- This does not prove that the model is retrieving and pasting one exact training sentence.
- It suggests that these structures had high probability in the training distribution.
- Greedy decoding can repeatedly select the same locally safe construction.
- Iterative generation can amplify the pattern because newly generated tokens become context for later predictions.
- Template bias can exist even when vocabulary diversity appears acceptable.
- Repeated phrase and repeated block metrics should therefore be included in evaluation.

## 5. Training Loss Does Not Describe Generation Quality

- A decreasing loss only shows improvement on the chosen training objective.
- It does not guarantee factuality, reasoning, instruction following, or long-range coherence.
- A model can achieve good token-level accuracy and still produce poor full answers.
- Generation should be tested during training instead of only after the final checkpoint.
- Validation loss, reconstruction performance, free generation, repetition, and human judgement should be examined together.

## 6. More Training Steps Do Not Always Produce a Better Model

- Step 18,000 and step 22,000 performed almost equally in the diagnostic tests.
- Step 22,000 was not consistently better in gold probability or mean reciprocal rank.
- Continued training can plateau.
- Later training may strengthen corpus-specific biases while giving little general improvement.
- Checkpoint selection should use evaluation results, not only the highest step number.
- Earlier checkpoints should be preserved instead of overwritten.

## 7. Continued Training Preserved Much of BanglaBERT's Knowledge

- The final model continued to recognize important Bangla facts and grammatical relationships.
- It correctly completed examples involving Dhaka, 1971, 1952, major poets, oxygen, and other familiar concepts.
- This shows that the model continued to use representations learned by BanglaBERT.
- The model was not simply pasting the new training corpus.
- However, confidence in some original answers decreased.
- Continued training can improve one category while weakening another, which is a mild form of forgetting or specialization.

## 8. Cloze Knowledge Is Not the Same as Question Answering

- The model could complete:

  > বাংলাদেশের রাজধানী [MASK] ।

  with the correct word.

- It could still fail when asked:

  > বাংলাদেশের রাজধানী কী?

- Masked completion and direct question answering require different input-output behaviours.
- A pretrained masked model should not automatically be described as a QA model.
- Poor question answering does not prove that all factual representations were lost.
- Evaluation must match the objective for which the model was trained.

## 9. Arithmetic Cannot Be Assumed from Language Modelling

- The original and continued-training checkpoints performed poorly on simple arithmetic prompts.
- The model often selected grammatically likely words such as “হয়” instead of the numerical answer.
- Language modelling can learn the shape of a mathematical sentence without learning the operation.
- Arithmetic, symbolic reasoning, and multi-step reasoning need specific data, objectives, or external tools.
- A fluent answer should never be treated as evidence of correct reasoning.

## 10. Simultaneous Multi-Mask Prediction Has a Coordination Problem

- In a single forward pass, every masked position sees the other positions as masks.
- The second missing word cannot see the model's prediction for the first missing word.
- This can produce outputs such as repeated or incompatible neighbouring tokens.
- A one-pass multi-mask test measures masked-token knowledge, not the full ability of iterative diffusion generation.
- Iterative denoising is necessary if later predictions are expected to use earlier predictions.
- One-pass and iterative results should be reported separately.

## 11. Token Accuracy Can Be Misleading

- Token accuracy is meaningful when reconstructing a known held-out sentence.
- It is weak for an open-ended prompt with only one manually selected reference.
- A semantically correct synonym receives a score of zero if its token ID differs from the gold token.
- WordPiece boundaries make the metric even stricter.
- Full exact match becomes very difficult as the number of masks increases.
- Open-ended evaluation should use multiple references, semantic measures, and human judgement.
- Token accuracy should not be presented alone as the main quality result.

## 12. Handcrafted Tests Are Diagnostics, Not Complete Benchmarks

- Small prompt sets are useful for finding visible problems.
- They are not large enough to establish broad model quality.
- Prompt wording can strongly affect the result.
- A manually selected gold phrase may not be the only correct answer.
- Results should be described as diagnostic evidence.
- A stronger benchmark should mask spans from genuine held-out Bangla sentences.
- Results should be separated by span length, domain, and corruption level.

## 13. Greedy Decoding Reveals Bias but Limits Diversity

- Temperature zero makes comparisons reproducible.
- It also repeatedly chooses the single highest-probability token.
- This can expose strong template bias clearly.
- However, it does not show the range of text the model could produce under sampling.
- Deterministic and stochastic settings should both be tested.
- Temperature, top-k, seed, mask schedule, and number of denoising steps should always be logged.

## 14. Short Generation Was Stronger Than Long Generation

- Ten-token continuations were often readable and locally grammatical.
- Longer generations accumulated errors and repeated phrases.
- Local fluency does not guarantee document-level coherence.
- The coherent generation horizon should be measured at several output lengths.
- Repetition and semantic drift should be plotted against generated length.

## 15. The Sampler Cannot Fully Repair a Weak Model Distribution

- Baseline, blockwise, and quality-aware samplers sometimes produced the same short output.
- If the initial block is considered acceptable, refinement does not occur.
- A sampler can redistribute inference effort, but it cannot add knowledge missing from the model.
- High confidence can occur on a repetitive phrase.
- Confidence must therefore be combined with stability and repetition signals.
- Sampling improvements and model-training improvements should be evaluated separately.

## 16. Confidence Is Not the Same as Correctness

- A model can be confident in a wrong fact or repeated phrase.
- Top-one probability should not be used as the only quality signal.
- Useful additional signals include entropy, top-one/top-two margin, prediction flips, stable steps, and repetition.
- Confidence calibration should be measured before fixed thresholds are trusted.
- High confidence plus high repetition is still a bad generation state.

## 17. Short-Answer Fine-Tuning Can Change Behaviour in Unwanted Ways

- The supervised fine-tuning pipeline worked technically after correcting its weighting calculation.
- Training answer-token accuracy increased to around 0.70.
- Practical answers nevertheless became very short, incomplete, or wrong.
- The model learned termination more strongly than useful answer construction.
- A high training metric did not transfer to good free generation.
- The balance between answer tokens, separator tokens, and padded tail positions strongly affected behaviour.
- Smoke testing before a long run was valuable.
- The unsuccessful SFT checkpoint was discarded while the original MDLM checkpoint was preserved.

## 18. Weighting and Logging Bugs Can Look Like Model Problems

- An early SFT run showed a masked fraction greater than 1, which is impossible for a true fraction.
- The issue came from loss weighting and metric scaling, not from the model itself.
- Training statistics should be checked for valid ranges.
- Small unit tests can catch supervision-mask, prompt-mutation, weighting, and checkpoint-writing errors.
- A 20-step smoke run can prevent hours of wasted training.
- Code correctness should be verified before interpreting model behaviour.

## 19. Windows and Encoding Details Matter

- PowerShell may write JSON with a UTF-8 byte-order mark.
- Python code reading only plain UTF-8 can then raise a decoding error.
- Reading configuration files with `utf-8-sig` handles both BOM and non-BOM files.
- Bangla console output requires appropriate UTF-8 input and output settings.
- Paths printed at the PowerShell prompt are treated as commands unless passed to commands such as `Test-Path` or `Get-ChildItem`.
- Reproducibility instructions should include operating-system-specific commands.

## 20. Preserve the Base Checkpoint and Keep Experiments Separate

- Fine-tuning should never overwrite the original step-22,000 model.
- Every experiment should use a separate run directory.
- Model weights, optimizer states, logs, and evaluation files should have clear names.
- Failed experiments can be deleted after their findings are recorded.
- Important base files and samplers should be checked before cleanup.
- Reproducibility is easier when training, fine-tuning, evaluation, and inference outputs are separated.

## 21. Report Negative Results Honestly

- The failed short-QA experiment is still scientifically useful.
- Weak arithmetic, repetition, and template bias should be documented rather than hidden.
- A research checkpoint does not need to be a general-purpose chatbot to be valuable.
- Clear limitations prevent incorrect use and make future work more focused.
- Negative results help identify which objectives and data choices should change.

## 22. Use Precise Claims

The project supports the following claims:

- BanglaBERT can be adapted into an experimental masked diffusion generator.
- The model can produce readable short Bangla continuations.
- Continued training preserves much of the original masked-language knowledge.
- Some factual and multi-token completions improved.
- The model has strong limitations in long generation, QA, arithmetic, and repetition.

The project does **not** support claims that the model is:

- a reliable factual assistant;
- a mathematical reasoner;
- an instruction-following chatbot;
- free from political or corpus bias;
- better than autoregressive Bangla models in general;
- production ready.

## 23. A Better Experimental Workflow

The following workflow would make a future version of the project stronger:

1. audit and licence-check all data sources;
2. clean and deduplicate documents;
3. create document-level train, validation, and test splits;
4. measure corpus phrase frequencies before training;
5. establish the original BanglaBERT baseline;
6. run a short smoke test and validate every metric;
7. save checkpoints regularly;
8. evaluate held-out reconstruction during training;
9. compare short and long masked spans;
10. evaluate repetition at several generation lengths;
11. compare multiple checkpoints instead of choosing only the last;
12. perform human evaluation;
13. record failed experiments and configuration changes;
14. release the final model with an honest model card.

## Final Learning

The main lesson from this project is that building a language model is not only a matter of running more training steps. Model behaviour is shaped by the quality and style of the data, the corruption objective, loss weighting, decoding method, evaluation design, and implementation details.

The final step-22,000 checkpoint is a useful research result because it demonstrates Bangla masked diffusion generation and exposes important open problems. The next improvement should come from better data, better controlled evaluation, span-aware training, and adaptive inference—not simply from continuing the same training for more steps.

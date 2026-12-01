# Future Scope of the Bangla Masked Diffusion Language Model Project

**Researcher:** Ahetasham Shifat  
**Program:** Computer Science, BRAC University  
**Date:** 13 August 2026

## Current Project Position

This project successfully developed an experimental Bangla masked diffusion language model (MDLM) from the `csebuetnlp/banglabert_generator` checkpoint. The model was trained up to 22,000 steps and can produce readable short Bangla continuations through iterative masked-token prediction.

The experiments also identified important limitations:

- generation quality becomes weaker over longer sequences;
- common formal phrases are repeated frequently;
- direct question answering is unreliable;
- arithmetic and reasoning abilities are weak;
- the model sometimes knows a fact in cloze form but cannot answer it as a question;
- step 22,000 is not clearly better than step 18,000 on every diagnostic;
- simultaneous multi-mask prediction has difficulty coordinating related words.

These findings create several useful directions for future research.

## 1. Build a Proper Bangla Reconstruction Benchmark

The present handcrafted prompts are useful for diagnosis, but many prompts can have more than one reasonable completion. A stronger benchmark should be created from genuine unseen Bangla sentences.

The benchmark can:

1. select sentences from a held-out corpus;
2. mask contiguous spans of 2, 4, 8, 16, and 32 tokens;
3. ask the model to reconstruct the original text;
4. compare one-pass and iterative reconstruction; and
5. report results separately for each mask length.

Possible metrics include:

- exact reconstruction accuracy;
- masked-token accuracy;
- chrF or character-level similarity;
- word-level F1;
- repetition rate;
- grammaticality;
- semantic similarity;
- number of model forward passes.

This benchmark would provide a more reliable measurement of MDLM quality than open-ended prompts with only one reference answer.

## 2. Improve the Training Dataset

The model frequently generates phrases such as:

> গুরুত্বপূর্ণ ভূমিকা পালন করে

> নিশ্চিত করতে হবে

> সাহায্য করে

This suggests that the training corpus may contain many similar formal sentences. Future work should examine the frequency and source of these expressions.

Dataset improvements may include:

- exact and approximate document deduplication;
- repeated n-gram analysis;
- balancing news, literature, educational, conversational, and encyclopedic text;
- filtering automatically generated or low-quality content;
- removing documents with excessive internal repetition;
- separating training and validation sets at the document level;
- checking for contamination between training and evaluation data.

Improving the data may be more valuable than continuing the same training beyond 22,000 steps.

## 3. Use Span-Corruption Training

Ordinary masked-language modelling often masks individual tokens independently. However, generation requires the model to reconstruct several connected missing tokens.

Future training should combine several corruption patterns:

- independently selected masked tokens;
- short contiguous spans;
- long contiguous spans;
- high mask ratios;
- completely masked continuation blocks;
- variable mask ratios sampled during training.

This could help the model learn relationships between neighbouring missing tokens and improve multi-token generation.

## 4. Compare Step 18,000 and Step 22,000 Carefully

The current evaluations show that step 18,000 and step 22,000 perform almost equally. Step 18,000 sometimes has slightly better mean reciprocal rank or gold-token probability.

Future evaluation should compare these checkpoints on:

- held-out reconstruction loss;
- short and long span recovery;
- human-rated fluency;
- factual cloze completion;
- repetition over long generations;
- robustness across different random seeds;
- inference-time refinement performance.

This would determine whether training truly plateaued or whether the existing tests are too small to detect a difference.

## 5. Study Iterative Denoising

In simultaneous prediction, every masked position is predicted while the other positions are still masked. This can produce uncoordinated outputs such as repeated or incompatible neighbouring words.

Iterative denoising may solve part of this problem by allowing later predictions to use tokens predicted during earlier iterations.

Useful comparisons include:

```text
one-pass multi-mask prediction
        versus
fixed-step iterative denoising
        versus
adaptive iterative refinement
```

The comparison should control the number of model forward passes and evaluate both quality and computation.

## 6. Investigate Adaptive Test-Time Computation

The strongest thesis direction is to study whether additional inference computation can be spent selectively on difficult tokens.

Each position can be evaluated using:

- top-one confidence;
- probability margin between the first and second choices;
- entropy;
- prediction changes across iterations;
- number of stable iterations;
- participation in repeated phrases.

Only uncertain, unstable, or repetitive positions would be remasked and refined. The research question can be stated as:

> Can confidence-, stability-, and repetition-aware iterative refinement extend the coherent generation horizon of a small Bangla masked diffusion language model when additional test-time computation is available?

Experiments can compare quality at different computation budgets:

```text
50 NFE  -> generation quality
75 NFE  -> generation quality
100 NFE -> generation quality
150 NFE -> generation quality
```

Here, NFE means the number of model forward evaluations.

## 7. Measure Repetition More Systematically

Repetition should be treated as a measurable model behaviour rather than only a visual observation.

Future experiments should report:

- distinct-1, distinct-2, and distinct-3;
- repeated 3-gram and 4-gram ratios;
- repeated-block frequency;
- longest repeated phrase;
- semantic similarity between neighbouring blocks;
- the number of remasked tokens;
- quality improvement per additional forward pass.

Human evaluation should also distinguish between harmful repetition and necessary repetition of names or important terms.

## 8. Add Stronger Baselines

The MDLM should be compared with several baselines:

- the original BanglaBERT generator;
- step-18,000 and step-22,000 checkpoints;
- one-pass masked prediction;
- random unmasking order;
- confidence-based unmasking;
- fixed blockwise generation;
- adaptive refinement;
- a small left-to-right Bangla language model of a similar size.

These comparisons would show whether an improvement comes from continued training, the diffusion objective, the sampler, or additional inference computation.

## 9. Improve Confidence Calibration

The model may be highly confident in a repetitive or incorrect phrase. Therefore, raw confidence cannot be treated as correctness.

Future work can study:

- calibration error;
- reliability diagrams;
- temperature scaling;
- confidence versus reconstruction correctness;
- confidence versus human-rated quality;
- combinations of confidence, stability, and repetition signals.

The desired generation state is:

```text
high confidence
+ high prediction stability
+ low repetition
+ strong contextual consistency
```

## 10. Conduct Human Evaluation

Automatic metrics cannot fully measure Bangla fluency or semantic quality. Native Bangla speakers should compare outputs without knowing which method generated them.

They can score:

- grammaticality;
- fluency;
- relevance to the prompt;
- local coherence;
- factual correctness;
- repetition;
- overall preference.

At least two or three evaluators should review each selected output, and agreement between evaluators should be reported.

## 11. Explore Model and Context Scaling

After improving the data and evaluation pipeline, later experiments may investigate:

- a larger Bangla encoder backbone;
- longer context windows;
- more diverse training data;
- alternative masking schedules;
- self-conditioning;
- different noise distributions;
- sequence-level quality selection;
- distillation of an expensive refinement process into a faster sampler.

Scaling should be attempted only after reliable baselines and evaluation procedures are available.

## 12. Public Release and Reproducibility

The model can be released on Hugging Face as an experimental research checkpoint. The release should include:

- step-22,000 model weights;
- optionally the step-18,000 comparison checkpoint;
- tokenizer and model configuration;
- baseline inference code;
- training configuration;
- evaluation scripts;
- sample outputs;
- a detailed model card;
- original-model and dataset attribution;
- applicable licences.

The model card should clearly state that the checkpoint is:

- an experimental Bangla masked diffusion model;
- useful for reconstruction and inference research;
- not a dependable chatbot;
- not reliable for political or factual information;
- weak in arithmetic and instruction following;
- affected by repetition and formal-template bias.

## Recommended Next Steps

The most practical order for future work is:

1. freeze and preserve the step-18,000 and step-22,000 checkpoints;
2. create a held-out span-reconstruction benchmark;
3. audit the training corpus for duplication and template imbalance;
4. establish one-pass and fixed-step denoising baselines;
5. measure repetition and quality across several sequence lengths;
6. develop adaptive confidence- and stability-aware refinement;
7. conduct human evaluation with native Bangla speakers;
8. publish the model, code, and limitations for reproducibility.

## Conclusion

The current project is a successful proof of concept rather than a finished general-purpose language model. It shows that BanglaBERT can be adapted for masked diffusion generation while preserving much of its original language knowledge. It also reveals clear challenges in long generation, multi-token coordination, repetition, factual answering, and evaluation.

The most valuable future direction is not simply to train for more steps. The project should move toward better data, stronger reconstruction benchmarks, controlled baselines, and adaptive inference-time refinement. These directions can turn the current checkpoint into a meaningful foundation for a larger thesis on Bangla diffusion language modelling.

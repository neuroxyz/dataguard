# Checks

Every check is enabled by default. Each page lists what it detects, why it hurts, a real example finding, fixes per framework, its configuration and known false positives. Print the same information from Python with `dg.explain("<id>")`.

| check | title | summary |
|---|---|---|
| [`channel_layout`](channel_layout.md) | Image channel layout | A convolution happily runs on an image whose axes are in the wrong order when the shapes happen to fit, e.g. |
| [`empty_batch`](empty_batch.md) | Empty batch | A batch with zero items usually comes from a filter that removes everything, a sampler with no indices, or a final partial batch of size zero. |
| [`label_consistency`](label_consistency.md) | Inputs and labels stay paired | When inputs and labels are shuffled separately (two shuffled datasets zipped, a label array permuted on its own, an index bug in __getitem__), every epoch pairs inputs with different labels. |
| [`label_learnability`](label_learnability.md) | Labels are learnable from inputs | If labels were permuted once relative to the inputs (a sorted file list paired with an unsorted label list, an off-by-one in an index), every epoch shows the same wrong pairs, so label_consistency cannot see it. |
| [`labels`](labels.md) | Labels | Label bugs rarely crash. |
| [`nonfinite`](nonfinite.md) | Non-finite values in batch | A single NaN or Inf in an input propagates through every layer it touches. |
| [`normalization`](normalization.md) | Input scaling and normalization | Networks are initialized and tuned for inputs of roughly zero mean and unit variance. |
| [`padding_mask`](padding_mask.md) | Padding and attention mask | The attention mask tells the model which positions are padding. |
| [`split_drift`](split_drift.md) | Train/validation preprocessing drift | Training and validation must be preprocessed identically. |
| [`split_overlap`](split_overlap.md) | Train/validation overlap | Items that appear in both training and validation make validation scores optimistic: the model is graded on examples it memorized. |
| [`tokenizer`](tokenizer.md) | Tokenizer and model agreement | A tokenizer that does not match the model produces ids the embedding table was not trained for. |
| [`val_augmentation`](val_augmentation.md) | Random augmentation on validation data | Validation must see the same inputs every time, otherwise scores fluctuate between evaluations for reasons unrelated to the model, early stopping and checkpoint selection pick noise, and results are not reproducible. |
